from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from django.contrib.contenttypes.models import ContentType
from django.core.exceptions import ValidationError
from django.core.management import call_command
from django.core.management.base import CommandError
from django.db import IntegrityError, transaction

import pytest

from kausal_common.datasets.models import DatasetSchema, DatasetSchemaScope
from kausal_common.datasets.tests.factories import (
    DataPointFactory,
    DatasetFactory,
    DatasetMetricFactory,
    DatasetSchemaFactory,
)

from frameworks.bisko.quality import link_grades_of_converting_instance
from frameworks.conversion import _adopt_schemas, _plan_schema_adoption, adopt_framework_schemas
from frameworks.evidence import get_evidence
from frameworks.models import DataQualityLevel, DataQualityScheme, FrameworkConfig
from frameworks.tests.factories import FrameworkFactory
from nodes.defs.port_def import InputPortDef
from nodes.instance_serialization import (
    DatasetMetricSource,
    InputBindingSnapshot,
    InstanceSnapshot,
    NodePortSource,
    build_instance_snapshot,
)
from nodes.models import InputPortBindingSet
from nodes.spec_sync import InheritedInstanceSyncError, refuse_inherited_instance_sync
from nodes.template_graph import publish_template_instance, replace_input_port_bindings, upgrade_template_instance
from nodes.template_settings import InheritedNodeSettings
from nodes.tests.factories import InstanceConfigFactory, NodeConfigFactory
from nodes.units import unit_registry
from users.tests.factories import UserFactory

if TYPE_CHECKING:
    from django.test import Client
    from wagtail.models import Revision

    from frameworks.models import Framework
    from nodes.models import InstanceConfig

pytestmark = pytest.mark.django_db


@dataclass
class TemplateEdition:
    framework: Framework
    revision: Revision

    @property
    def snapshot(self) -> InstanceSnapshot:
        from nodes.instance_serialization import InstanceSnapshot

        return InstanceSnapshot.from_serialized_data(self.revision.content['model_snapshot']['structured'])


def publish_edition(framework: Framework) -> TemplateEdition:
    assert framework.template_instance is not None
    return TemplateEdition(framework, publish_template_instance(framework.template_instance))


@pytest.fixture
def release() -> TemplateEdition:
    from nodes.defs.instance_defs import YearsSpec

    template = InstanceConfigFactory.create(name='Method', config_source='database', owner='Test owner')
    assert template.spec is not None
    template.spec.years = YearsSpec(reference=2020, min_historical=2010, max_historical=2022, target=2030)
    template.save(update_fields=['spec'])
    node = NodeConfigFactory.create(instance=template, identifier='shared')
    node.refresh_from_db()
    assert node.spec is not None
    node.spec.input_ports = [
        InputPortDef(id=uuid4(), identifier='local', unit=unit_registry.parse_units('kt/a'), binding_owner='instance'),
        InputPortDef(id=uuid4(), identifier='fixed', unit=unit_registry.parse_units('kt/a')),
    ]
    node.save(update_fields=['spec'])
    framework = FrameworkFactory.create(template_instance=template)
    return publish_edition(framework)


@pytest.fixture
def dependent_instance(release: TemplateEdition) -> InstanceConfig:
    instance = InstanceConfigFactory.create(name='Dependent instance', config_source='database', owner='Test owner')
    FrameworkConfig.objects.create(framework=release.framework, instance_config=instance)
    assert instance.spec is not None
    instance.spec.years = release.snapshot.spec.years
    instance.template_revision = release.revision
    instance.save(update_fields=['template_revision', 'spec'])
    instance.refresh_from_db()
    return instance


def test_release_is_immutable_and_nodes_are_copied_per_instance(
    release: TemplateEdition,
    dependent_instance: InstanceConfig,
) -> None:
    snapshot = build_instance_snapshot(dependent_instance)
    shared = snapshot.nodes[0]
    assert shared.template_revision_id == release.revision.pk
    assert shared.spec is not None
    shared.spec.input_ports.clear()
    fresh_spec = build_instance_snapshot(dependent_instance).nodes[0].spec
    assert fresh_spec is not None
    assert len(fresh_spec.input_ports) == 2
    template = release.framework.template_instance
    assert template is not None
    template.nodes.update(name='Changed after release')
    assert str(build_instance_snapshot(dependent_instance).nodes[0].name) == str(release.snapshot.nodes[0].name)


@pytest.mark.parametrize('retain_local_dependency', [False, True])
def test_template_retirement_reconciles_targets_atomically(
    release: TemplateEdition,
    dependent_instance: InstanceConfig,
    retain_local_dependency: bool,
) -> None:
    template = release.framework.template_instance
    assert template is not None
    retired = template.nodes.get()
    surviving = NodeConfigFactory.create(instance=template, identifier='surviving')
    old = publish_edition(release.framework)
    upgrade_template_instance(dependent_instance, old.revision)
    dependent_instance.refresh_from_db()
    shared = next(node for node in old.snapshot.nodes if node.uuid == retired.uuid)
    assert shared.spec is not None
    dependent_instance.node_settings = [
        InheritedNodeSettings(node_uuid=retired.uuid),
        InheritedNodeSettings(node_uuid=surviving.uuid),
    ]
    dependent_instance.save(update_fields=['node_settings'])
    retired_override = InputPortBindingSet.objects.create(
        instance=dependent_instance, node_uuid=retired.uuid, port_uuid=shared.spec.input_ports[0].id, bindings=[]
    )
    local = NodeConfigFactory.create(instance=dependent_instance, identifier='local')
    assert local.spec is not None
    port = InputPortDef(id=uuid4(), unit=unit_registry.parse_units('kt/a'))
    local.spec.input_ports = [port]
    local.save(update_fields=['spec'])
    bindings = (
        [
            InputBindingSnapshot(
                uuid=uuid4(),
                node_id=local.uuid,
                port_id=port.id,
                position=0,
                source=NodePortSource(node_id=retired.uuid, port_id=shared.spec.output_ports[0].id),
            )
        ]
        if retain_local_dependency
        else []
    )
    local_override = InputPortBindingSet.objects.create(
        instance=dependent_instance, node_uuid=local.uuid, port_uuid=port.id, bindings=bindings
    )
    old_content = old.revision.content
    retired.delete()
    template.invalidate_cache()
    new = publish_edition(release.framework)
    dependent_instance.refresh_from_db()
    assert dependent_instance.template_revision_id == old.revision.pk
    upgrade_template_instance(dependent_instance, new.revision)
    dependent_instance.refresh_from_db()
    assert dependent_instance.template_revision_id == new.revision.pk
    assert [item.node_uuid for item in dependent_instance.node_settings] == [surviving.uuid]
    assert not InputPortBindingSet.objects.filter(pk=retired_override.pk).exists()
    snapshot = build_instance_snapshot(dependent_instance)
    assert bool(snapshot.composition_errors) == retain_local_dependency
    if retain_local_dependency:
        with pytest.raises(ValidationError, match='output outside the effective graph'):
            dependent_instance.publish_instance()
    assert {node.uuid for node in snapshot.nodes} == {surviving.uuid, local.uuid}
    assert InputPortBindingSet.objects.get(pk=local_override.pk).bindings == bindings
    old.revision.refresh_from_db()
    assert old.revision.content == old_content


def test_conversion_adopts_framework_owned_bindings(
    release: TemplateEdition,
    dependent_instance: InstanceConfig,
) -> None:
    from frameworks.conversion import _convert_bindings

    base = release.snapshot
    shared = base.nodes[0]
    assert shared.spec is not None
    before = base.model_copy(deep=True)
    before.bindings = [
        InputBindingSnapshot(
            uuid=uuid4(),
            node_id=shared.uuid,
            port_id=port.id,
            position=0,
            source=NodePortSource(node_id=uuid4(), port_id=uuid4()),
        )
        for port in shared.spec.input_ports
    ]

    assert _convert_bindings(dependent_instance, before, base, {}) == 1
    assert list(dependent_instance.binding_overrides.values_list('port_uuid', flat=True)) == [shared.spec.input_ports[0].id]


def test_conversion_compares_node_references_in_template_identities(release: TemplateEdition) -> None:
    """An instance's copy of an action names its own copy of the target node, which is no change."""
    from frameworks.conversion import _conversion_node_settings, _match_nodes
    from nodes.defs.node_defs import ActionConfig, ActionHookDef

    def with_measure(snapshot: InstanceSnapshot, shared_uuid: UUID, measure_uuid: UUID) -> InstanceSnapshot:
        shared = snapshot.nodes[0]
        assert shared.spec is not None
        measure_spec = shared.spec.model_copy(
            update={
                'type_config': ActionConfig(
                    node_class='nodes.actions.simple.AdditiveAction', hooks=[ActionHookDef(node=shared_uuid)]
                ),
            },
        )
        measure = shared.model_copy(update={'uuid': measure_uuid, 'identifier': 'measure', 'spec': measure_spec})
        return snapshot.model_copy(update={'nodes': [shared.model_copy(update={'uuid': shared_uuid}), measure]})

    base_shared = release.snapshot.nodes[0].uuid
    base = with_measure(release.snapshot, base_shared, uuid4())
    local_shared = uuid4()
    before = with_measure(release.snapshot, local_shared, uuid4())
    identities, errors = _match_nodes(base, before)
    assert errors == []

    shared = {node.identifier: node for node in base.nodes}
    assert len(_conversion_node_settings(before, shared, identities)) == 2

    # A hook on some other node is still a change to the framework's calculation.
    changed = with_measure(release.snapshot, local_shared, uuid4())
    measure = changed.nodes[1]
    assert measure.spec is not None
    assert isinstance(measure.spec.type_config, ActionConfig)
    measure.spec.type_config.hooks = [ActionHookDef(node=uuid4())]
    with pytest.raises(ValueError, match='measure changes the framework calculation definition'):
        _conversion_node_settings(changed, shared, identities)


def test_local_edge_can_feed_shared_input_and_restore_default(
    release: TemplateEdition,
    dependent_instance: InstanceConfig,
) -> None:
    local = NodeConfigFactory.create(instance=dependent_instance, identifier='local')
    shared = release.snapshot.nodes[0]
    assert shared.spec is not None
    local.refresh_from_db()
    assert local.spec is not None
    port = shared.spec.input_ports[0]
    binding = InputBindingSnapshot(
        uuid=uuid4(),
        node_id=shared.uuid,
        port_id=port.id,
        position=0,
        source=NodePortSource(node_id=local.uuid, port_id=local.spec.output_ports[0].id),
    )
    replace_input_port_bindings(dependent_instance, shared.uuid, port.id, [binding])
    assert build_instance_snapshot(dependent_instance).bindings == [binding]
    replace_input_port_bindings(dependent_instance, shared.uuid, port.id, None)
    assert not build_instance_snapshot(dependent_instance).bindings


def test_fixed_port_and_cycles_are_rejected_atomically(
    release: TemplateEdition,
    dependent_instance: InstanceConfig,
) -> None:
    shared = release.snapshot.nodes[0]
    assert shared.spec is not None
    binding = InputBindingSnapshot(
        uuid=uuid4(),
        node_id=shared.uuid,
        port_id=shared.spec.input_ports[1].id,
        position=0,
        source=NodePortSource(node_id=shared.uuid, port_id=shared.spec.output_ports[0].id),
    )
    with pytest.raises(ValidationError, match='Template controls'):
        replace_input_port_bindings(dependent_instance, shared.uuid, binding.port_id, [binding])
    binding.port_id = shared.spec.input_ports[0].id
    with pytest.raises(ValidationError, match='cycle'):
        replace_input_port_bindings(dependent_instance, shared.uuid, binding.port_id, [binding])
    assert not dependent_instance.binding_overrides.exists()


@pytest.mark.parametrize('schema_is_editable', [False, True])
def test_shared_schema_allows_one_private_dataset_per_scope(
    release: TemplateEdition,
    dependent_instance: InstanceConfig,
    schema_is_editable: bool,
) -> None:
    from nodes.roles import instance_admin_role

    schema = DatasetSchemaFactory.create(is_editable=schema_is_editable)
    DatasetSchemaScope.objects.create(schema=schema, scope=release.framework)
    other = InstanceConfigFactory.create(name='Other dependent_instance', config_source='database')
    FrameworkConfig.objects.create(framework=release.framework, instance_config=other)
    ct = ContentType.objects.get_for_model(dependent_instance)
    own = DatasetFactory.create(schema=schema, scope_content_type=ct, scope_id=dependent_instance.pk)
    with pytest.raises(IntegrityError, match='unique_dataset_per_scope_per_schema'), transaction.atomic():
        DatasetFactory.create(schema=schema, scope_content_type=ct, scope_id=dependent_instance.pk)
    private = DatasetFactory.create(schema=schema, scope_content_type=ct, scope_id=other.pk)
    user = UserFactory.create()
    instance_admin_role.assign_user(dependent_instance, user)
    policy = own.permission_policy()
    assert policy.user_has_perm(user, 'change', own)
    assert not policy.user_has_perm(user, 'view', private)
    assert schema.permission_policy().user_has_perm(user, 'view', schema)
    assert not schema.permission_policy().user_has_perm(user, 'change', schema)


def test_schema_adoption_retains_local_schema_when_shared_schema_is_occupied(
    release: TemplateEdition, dependent_instance: InstanceConfig
) -> None:
    from frameworks.conversion import _adopt_schemas

    template = release.framework.template_instance
    assert template is not None
    shared_schema = DatasetSchemaFactory.create()
    DatasetFactory.create(schema=shared_schema, scope=template, identifier='shared')
    DatasetFactory.create(schema=shared_schema, scope=dependent_instance, identifier='existing')
    local_schema = DatasetSchemaFactory.create()
    alternative = DatasetFactory.create(schema=local_schema, scope=dependent_instance, identifier='alternative')

    _adopt_schemas(dependent_instance, release.framework, {})

    alternative.refresh_from_db()
    assert alternative.schema_id == local_schema.pk


def test_schema_adoption_gives_a_shared_schema_to_the_namesake_only(
    release: TemplateEdition, dependent_instance: InstanceConfig
) -> None:
    """A dataset matching a template schema only by shape does not take the one its namesake moves to."""
    template = release.framework.template_instance
    assert template is not None
    shared_schema = DatasetSchemaFactory.create()
    DatasetFactory.create(schema=shared_schema, scope=template, identifier='shared')
    # Created first, so that without the namesake rule it would be the first to claim the schema.
    lookalike_schema = DatasetSchemaFactory.create()
    lookalike = DatasetFactory.create(schema=lookalike_schema, scope=dependent_instance, identifier='lookalike')
    namesake = DatasetFactory.create(schema=DatasetSchemaFactory.create(), scope=dependent_instance, identifier='shared')

    _adopt_schemas(dependent_instance, release.framework, {})

    namesake.refresh_from_db()
    lookalike.refresh_from_db()
    assert namesake.schema_id == shared_schema.pk
    assert lookalike.schema_id == lookalike_schema.pk


def test_publication_retains_framework_data_revision(
    release: TemplateEdition,
    dependent_instance: InstanceConfig,
) -> None:
    from datetime import date

    from kausal_common.datasets.tests.factories import DataPointFactory, DatasetMetricFactory

    from datasets.materialization import dataset_change
    from nodes.models import InstanceRevisionDatasetPin, NodeInputPortBinding

    template = release.framework.template_instance
    assert template is not None
    node = template.nodes.get()
    assert node.spec is not None
    dataset = DatasetFactory.create(
        identifier='reference',
        scope_content_type=ContentType.objects.get_for_model(template),
        scope_id=template.pk,
    )
    metric = DatasetMetricFactory.create(schema=dataset.schema, name='Value', unit='kt/a')
    point = DataPointFactory.create(dataset=dataset, metric=metric, date=date(2020, 1, 1), value=42)
    NodeInputPortBinding.objects.create(
        instance=template,
        node=node,
        port_id=node.spec.input_ports[1].id,
        position=0,
        dataset=dataset,
        metric=metric,
    )
    template.invalidate_cache()
    edition = publish_edition(release.framework)
    upgrade_template_instance(dependent_instance, edition.revision)
    dependent_instance.refresh_from_db()
    pin = edition.snapshot.dataset_revisions[0]
    with dataset_change(dataset):
        point.value = 99
        point.save()
    assert build_instance_snapshot(dependent_instance).dataset_revisions == [pin]
    dependent_instance.publish_instance()
    published_pin = InstanceRevisionDatasetPin.objects.get(instance_revision_id=dependent_instance.live_revision_id)
    assert published_pin.dataset_revision_id == pin.revision_id
    assert [point['value'] for point in published_pin.dataset_revision.content['points']] == [42]


def test_shared_output_can_feed_local_node_and_retains_it(
    release: TemplateEdition,
    dependent_instance: InstanceConfig,
) -> None:
    from django.db.models import ProtectedError

    local = NodeConfigFactory.create(instance=dependent_instance, identifier='local')
    local.refresh_from_db()
    assert local.spec is not None
    port = InputPortDef(id=uuid4(), unit=unit_registry.parse_units('kt/a'))
    local.spec.input_ports = [port]
    local.save(update_fields=['spec'])
    shared = release.snapshot.nodes[0]
    assert shared.spec is not None
    binding = InputBindingSnapshot(
        uuid=uuid4(),
        node_id=local.uuid,
        port_id=port.id,
        position=0,
        source=NodePortSource(node_id=shared.uuid, port_id=shared.spec.output_ports[0].id),
    )
    replace_input_port_bindings(dependent_instance, local.uuid, port.id, [binding])
    with pytest.raises(ProtectedError):
        local.delete()
    replace_input_port_bindings(dependent_instance, local.uuid, port.id, None)
    local.delete()


def test_incompatible_edge_rolls_back(release: TemplateEdition, dependent_instance: InstanceConfig) -> None:
    from nodes.constraints.validation import InstanceConstraintError

    local = NodeConfigFactory.create(instance=dependent_instance, identifier='energy')
    local.refresh_from_db()
    assert local.spec is not None
    local.spec.output_ports[0].unit = unit_registry.parse_units('kWh/a')
    local.spec.output_ports[0].quantity = 'energy'
    local.save(update_fields=['spec'])
    shared = release.snapshot.nodes[0]
    assert shared.spec is not None
    port = shared.spec.input_ports[0]
    binding = InputBindingSnapshot(
        uuid=uuid4(),
        node_id=shared.uuid,
        port_id=port.id,
        position=0,
        source=NodePortSource(node_id=local.uuid, port_id=local.spec.output_ports[0].id),
    )
    with pytest.raises(InstanceConstraintError):
        replace_input_port_bindings(dependent_instance, shared.uuid, port.id, [binding])
    assert not dependent_instance.binding_overrides.exists()


def test_graphql_reports_binding_conflicts_without_writing(
    client: Client,
    release: TemplateEdition,
    dependent_instance: InstanceConfig,
) -> None:
    from paths.tests.graphql import PathsTestClient

    client.force_login(UserFactory.create(is_superuser=True))
    gql_client = PathsTestClient(client)
    gql_client.set_instance(dependent_instance)
    local = NodeConfigFactory.create(instance=dependent_instance, identifier='energy')
    local.refresh_from_db()
    assert local.spec is not None
    local.spec.output_ports[0].unit = unit_registry.parse_units('kWh/a')
    local.save(update_fields=['spec'])
    shared = release.snapshot.nodes[0]
    assert shared.spec is not None
    result = gql_client.query_data(
        """
        mutation Bind($instance: ID!, $node: UUID!, $port: UUID!, $bindings: [InputPortBindingInput!]) {
            instanceEditor(instanceId: $instance) {
                setInputPortBindings(nodeId: $node, portId: $port, bindings: $bindings) {
                    __typename
                    ... on ConstraintViolations { conflicts { message } }
                }
            }
        }
    """,
        variables={
            'instance': str(dependent_instance.pk),
            'node': str(shared.uuid),
            'port': str(shared.spec.input_ports[0].id),
            'bindings': [{'sourceNodeId': str(local.uuid), 'sourcePortId': str(local.spec.output_ports[0].id)}],
        },
    )
    payload = result['instanceEditor']['setInputPortBindings']
    assert payload['__typename'] == 'ConstraintViolations'
    assert payload['conflicts']
    assert not dependent_instance.binding_overrides.exists()


def test_template_edits_wait_for_publication(release: TemplateEdition, dependent_instance: InstanceConfig) -> None:
    template = release.framework.template_instance
    assert template is not None
    original = build_instance_snapshot(dependent_instance).nodes[0]
    template.nodes.update(name='Updated method')
    template.invalidate_cache()
    assert str(build_instance_snapshot(dependent_instance).nodes[0].name) == str(original.name)
    template.publish_instance()
    dependent_instance.refresh_from_db()
    assert dependent_instance.template_revision_id == release.revision.pk
    assert template.live_revision is not None
    upgrade_template_instance(dependent_instance, template.live_revision)
    dependent_instance.refresh_from_db()
    assert dependent_instance.template_revision_id == template.live_revision_id
    assert dependent_instance.template_revision_id != release.revision.pk
    assert str(build_instance_snapshot(dependent_instance).nodes[0].name) == 'Updated method'


def test_template_publication_leaves_dependent_drafts_pinned(
    release: TemplateEdition,
    dependent_instance: InstanceConfig,
) -> None:
    other = InstanceConfigFactory.create(
        name='Second dependent_instance', config_source='database', template_revision=release.revision
    )
    FrameworkConfig.objects.create(framework=release.framework, instance_config=other)
    shared = release.snapshot.nodes[0]
    assert shared.spec is not None
    local = NodeConfigFactory.create(instance=other)
    local.refresh_from_db()
    assert local.spec is not None
    port = shared.spec.input_ports[0]
    binding = InputBindingSnapshot(
        uuid=uuid4(),
        node_id=shared.uuid,
        port_id=port.id,
        position=0,
        source=NodePortSource(node_id=local.uuid, port_id=local.spec.output_ports[0].id),
    )
    replace_input_port_bindings(other, shared.uuid, port.id, [binding])
    template = release.framework.template_instance
    assert template is not None
    node = template.nodes.get()
    assert node.spec is not None
    node.spec.input_ports = []
    node.save(update_fields=['spec'])
    template.invalidate_cache()
    template.publish_instance()
    template.refresh_from_db()
    dependent_instance.refresh_from_db()
    other.refresh_from_db()
    assert template.live_revision_id != release.revision.pk
    assert dependent_instance.template_revision_id == release.revision.pk
    assert other.template_revision_id == release.revision.pk
    assert template.live_revision is not None
    upgrade_template_instance(other, template.live_revision)
    other.refresh_from_db()
    assert other.template_revision_id == template.live_revision_id
    assert not other.binding_overrides.exists()


def test_editor_computes_definition_and_binding_permissions(
    client: Client,
    release: TemplateEdition,
    dependent_instance: InstanceConfig,
) -> None:
    from paths.tests.graphql import PathsTestClient

    client.force_login(UserFactory.create(is_superuser=True))
    gql_client = PathsTestClient(client)
    template = release.framework.template_instance
    assert template is not None
    template.nodes.update(is_editable=False)
    template_node = template.nodes.get()
    assert template_node.spec is not None
    for port in template_node.spec.input_ports:
        port.is_editable = False
    template_node.save(update_fields=['spec'])
    template.invalidate_cache()
    query = """
        query Ports($id: ID!) {
            modelInstance(instanceId: $id) {
                nodes {
                    identifier isEditable isInherited
                    editor { spec { inputPorts { identifier isEditable bindingsEditable } } }
                }
            }
        }
    """
    for instance, inherited in [(template, False), (dependent_instance, True)]:
        gql_client.set_instance(instance)
        data = gql_client.query_data(query, variables={'id': str(instance.pk)})
        node = data['modelInstance']['nodes'][0]
        assert node['isInherited'] == inherited
        assert node['isEditable'] == (not inherited)
        ports = {port['identifier']: port for port in node['editor']['spec']['inputPorts']}
        assert ports['local']['isEditable'] == (not inherited)
        assert ports['local']['bindingsEditable'] is True
        assert ports['fixed']['isEditable'] == (not inherited)
        assert ports['fixed']['bindingsEditable'] == (not inherited)


def test_template_publication_preserves_local_publication(
    release: TemplateEdition,
    dependent_instance: InstanceConfig,
) -> None:
    dependent_instance.publish_instance()
    dependent_instance.refresh_from_db()
    published = dependent_instance.live_revision
    assert published is not None
    content = published.content
    template = release.framework.template_instance
    assert template is not None
    template.nodes.update(name='New template edition')
    template.invalidate_cache()
    template.publish_instance()
    assert template.live_revision is not None
    upgrade_template_instance(dependent_instance, template.live_revision)
    dependent_instance.refresh_from_db()
    published.refresh_from_db()
    assert dependent_instance.live_revision_id == published.pk
    assert published.content == content
    assert dependent_instance.template_revision_id == template.live_revision_id
    assert str(build_instance_snapshot(dependent_instance).nodes[0].name) == 'New template edition'


@pytest.mark.parametrize('template_binds_port', [True, False])
def test_override_takes_its_tags_from_the_pinned_template(release: TemplateEdition, template_binds_port: bool) -> None:
    """
    An override chooses a port's source; the tags, which formulas read the input by, follow the template.

    A municipality's copy of a binding is made when it is set up, and a later revision may retag
    the port. The composed binding must then carry the revision's tags, not the stale copy's.
    """
    from nodes.instance_serialization import InputBindingOverrideSnapshot
    from nodes.template_graph import _apply_binding_overrides

    shared = release.snapshot.nodes[0]
    assert shared.spec is not None
    port = shared.spec.input_ports[0]
    source = NodePortSource(node_id=shared.uuid, port_id=shared.spec.output_ports[0].id)

    def binding(tags: list[str]) -> InputBindingSnapshot:
        return InputBindingSnapshot(uuid=uuid4(), node_id=shared.uuid, port_id=port.id, position=0, source=source, tags=tags)

    template_bindings = [binding(['wc'])] if template_binds_port else []
    override = InputBindingOverrideSnapshot(node_uuid=shared.uuid, port_uuid=port.id, bindings=[binding(['stale'])])

    composed = _apply_binding_overrides([override], {shared.uuid: shared}, {shared.uuid}, template_bindings)

    assert [b.uuid for b in composed] == [override.bindings[0].uuid]
    assert composed[0].tags == (['wc'] if template_binds_port else ['stale'])
    assert override.bindings[0].tags == ['stale']


def test_override_retains_metric(release: TemplateEdition, dependent_instance: InstanceConfig) -> None:
    from django.db.models import ProtectedError

    from kausal_common.datasets.tests.factories import DatasetMetricFactory

    from nodes.instance_serialization import DatasetMetricSource

    dataset = DatasetFactory.create(
        identifier='local-factor',
        scope_content_type=ContentType.objects.get_for_model(dependent_instance),
        scope_id=dependent_instance.pk,
    )
    metric = DatasetMetricFactory.create(schema=dataset.schema, name='Value', unit='kt/a')
    node = release.snapshot.nodes[0]
    assert node.spec is not None
    port = node.spec.input_ports[0]
    replace_input_port_bindings(
        dependent_instance,
        node.uuid,
        port.id,
        [
            InputBindingSnapshot(
                uuid=uuid4(),
                node_id=node.uuid,
                port_id=port.id,
                position=0,
                source=DatasetMetricSource(
                    dataset='local-factor', dataset_uuid=dataset.uuid, metric='Value', metric_uuid=metric.uuid
                ),
            )
        ],
    )
    with pytest.raises(ProtectedError):
        metric.delete()
    replace_input_port_bindings(dependent_instance, node.uuid, port.id, None)
    metric.delete()


@pytest.mark.parametrize('edit_template', [False, True])
def test_local_binding_api_in_template_graph(
    client: Client,
    release: TemplateEdition,
    dependent_instance: InstanceConfig,
    edit_template: bool,
) -> None:
    from kausal_common.datasets.tests.factories import DatasetMetricFactory

    from paths.tests.graphql import PathsTestClient

    from nodes.tests.test_dataset_bindings_graphql import BIND_DATASET, DELETE_BINDING, UPDATE_BINDING

    instance = release.framework.template_instance if edit_template else dependent_instance
    assert instance is not None
    client.force_login(UserFactory.create(is_superuser=True))
    gql_client = PathsTestClient(client)
    gql_client.set_instance(instance)
    local = NodeConfigFactory.create(instance=instance, identifier='local_calculation')
    assert local.spec is not None
    port = InputPortDef(id=uuid4(), unit=unit_registry.parse_units('kt/a'), multi=False)
    local.spec.input_ports = [port]
    local.save(update_fields=['spec'])
    if not edit_template:
        shared = release.snapshot.nodes[0]
        assert shared.spec is not None
        replace_input_port_bindings(
            instance,
            local.uuid,
            port.id,
            [
                InputBindingSnapshot(
                    uuid=uuid4(),
                    node_id=local.uuid,
                    port_id=port.id,
                    position=0,
                    source=NodePortSource(node_id=shared.uuid, port_id=shared.spec.output_ports[0].id),
                )
            ],
        )
    dataset = DatasetFactory.create(
        identifier='local-data',
        scope_content_type=ContentType.objects.get_for_model(instance),
        scope_id=instance.pk,
    )
    metric = DatasetMetricFactory.create(schema=dataset.schema, name='Value', unit='kt/a')
    instance.invalidate_cache()
    result = gql_client.query_data(
        BIND_DATASET,
        variables={
            'instanceId': str(instance.pk),
            'nodeId': str(local.uuid),
            'input': {'portId': str(port.id), 'datasetId': str(dataset.uuid), 'metricId': str(metric.uuid), 'replace': True},
        },
    )['instanceEditor']['nodeEditor']['bindDataset']
    assert result['__typename'] == 'DatasetPortType'
    binding_id = result['id']
    result = gql_client.query_data(
        UPDATE_BINDING,
        variables={
            'instanceId': str(instance.pk),
            'bindingId': binding_id,
            'input': {'tags': ['local']},
        },
    )['instanceEditor']['bindingEditor']['updateDatasetBinding']
    assert result['__typename'] == 'DatasetPortType'
    assert result['tags'] == ['local']
    gql_client.query_data(DELETE_BINDING, variables={'instanceId': str(instance.pk), 'bindingId': binding_id})
    assert not [b for b in build_instance_snapshot(instance).bindings if b.node_id == local.uuid]


def test_dataset_editability_query_count_does_not_grow(
    client: Client,
    release: TemplateEdition,
    dependent_instance: InstanceConfig,
) -> None:
    from django.db import connection
    from django.test.utils import CaptureQueriesContext

    from paths.tests.graphql import PathsTestClient

    client.force_login(UserFactory.create(is_superuser=True))
    gql_client = PathsTestClient(client)
    gql_client.set_instance(dependent_instance)
    ct = ContentType.objects.get_for_model(dependent_instance)
    query = """query Datasets($id: ID!) { modelInstance(instanceId: $id) {
        editor { datasets { id isEditable schemaIsEditable } }
    } }"""

    def count_queries() -> tuple[int, list]:
        with CaptureQueriesContext(connection) as queries:
            result = gql_client.query_data(query, variables={'id': str(dependent_instance.pk)})
        return len(queries), result['modelInstance']['editor']['datasets']

    first = DatasetFactory.create(scope_content_type=ct, scope_id=dependent_instance.pk)
    count_queries()  # Warm ContentType and other process-wide caches.
    small_count, _ = count_queries()
    for _ in range(12):
        DatasetFactory.create(scope_content_type=ct, scope_id=dependent_instance.pk)
    for _ in range(3):
        shared_schema = DatasetSchemaFactory.create(is_editable=False)
        DatasetSchemaScope.objects.create(schema=shared_schema, scope=release.framework)
        DatasetFactory.create(schema=shared_schema, scope_content_type=ct, scope_id=dependent_instance.pk)
    large_count, datasets = count_queries()
    assert large_count <= small_count
    assert len(datasets) == 16
    by_id = {item['id']: item for item in datasets}
    assert by_id[str(first.uuid)]['schemaIsEditable']
    assert all(item['isEditable'] for item in datasets)
    assert sum(not item['schemaIsEditable'] for item in datasets) == 3


@pytest.mark.parametrize('inherited_source', [False, True])
def test_local_edge_api_in_inherited_graph(
    client: Client, dependent_instance: InstanceConfig, release: TemplateEdition, inherited_source: bool
) -> None:
    from paths.tests.graphql import PathsTestClient

    from nodes.tests.test_model_editor import CREATE_EDGE, DELETE_EDGE, _edge_input

    client.force_login(UserFactory.create(is_superuser=True))
    gql_client = PathsTestClient(client)
    gql_client.set_instance(dependent_instance)
    source = NodeConfigFactory.create(instance=dependent_instance, identifier='source')
    target = NodeConfigFactory.create(instance=dependent_instance, identifier='target')
    dependent_instance.invalidate_cache()
    result = gql_client.query_data(
        CREATE_EDGE,
        variables={
            'instanceId': str(dependent_instance.pk),
            'input': _edge_input(dependent_instance, source.identifier, target.identifier)
            | ({'fromRef': {'nodeUuid': str(release.snapshot.nodes[0].uuid)}} if inherited_source else {}),
        },
    )['instanceEditor']['createEdge']
    assert result['__typename'] == 'NodeEdgeType'
    binding = next(b for b in build_instance_snapshot(dependent_instance).bindings if b.node_id == target.uuid)
    query = """mutation Edit($id: ID!, $binding: ID!) { instanceEditor(instanceId: $id) {
        bindingEditor(bindingId: $binding) { updateEdgeBinding(input: {tags: ["changed"]}) {
            ... on NodeEdgeType { tags }
        } }
    } }"""
    result = gql_client.query_data(query, variables={'id': str(dependent_instance.pk), 'binding': str(binding.uuid)})
    assert result['instanceEditor']['bindingEditor']['updateEdgeBinding']['tags'] == ['changed']
    gql_client.query_data(DELETE_EDGE, variables={'instanceId': str(dependent_instance.pk), 'edgeId': str(binding.uuid)})
    assert not [b for b in build_instance_snapshot(dependent_instance).bindings if b.node_id == target.uuid]


@pytest.mark.parametrize('local_inputs', [False, True])
def test_inherited_binding_query_count_does_not_grow(
    client: Client,
    release: TemplateEdition,
    dependent_instance: InstanceConfig,
    local_inputs: bool,
) -> None:
    from django.db import connection
    from django.test.utils import CaptureQueriesContext

    from kausal_common.datasets.tests.factories import DatasetMetricFactory

    from paths.tests.graphql import PathsTestClient

    from nodes.instance_serialization import DatasetMetricSource
    from nodes.models import InputPortBindingSet, NodeInputPortBinding

    template = release.framework.template_instance
    assert template is not None
    client.force_login(UserFactory.create(is_superuser=True))
    gql_client = PathsTestClient(client)
    gql_client.set_instance(dependent_instance)
    query = """query Nodes($id: ID!) { modelInstance(instanceId: $id) {
        nodes { isEditable editor { spec { inputPorts {
            isEditable bindingsEditable bindings { ... on DatasetPortType {
                dataset { id isEditable schemaIsEditable schema { metrics { id } dimensions { id } } }
            } }
        } } } }
    } }"""

    def add_nodes(count: int) -> None:
        overrides = []
        for _ in range(count):
            node = NodeConfigFactory.create(instance=template)
            assert node.spec is not None
            port = InputPortDef(id=uuid4(), unit=unit_registry.parse_units('kt/a'), binding_owner='instance')
            node.spec.input_ports = [port]
            node.save(update_fields=['spec'])
            dataset = DatasetFactory.create(
                identifier=f'input_{node.uuid.hex}',
                scope_content_type=ContentType.objects.get_for_model(template),
                scope_id=dependent_instance.pk if local_inputs else template.pk,
            )
            metric = DatasetMetricFactory.create(schema=dataset.schema, name='Value', unit='kt/a')
            assert dataset.identifier is not None
            assert metric.name is not None
            if local_inputs:
                overrides.append(
                    InputPortBindingSet(
                        instance=dependent_instance,
                        node_uuid=node.uuid,
                        port_uuid=port.id,
                        bindings=[
                            InputBindingSnapshot(
                                uuid=uuid4(),
                                node_id=node.uuid,
                                port_id=port.id,
                                position=0,
                                source=DatasetMetricSource(
                                    dataset=dataset.identifier,
                                    dataset_uuid=dataset.uuid,
                                    metric=metric.name,
                                    metric_uuid=metric.uuid,
                                ),
                            ),
                        ],
                    )
                )
            else:
                NodeInputPortBinding.objects.create(instance=template, node=node, port_id=port.id, dataset=dataset, metric=metric)
        template.invalidate_cache()
        template.publish_instance()
        assert template.live_revision is not None
        upgrade_template_instance(dependent_instance, template.live_revision)
        dependent_instance.refresh_from_db()
        for override in overrides:
            override.save()
        dependent_instance.invalidate_cache()

    def count_queries() -> int:
        with CaptureQueriesContext(connection) as queries:
            gql_client.query_data(query, variables={'id': str(dependent_instance.pk)})
        return len(queries)

    add_nodes(1)
    count_queries()
    small_count = count_queries()
    add_nodes(12)
    count_queries()
    assert count_queries() <= small_count


def test_local_action_acts_on_an_inherited_node(release: TemplateEdition, dependent_instance: InstanceConfig) -> None:
    """A hook belongs to the action, so acting on a template node needs no ownership of it."""
    from nodes.defs.node_defs import ActionConfig, ActionHookDef, NodeSpec
    from nodes.defs.port_def import OutputPortDef
    from nodes.instance_loader import InstanceLoader

    template = release.framework.template_instance
    assert template is not None
    shared_uuid = template.nodes.get(identifier='shared').uuid
    NodeConfigFactory.create(
        instance=dependent_instance,
        identifier='measure',
        spec=NodeSpec(
            type_config=ActionConfig(node_class='nodes.actions.simple.AdditiveAction', hooks=[ActionHookDef(node=shared_uuid)]),
            output_ports=[OutputPortDef(id=uuid4(), unit=unit_registry.parse_units('kt/a'), quantity='emissions', dimensions=[])],
        ),
    )
    # The template has to open the node to actions first (`NodeSpec.action_hooks`).
    snapshot = build_instance_snapshot(dependent_instance)
    assert snapshot.composition_errors == ['Action measure: the framework does not let actions act on shared']
    assert InstanceLoader(snapshot=snapshot).context.get_node('shared').hooks == []
    shared_config = template.nodes.get(identifier='shared')
    assert shared_config.spec is not None
    shared_config.spec.action_hooks = True
    shared_config.save(update_fields=['spec'])
    template.invalidate_cache()
    upgrade_template_instance(dependent_instance, publish_edition(release.framework).revision)
    dependent_instance.refresh_from_db()

    snapshot = build_instance_snapshot(dependent_instance)
    assert snapshot.composition_errors == []
    context = InstanceLoader(snapshot=snapshot).context
    shared, measure = context.get_node('shared'), context.get_action('measure')
    assert [hook.action for hook in shared.hooks] == [measure]
    assert measure.is_connected_to(shared)
    assert not template.nodes.get(identifier='shared').input_bindings.exists()


@pytest.mark.parametrize(('local_value', 'removed'), [(42, True), (43, False)])
def test_identical_local_copies_of_template_datasets_are_removed(
    release: TemplateEdition,
    dependent_instance: InstanceConfig,
    local_value: float,
    removed: bool,
) -> None:
    """A copy the template supplies identically feeds nothing after conversion; a differing one is kept."""
    from datetime import date

    from kausal_common.datasets.models import Dataset
    from kausal_common.datasets.tests.factories import DataPointFactory, DatasetMetricFactory

    from frameworks.conversion import remove_superseded_datasets
    from nodes.models import NodeInputPortBinding

    template = release.framework.template_instance
    assert template is not None
    node = template.nodes.get()
    assert node.spec is not None
    for instance, value in ((template, 42), (dependent_instance, local_value)):
        dataset = DatasetFactory.create(
            identifier='reference', scope_content_type=ContentType.objects.get_for_model(instance), scope_id=instance.pk
        )
        metric = DatasetMetricFactory.create(schema=dataset.schema, name='Value', unit='kt/a')
        DataPointFactory.create(dataset=dataset, metric=metric, date=date(2020, 1, 1), value=value)
        if instance == template:
            NodeInputPortBinding.objects.create(
                instance=template, node=node, port_id=node.spec.input_ports[1].id, position=0, dataset=dataset, metric=metric
            )
    template.invalidate_cache()
    edition = publish_edition(release.framework)
    upgrade_template_instance(dependent_instance, edition.revision)
    dependent_instance.refresh_from_db()

    assert remove_superseded_datasets(dependent_instance) == (['reference'] if removed else [])
    assert Dataset.objects.for_instance_config(dependent_instance).filter(identifier='reference').exists() is not removed


def test_local_data_slot_copy_is_kept_even_when_identical(release: TemplateEdition, dependent_instance: InstanceConfig) -> None:
    from datetime import date

    from kausal_common.datasets.tests.factories import DataPointFactory, DatasetMetricFactory

    from frameworks.conversion import remove_superseded_datasets
    from nodes.models import NodeInputPortBinding

    template = release.framework.template_instance
    assert template is not None
    node = template.nodes.get()
    assert node.spec is not None
    for instance in (template, dependent_instance):
        dataset = DatasetFactory.create(
            identifier='kommune/slot', scope_content_type=ContentType.objects.get_for_model(instance), scope_id=instance.pk
        )
        metric = DatasetMetricFactory.create(schema=dataset.schema, name='Value', unit='kt/a')
        DataPointFactory.create(dataset=dataset, metric=metric, date=date(2020, 1, 1), value=1)
        if instance == template:
            NodeInputPortBinding.objects.create(
                instance=template, node=node, port_id=node.spec.input_ports[0].id, position=0, dataset=dataset, metric=metric
            )
    template.invalidate_cache()
    edition = publish_edition(release.framework)
    upgrade_template_instance(dependent_instance, edition.revision)
    dependent_instance.refresh_from_db()
    assert remove_superseded_datasets(dependent_instance) == []


def test_inherited_node_positions_are_kept_in_node_settings(
    client: Client,
    release: TemplateEdition,
    dependent_instance: InstanceConfig,
) -> None:
    """An inherited node's NodeConfig is the template's, so its position is one of the instance's settings."""
    from paths.tests.graphql import PathsTestClient

    from nodes.models import NodeLayout

    client.force_login(UserFactory.create(is_superuser=True))
    gql_client = PathsTestClient(client)
    gql_client.set_instance(dependent_instance)
    local = NodeConfigFactory.create(instance=dependent_instance, identifier='own')
    shared = release.snapshot.nodes[0]
    instance_id = str(dependent_instance.pk)

    result = gql_client.query_data(
        """
        mutation Layouts($instance: ID!, $input: [UpdateNodeLayoutInput!]!) {
            instanceEditor(instanceId: $instance) {
                updateNodeLayouts(input: $input) {
                    ... on UpdateNodeLayoutsResult { layouts { nodeId x y source createdAt } }
                }
            }
        }
        """,
        variables={
            'instance': instance_id,
            'input': [
                {'nodeId': 'shared', 'x': 1.0, 'y': 2.0, 'source': 'AUTO'},
                {'nodeId': str(local.uuid), 'x': 3.0, 'y': 4.0, 'source': 'USER'},
            ],
        },
    )

    layouts = result['instanceEditor']['updateNodeLayouts']['layouts']
    assert [(layout['nodeId'], layout['x'], layout['source']) for layout in layouts] == [
        ('shared', 1.0, 'AUTO'),
        ('own', 3.0, 'USER'),
    ]
    assert layouts[0]['createdAt'] is None
    dependent_instance.refresh_from_db()
    [settings] = dependent_instance.node_settings
    assert settings.node_uuid == shared.uuid
    assert settings.layout is not None
    assert (settings.layout.x, settings.layout.y) == (1.0, 2.0)
    assert NodeLayout.objects.filter(node=local).exists()

    query = 'query Layouts { instance { editor { nodeLayouts { nodeId x y } } } }'
    data = gql_client.query_data(query)
    assert sorted((layout['nodeId'], layout['y']) for layout in data['instance']['editor']['nodeLayouts']) == [
        ('own', 4.0),
        ('shared', 2.0),
    ]

    gql_client.query_data(
        """
        mutation Clear($instance: ID!) {
            instanceEditor(instanceId: $instance) { clearNodeLayouts { messages { message } } }
        }
        """,
        variables={'instance': instance_id},
    )
    dependent_instance.refresh_from_db()
    assert dependent_instance.node_settings == []
    assert not NodeLayout.objects.filter(node=local).exists()


def test_a_layout_for_an_unknown_node_is_refused(
    client: Client,
    dependent_instance: InstanceConfig,
) -> None:
    from paths.tests.graphql import PathsTestClient

    client.force_login(UserFactory.create(is_superuser=True))
    gql_client = PathsTestClient(client)
    gql_client.set_instance(dependent_instance)

    errors = gql_client.query_errors(
        """
        mutation Layouts($instance: ID!, $input: [UpdateNodeLayoutInput!]!) {
            instanceEditor(instanceId: $instance) {
                updateNodeLayouts(input: $input) { ... on UpdateNodeLayoutsResult { layouts { nodeId } } }
            }
        }
        """,
        variables={'instance': str(dependent_instance.pk), 'input': [{'nodeId': 'nowhere', 'x': 1.0, 'y': 2.0}]},
    )

    assert 'Node "nowhere" not found' in errors[0]['message']
    dependent_instance.refresh_from_db()
    assert dependent_instance.node_settings == []


def _graded_schema(*metrics: tuple[str, str], graded: str) -> DatasetSchema:
    """Create a schema with the (name, unit) metrics in this order, and a grade for metric `graded`."""
    schema = DatasetSchemaFactory.create()
    created = {
        name: DatasetMetricFactory.create(schema=schema, name=name, unit=unit, order=i) for i, (name, unit) in enumerate(metrics)
    }
    grade = {'quality_of': str(created[graded].uuid)}
    DatasetMetricFactory.create(schema=schema, name='quality', unit='', order=len(metrics), spec=grade)
    return schema


def test_conversion_adopts_a_schema_that_differs_only_in_what_the_template_defines(
    release: TemplateEdition, dependent_instance: InstanceConfig
) -> None:
    """Metric order and the grade's own metric UUID differ in every copy; they must not keep a city's schema."""
    template = release.framework.template_instance
    assert template is not None
    shared = _graded_schema(('electricity_fraction', '%'), ('t_supply', '°C'), graded='electricity_fraction')
    DatasetFactory.create(schema=shared, scope=template, identifier='kommune/kwk')
    own = _graded_schema(('t_supply', '°C'), ('electricity_fraction', '%'), graded='electricity_fraction')
    dataset = DatasetFactory.create(schema=own, scope=dependent_instance, identifier='kommune/kwk')
    point = DataPointFactory.create(dataset=dataset, metric=own.metrics.get(name='electricity_fraction'), value=30)

    identities: dict[str, str] = {}
    _adopt_schemas(dependent_instance, release.framework, identities)

    dataset.refresh_from_db()
    point.refresh_from_db()
    assert dataset.schema_id == shared.pk
    assert point.metric == shared.metrics.get(name='electricity_fraction')
    assert identities[str(own.uuid)] == str(shared.uuid)


def test_conversion_refuses_a_dataset_whose_data_does_not_fit_its_template_schema(
    release: TemplateEdition, dependent_instance: InstanceConfig
) -> None:
    """Keeping the city's own schema would cut it off from every later template change to it."""
    template = release.framework.template_instance
    assert template is not None
    shared = _graded_schema(('electricity_fraction', '%'), graded='electricity_fraction')
    DatasetFactory.create(schema=shared, scope=template, identifier='kommune/kwk')
    own = _graded_schema(('electricity_fraction', 'dimensionless'), graded='electricity_fraction')
    dataset = DatasetFactory.create(schema=own, scope=dependent_instance, identifier='kommune/kwk')
    DataPointFactory.create(dataset=dataset, metric=own.metrics.get(name='electricity_fraction'), value=Decimal('0.3'))

    with pytest.raises(ValueError, match=r"kommune/kwk: metric 'electricity_fraction' is in dimensionless, the template's in %"):
        _adopt_schemas(dependent_instance, release.framework, {})


def _legacy_city_dataset(identifier: str) -> tuple[InstanceConfig, DatasetSchema]:
    """Create a 1.3 city, outside every framework, whose `quality` metric is a plain column of scores."""
    city = InstanceConfigFactory.create(name='City on 1.3', config_source='database', owner='Test owner')
    schema = DatasetSchemaFactory.create()
    value = DatasetMetricFactory.create(schema=schema, name='Value', unit='kt/a', order=0)
    quality = DatasetMetricFactory.create(schema=schema, name='quality', unit='', order=1, spec={})
    dataset = DatasetFactory.create(schema=schema, scope=city, identifier=identifier)
    DataPointFactory.create(dataset=dataset, metric=value, value=5)
    DataPointFactory.create(dataset=dataset, metric=quality, value=Decimal('0.5'))
    return city, schema


def _quality_scale(framework: Framework) -> dict[str, DataQualityLevel]:
    scheme = DataQualityScheme.objects.create(framework=framework, identifier='quality', version='1', name='Quality')
    return {
        identifier: DataQualityLevel.objects.create(scheme=scheme, identifier=identifier, name=identifier, order=i, score=score)
        for i, (identifier, score) in enumerate([('A', Decimal(1)), ('B', Decimal('0.5')), ('C', Decimal('0.25'))])
    }


def test_a_city_outside_the_framework_has_its_quality_scores_graded_before_conversion(release: TemplateEdition) -> None:
    """Without the grades, its legacy `quality` column means something else than the template's and conversion refuses."""
    template = release.framework.template_instance
    assert template is not None
    levels = _quality_scale(release.framework)
    shared = _graded_schema(('Value', 'kt/a'), graded='Value')
    DatasetFactory.create(schema=shared, scope=template, identifier='kommune/emissions')
    city, schema = _legacy_city_dataset('kommune/emissions')
    _pairs, problems = _plan_schema_adoption(city, template)
    assert problems == ["kommune/emissions: metric 'quality' means something else in the template dataset"]

    link_grades_of_converting_instance(city, release.framework)

    pairs, problems = _plan_schema_adoption(city, template)
    assert problems == []
    assert [(dataset.identifier, target.pk) for dataset, target in pairs] == [('kommune/emissions', shared.pk)]
    value_point = schema.metrics.get(name='Value').data_points.get()
    evidence = get_evidence(value_point)
    assert evidence is not None
    assert evidence.quality_level == levels['B']


def test_regrading_keeps_a_grade_changed_after_the_projection(release: TemplateEdition) -> None:
    """
    A template sync grades the stored scores again; once they are a projection, a grade changed since wins.

    Before, the stale score refused the sync ("existing grade conflicts with legacy quality value"),
    so any grade edited after conversion blocked the next template update of that city.
    """
    from frameworks.evidence import set_evidence

    levels = _quality_scale(release.framework)
    city, schema = _legacy_city_dataset('kommune/emissions')
    link_grades_of_converting_instance(city, release.framework)
    value_point = schema.metrics.get(name='Value').data_points.get()
    set_evidence(value_point, quality_level=levels['A'], user=None)

    link_grades_of_converting_instance(city, release.framework)

    value_point.refresh_from_db()
    evidence = get_evidence(value_point)
    assert evidence is not None
    assert evidence.quality_level == levels['A']


def test_grading_before_conversion_refuses_a_schema_another_instance_uses(release: TemplateEdition) -> None:
    _quality_scale(release.framework)
    city, schema = _legacy_city_dataset('kommune/emissions')
    other = InstanceConfigFactory.create(name='Certified city', config_source='database', owner='Test owner')
    DatasetFactory.create(schema=schema, scope=other, identifier='kommune/emissions')

    with pytest.raises(ValueError, match='in a schema other instances use too'):
        link_grades_of_converting_instance(city, release.framework)
    assert schema.metrics.get(name='quality').spec == {}


def test_a_member_is_repaired_onto_the_template_schemas_with_its_overrides(
    release: TemplateEdition, dependent_instance: InstanceConfig
) -> None:
    template = release.framework.template_instance
    assert template is not None
    shared = _graded_schema(('Value', 'kt/a'), graded='Value')
    DatasetFactory.create(schema=shared, scope=template, identifier='kommune/emissions')
    own = _graded_schema(('Value', 'kt/a'), graded='Value')
    dataset = DatasetFactory.create(schema=own, scope=dependent_instance, identifier='kommune/emissions')
    old_metric = own.metrics.get(name='Value')
    DataPointFactory.create(dataset=dataset, metric=old_metric, value=5)
    node = release.snapshot.nodes[0]
    assert node.spec is not None
    port = node.spec.input_ports[0]
    source = DatasetMetricSource(
        dataset='kommune/emissions', metric='Value', dataset_uuid=dataset.uuid, metric_uuid=old_metric.uuid
    )
    override = InputPortBindingSet.objects.create(
        instance=dependent_instance,
        node_uuid=node.uuid,
        port_uuid=port.id,
        bindings=[InputBindingSnapshot(node_id=node.uuid, port_id=port.id, source=source)],
    )

    moved = adopt_framework_schemas(dependent_instance)

    assert moved == ['kommune/emissions']
    new_metric = shared.metrics.get(name='Value')
    override.refresh_from_db()
    [binding] = override.bindings
    assert isinstance(binding.source, DatasetMetricSource)
    assert binding.source.metric_uuid == new_metric.uuid
    assert set(override.references.exclude(metric=None).values_list('metric_id', flat=True)) == {new_metric.pk}
    assert not DatasetSchema.objects.filter(pk=own.pk).exists()
    assert adopt_framework_schemas(dependent_instance) == []


def test_a_sync_from_yaml_is_refused_for_an_instance_that_inherits_from_a_template(
    release: TemplateEdition, dependent_instance: InstanceConfig
) -> None:
    """Its model comes from the template's published revision, so the refusal says how to change that."""
    other = InstanceConfigFactory.create(name='Standalone', config_source='database')
    template = release.framework.template_instance
    assert template is not None

    with pytest.raises(CommandError) as excinfo:
        call_command('sync_instance_to_db', other.identifier, dependent_instance.identifier)

    message = str(excinfo.value)
    assert f'{dependent_instance.identifier} inherits its model from the template {template.identifier}' in message
    assert other.identifier not in message.split(' inherits ', maxsplit=1)[0]
    with pytest.raises(InheritedInstanceSyncError):
        refuse_inherited_instance_sync(dependent_instance)
    refuse_inherited_instance_sync(other)
