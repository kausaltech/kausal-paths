"""Pinned declaration inheritance, sparse municipal values, and independent upgrades."""

import hashlib
import json
from datetime import date
from importlib import import_module
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import ANY
from uuid import uuid4

from django.apps import apps
from django.contrib.contenttypes.models import ContentType
from django.core.exceptions import ValidationError
from django.db import connection
from django.db.models import ProtectedError
from wagtail.models import Revision

import pytest

from kausal_common.datasets.models import Dataset
from kausal_common.datasets.tests.factories import DataPointFactory, DatasetFactory, DatasetMetricFactory, DatasetSchemaFactory
from kausal_common.i18n.pydantic import TranslatedString

from paths.tests.graphql import PathsTestClient

from datasets.shape_domain import SHAPE_SPEC_KEY
from frameworks.models import FrameworkConfig
from frameworks.tests.factories import FrameworkFactory
from nodes.defs.instance_defs import InstanceModelSpec, InstanceResultExcelSpec, YearsSpec
from nodes.defs.node_defs import FormulaConfig, SimpleConfig
from nodes.defs.port_def import InputPortDef
from nodes.defs.shape_defs import ShapeSpec
from nodes.instance_graph import build_instance_graph
from nodes.instance_import import InstanceImportError, import_instance_export
from nodes.instance_loader import InstanceLoader
from nodes.instance_serialization import (
    DatasetMetricSource,
    InputBindingSnapshot,
    InstanceExport,
    InstanceSnapshot,
    NodePortSource,
    build_instance_snapshot,
    export_instance,
    import_instance_copy,
)
from nodes.legacy_specs import local_spec_from_template, migrate_inherited_node_settings
from nodes.models import DatasetMaterialization, InputPortBindingSet, NodeInputPortBinding
from nodes.parameter_values import set_scenario_parameter
from nodes.scenario import Scenario, ScenarioKind
from nodes.template_graph import (
    publish_template_instance,
    replace_input_port_bindings,
    snapshot_content_hash,
    upgrade_template_instance,
)
from nodes.template_settings import InheritedNodeSettings
from nodes.tests.factories import InstanceConfigFactory, NodeConfigFactory
from params.base import ParameterOwner
from params.param import BoolParameter, NumberParameter, StringParameter
from users.tests.factories import UserFactory

if TYPE_CHECKING:
    from uuid import UUID

    from django.test import Client

    from kausal_common.datasets.models import DatasetMetric

    from nodes.models import InstanceConfig
    from users.models import User

pytestmark = pytest.mark.django_db


@pytest.fixture
def municipal() -> tuple[InstanceConfig, InstanceConfig, User]:
    spec = InstanceModelSpec(
        years=YearsSpec(reference=2020, min_historical=2020, max_historical=2022, target=2030),
        params=[
            NumberParameter(local_id='inventory_factor', value=2, is_customizable=False),
            NumberParameter(local_id='fixed_factor', value=3, owner=ParameterOwner.FRAMEWORK),
            BoolParameter(local_id='weather_correction', value=False),
            StringParameter(local_id='ags_number', value='00000000', is_customizable=False),
        ],
        scenarios=[
            Scenario(uuid=uuid4(), identifier='default', name='Default', kind=ScenarioKind.DEFAULT),
            Scenario(uuid=uuid4(), identifier='weather', name='Weather corrected', param_values={'weather_correction': True}),
        ],
    )
    template = InstanceConfigFactory.create(name='Template', owner='Test owner', config_source='database', spec=spec)
    NodeConfigFactory.create(instance=template, identifier='outcome')
    template.ensure_spec().result_excels = [InstanceResultExcelSpec(name='Balance', base_excel_url=None, node_ids=['outcome'])]
    template.save(update_fields=['spec'])
    framework = FrameworkFactory.create(template_instance=template)
    revision = publish_template_instance(template)
    municipality = InstanceConfigFactory.create(
        name='Municipality',
        owner='Test owner',
        config_source='database',
        template_revision=revision,
        spec=InstanceModelSpec(years=spec.years),
    )
    FrameworkConfig.objects.create(framework=framework, instance_config=municipality)
    return template, municipality, UserFactory.create(is_superuser=True, is_staff=True)


def test_reports_are_inherited_from_pin_and_publication_is_frozen(municipal: tuple[InstanceConfig, InstanceConfig, User]) -> None:
    template, municipality, _ = municipal
    municipality.publish_instance()
    municipality.refresh_from_db()
    old = municipality.live_revision
    assert old is not None
    old_content = old.content
    assert municipality.ensure_spec().result_excels == []
    template.nodes.update(identifier='replacement')
    template.ensure_spec().result_excels[0].node_ids = ['replacement']
    template.save(update_fields=['spec'])
    template.invalidate_cache()
    revision = publish_template_instance(template)
    assert build_instance_snapshot(municipality).spec.result_excels[0].node_ids == ['outcome']
    upgrade_template_instance(municipality, revision)
    municipality.refresh_from_db()
    assert build_instance_snapshot(municipality).spec.result_excels[0].node_ids == ['replacement']
    old.refresh_from_db()
    assert old.content == old_content
    assert municipality.live_revision_id == old.pk


def test_published_municipality_loads_template_from_before_a_node_default_was_added(
    municipal: tuple[InstanceConfig, InstanceConfig, User],
) -> None:
    _, municipality, _ = municipal
    municipality.publish_instance()
    municipality.refresh_from_db()
    published = municipality.live_revision
    template_revision = municipality.template_revision
    assert published is not None
    assert template_revision is not None
    template_data = template_revision.content['model_snapshot']['structured']
    assert template_data['nodes'][0]['spec'].pop('show_inputs_as_sectors') is False
    template_revision.save(update_fields=['content'])

    # This template has no dataset pins or input bindings. Simulate the hash
    # recorded when the node field did not exist.
    assert not template_data['dataset_revisions']
    assert not template_data['bindings']
    content = dict(template_data)
    content.pop('snapshot_kind')
    legacy_hash = hashlib.sha256(json.dumps(content, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    published.content['model_snapshot']['structured']['template_content_hash'] = legacy_hash
    published.save(update_fields=['content'])

    instance = municipality.create_instance_from_revision(published)
    assert instance is not None
    try:
        assert instance.context.get_node('outcome') is not None
    finally:
        instance.clean()

    template_data['nodes'][0]['identifier'] = 'changed'
    template_revision.save(update_fields=['content'])
    with pytest.raises(ValueError, match='Pinned template content does not match'):
        municipality.create_instance_from_revision(published)


def test_municipal_defaults_carry_into_weather_scenario(municipal: tuple[InstanceConfig, InstanceConfig, User]) -> None:
    _, municipality, user = municipal
    set_scenario_parameter(municipality, 'inventory_factor', 9, user=user)
    municipality.refresh_from_db()
    snapshot = build_instance_snapshot(municipality)
    assert next(p for p in snapshot.spec.params if p.local_id == 'inventory_factor').value == 9
    assert snapshot.spec.scenarios[1].param_values == {'weather_correction': True}
    context = InstanceLoader.from_snapshot(snapshot, instance_config=municipality).instance.context
    context.activate_scenario(context.scenarios['weather'])
    assert context.get_parameter('inventory_factor').value == 9
    assert context.get_parameter('weather_correction').value is True
    assert snapshot.spec.scenarios[0].param_values == {'inventory_factor': 9}
    assert municipality.ensure_spec().params == []


def test_mutation_is_sparse_and_independent_of_visitor_customization(
    municipal: tuple[InstanceConfig, InstanceConfig, User],
) -> None:
    _, municipality, user = municipal
    set_scenario_parameter(municipality, 'inventory_factor', 7, user=user)
    municipality.refresh_from_db()
    assert municipality.ensure_spec().scenario_overrides[0].param_values == {'inventory_factor': 7}
    set_scenario_parameter(municipality, 'inventory_factor', 2, user=user)
    municipality.refresh_from_db()
    assert municipality.ensure_spec().scenarios == []
    assert municipality.ensure_spec().scenario_overrides == []
    with pytest.raises(ValidationError, match='controlled by the framework'):
        set_scenario_parameter(municipality, 'fixed_factor', 8, user=user)
    with pytest.raises(ValidationError, match='permission'):
        set_scenario_parameter(municipality, 'inventory_factor', 8, user=UserFactory.create())


def test_template_parameter_ids_cannot_be_redeclared(municipal: tuple[InstanceConfig, InstanceConfig, User]) -> None:
    _, municipality, _ = municipal
    municipality.ensure_spec().params = [NumberParameter(local_id='inventory_factor', value=7)]
    municipality.save(update_fields=['spec'])
    with pytest.raises(ValueError, match='cannot shadow'):
        build_instance_snapshot(municipality)


@pytest.mark.parametrize('change', ['remove', 'owner', 'type'])
def test_upgrade_retires_meaningless_parameter_values(
    municipal: tuple[InstanceConfig, InstanceConfig, User],
    change: str,
) -> None:
    template, municipality, user = municipal
    set_scenario_parameter(municipality, 'inventory_factor', 8, user=user)
    if change == 'remove':
        template.ensure_spec().params = [p for p in template.ensure_spec().params if p.local_id != 'inventory_factor']
    elif change == 'owner':
        template.ensure_spec().params[0].owner = ParameterOwner.FRAMEWORK
    else:
        template.ensure_spec().params[0] = StringParameter(local_id='inventory_factor', value='new type')
    template.save(update_fields=['spec'])
    template.invalidate_cache()
    revision = publish_template_instance(template)
    upgrade_template_instance(municipality, revision)
    municipality.refresh_from_db()
    assert municipality.ensure_spec().scenario_overrides == []
    assert build_instance_snapshot(municipality).spec.scenarios[0].param_values == {}


def test_migration_discards_copied_declarations_and_retains_local_values(
    municipal: tuple[InstanceConfig, InstanceConfig, User],
) -> None:
    template, municipality, _ = municipal
    base = build_instance_snapshot(template)
    copied = base.spec.model_copy(deep=True)
    copied.params[0].value = 6
    copied.params.append(StringParameter(local_id='municipal_note', value='Local addition'))
    local = local_spec_from_template(copied, base)
    assert [p.local_id for p in local.params] == ['municipal_note']
    assert local.result_excels == []
    assert local.scenarios == []
    assert [(o.scenario, o.param_values) for o in local.scenario_overrides] == [
        (next(s for s in base.spec.scenarios if s.default).uuid, {'inventory_factor': 6})
    ]
    municipality.spec = local
    municipality.save(update_fields=['spec'])
    assert [r.model_dump(mode='json') for r in build_instance_snapshot(municipality).spec.result_excels] == [
        r.model_dump(mode='json') for r in base.spec.result_excels
    ]


def test_old_formula_snapshot_is_upgraded_without_mutating_revision_content() -> None:
    template = InstanceConfigFactory.create(name='Template', owner='Test owner', config_source='database')
    NodeConfigFactory.create(instance=template, identifier='formula_node')
    snapshot = build_instance_snapshot(template)
    data = snapshot.model_dump(mode='json')
    data['schema_version'] = 12
    data['nodes'][0]['spec']['type_config'] = {'kind': 'simple', 'node_class': 'formula.FormulaNode'}
    data['nodes'][0]['spec']['params'] = [{'type': 'string', 'local_id': 'formula', 'value': '1'}]
    data['spec']['scenarios'] = [
        {
            'id': 'default',
            'name': 'Default',
            'kind': 'default',
            'param_values': {'formula_node.formula': '1'},
        }
    ]
    upgraded = InstanceSnapshot.from_serialized_data(data)
    assert upgraded.nodes[0].spec is not None
    assert upgraded.nodes[0].spec.type_config == FormulaConfig(formula='1')
    assert upgraded.nodes[0].spec.params == []
    assert upgraded.spec.scenarios[0].param_values == {}
    assert data['nodes'][0]['spec']['params'][0]['value'] == '1'
    data['spec']['scenarios'][0]['param_values']['formula_node.formula'] = '2'
    with pytest.raises(ValueError, match='changes formula'):
        InstanceSnapshot.from_serialized_data(data)


SCENARIO_MUTATIONS = """
mutation (
  $id: ID!, $create: CreateScenarioInput!, $target: UUID!,
  $withCreate: Boolean!, $withUpdate: Boolean!, $withDelete: Boolean!
) {
  instanceEditor(instanceId: $id) {
    createScenario(input: $create) @include(if: $withCreate) {
      ... on ScenarioType { uuid id kind parameterOverrides { parameterId value } }
      ... on OperationInfo { messages { message } }
    }
    updateScenario(id: $target, input: {name: "Renamed"}) @include(if: $withUpdate) {
      ... on ScenarioType { uuid name }
      ... on OperationInfo { messages { message } }
    }
    deleteScenario(id: $target) @include(if: $withDelete) { messages { message } }
  }
}
"""


def test_scenario_mutations_change_local_scenarios_and_leave_the_templates_alone(
    municipal: tuple[InstanceConfig, InstanceConfig, User],
    client: Client,
) -> None:
    template, municipality, user = municipal
    client.force_login(user)
    gql = PathsTestClient(client)
    gql.set_instance(municipality)
    default, weather = template.ensure_spec().scenarios

    def run(operation: str, target: object = default.uuid, **create: object) -> dict[str, Any]:
        variables = {
            'id': municipality.identifier,
            'create': {'name': 'Local', **create},
            'target': str(target),
            **{f'with{name}': name.lower() == operation for name in ('Create', 'Update', 'Delete')},
        }
        return gql.query_data(SCENARIO_MUTATIONS, variables=variables)['instanceEditor'][f'{operation}Scenario']

    # A local scenario starts from a template scenario's values and can take a role the template leaves free.
    copy = run('create', copyFrom=str(weather.uuid))
    assert copy['parameterOverrides'] == [{'parameterId': 'weather_correction', 'value': True}]
    assert run('create', name='Business as usual', kind='BASELINE')['id'] == 'baseline'
    municipality.refresh_from_db()
    spec = municipality.ensure_spec()
    assert [(str(s.uuid), s.identifier) for s in spec.scenarios] == [(copy['uuid'], None), (ANY, 'baseline')]
    assert spec.scenario_overrides == []
    effective = [s.id for s in build_instance_snapshot(municipality).spec.scenarios]
    assert effective == ['default', 'weather', copy['uuid'], 'baseline']

    # The template's scenarios are not the instance's to change, and their identifiers and roles are taken.
    for operation in ('update', 'delete'):
        assert 'belongs to the template' in run(operation)['messages'][0]['message']
    assert 'UUID' in run('create', id=str(weather.uuid))['messages'][0]['message']

    assert run('update', copy['uuid'])['name'] == 'Renamed'
    assert run('delete', copy['uuid']) is None
    municipality.refresh_from_db()
    assert [s.identifier for s in municipality.ensure_spec().scenarios] == ['baseline']


def test_a_local_scenario_cannot_copy_values_the_framework_controls(
    municipal: tuple[InstanceConfig, InstanceConfig, User],
    client: Client,
) -> None:
    template, municipality, user = municipal
    template.ensure_spec().scenarios[1].param_values['fixed_factor'] = 4
    template.save(update_fields=['spec'])
    template.invalidate_cache()
    upgrade_template_instance(municipality, publish_template_instance(template))
    client.force_login(user)
    gql = PathsTestClient(client)
    gql.set_instance(municipality)
    variables = {
        'id': municipality.identifier,
        'create': {'name': 'Local', 'copyFrom': str(template.ensure_spec().scenarios[1].uuid)},
        'target': str(uuid4()),
        'withCreate': True,
        'withUpdate': False,
        'withDelete': False,
    }
    payload = gql.query_data(SCENARIO_MUTATIONS, variables=variables)['instanceEditor']['createScenario']
    assert 'controlled by the framework: fixed_factor' in payload['messages'][0]['message']
    municipality.refresh_from_db()
    assert municipality.ensure_spec().scenarios == []


def test_parameter_mutation_authentication_and_audit(
    municipal: tuple[InstanceConfig, InstanceConfig, User],
    client: Client,
) -> None:
    _, municipality, user = municipal
    client.force_login(user)
    gql = PathsTestClient(client)
    gql.set_instance(municipality)
    data = gql.query_data(
        """mutation ($id: ID!) {
          instanceEditor(instanceId: $id) {
            setInstanceParameter(parameterId: "inventory_factor", value: 11) {
              ... on InstanceType { id }
            }
          }
        }""",
        variables={'id': municipality.identifier},
    )
    assert data['instanceEditor']['setInstanceParameter']['id'] == municipality.identifier
    municipality.refresh_from_db()
    assert municipality.ensure_spec().scenario_overrides[0].param_values == {'inventory_factor': 11}
    assert municipality.change_operations.filter(action='instance.parameter.set', user=user).exists()


def test_data_migration_preserves_publications_and_removes_copies(
    municipal: tuple[InstanceConfig, InstanceConfig, User],
) -> None:
    template, municipality, _ = municipal
    base = build_instance_snapshot(template)
    municipality.spec = base.spec.model_copy(deep=True)
    municipality.ensure_spec().params[0].value = 12
    municipality.save(update_fields=['spec'])
    node = template.nodes.get()
    node_spec = node.spec
    assert node_spec is not None
    node_spec.type_config = SimpleConfig(node_class='formula.FormulaNode')
    node_spec.params = [StringParameter(local_id='formula', value='1')]
    node.spec = node_spec
    node.save(update_fields=['spec'])
    revision = municipality.template_revision
    assert revision is not None
    before = revision.content
    template.ensure_spec().scenarios[0].param_values['outcome.formula'] = 'obsolete captured formula'
    template.save(update_fields=['spec'])
    migration = import_module('nodes.migrations.0082_sparse_template_specs')
    migration.migrate_specs(apps, connection.schema_editor())
    municipality.refresh_from_db()
    node = type(node).objects.with_spec().get(pk=node.pk)
    revision.refresh_from_db()
    assert municipality.ensure_spec().params == []
    assert municipality.ensure_spec().result_excels == []
    assert municipality.ensure_spec().scenario_overrides[0].param_values == {'inventory_factor': 12}
    assert node.spec is not None
    assert node.spec.type_config == FormulaConfig(formula='1')
    assert node.spec.params == []
    template.refresh_from_db()
    assert 'outcome.formula' not in template.ensure_spec().scenarios[0].param_values
    assert revision.content == before


def test_upgrade_retires_the_local_entry_of_a_removed_scenario(
    municipal: tuple[InstanceConfig, InstanceConfig, User],
) -> None:
    template, municipality, user = municipal
    set_scenario_parameter(municipality, 'weather_correction', value=False, scenario_id='weather', user=user)
    municipality.refresh_from_db()
    municipality.ensure_spec().scenarios.append(
        Scenario(uuid=uuid4(), identifier='local', name='Local', param_values={'weather_correction': True})
    )
    municipality.save(update_fields=['spec'])
    template.ensure_spec().scenarios = [s for s in template.ensure_spec().scenarios if s.id != 'weather']
    template.save(update_fields=['spec'])
    template.invalidate_cache()
    upgrade_template_instance(municipality, publish_template_instance(template))
    municipality.refresh_from_db()
    assert 'weather' not in {s.id for s in municipality.ensure_spec().scenarios}
    # The instance's own scenario is a declaration, not an override, and stays.
    assert {s.id for s in build_instance_snapshot(municipality).spec.scenarios} == {'default', 'local'}


def test_data_migration_converts_yaml_mirrors_and_reports_the_ones_it_cannot(capsys: pytest.CaptureFixture[str]) -> None:
    mirrors = {}
    for identifier, params in (('mirrored', [StringParameter(local_id='formula', value='1')]), ('broken', [])):
        instance = InstanceConfigFactory.create(identifier=identifier, name=identifier, owner='Test', config_source='yaml')
        node = NodeConfigFactory.create(instance=instance, identifier='outcome')
        node_spec = node.spec
        assert node_spec is not None
        node_spec.type_config = SimpleConfig(node_class='formula.FormulaNode')
        node_spec.params = params
        node.spec = node_spec
        node.save(update_fields=['spec'])
        mirrors[identifier] = node
    migration = import_module('nodes.migrations.0082_sparse_template_specs')
    migration.migrate_specs(apps, connection.schema_editor())
    converted = type(mirrors['mirrored']).objects.with_spec().get(pk=mirrors['mirrored'].pk)
    assert converted.spec is not None
    assert converted.spec.type_config == FormulaConfig(formula='1')
    untouched = type(mirrors['broken']).objects.with_spec().get(pk=mirrors['broken'].pk)
    assert untouched.spec is not None
    assert untouched.spec.type_config == SimpleConfig(node_class='formula.FormulaNode')
    assert 'broken: database copy not migrated' in capsys.readouterr().out


def test_migration_retires_stale_copied_report_contents(municipal: tuple[InstanceConfig, InstanceConfig, User]) -> None:
    template, municipality, _ = municipal
    base = build_instance_snapshot(template)
    copied = base.spec.model_copy(deep=True)
    copied.result_excels[0].node_ids = ['retired_node']
    municipality.spec = local_spec_from_template(copied, base)
    municipality.save(update_fields=['spec'])
    assert municipality.ensure_spec().result_excels == []
    assert build_instance_snapshot(municipality).spec.result_excels[0].node_ids == ['outcome']


def test_sparse_scenario_resets_default_scenario_deviations_and_restores_temporary_state(
    municipal: tuple[InstanceConfig, InstanceConfig, User],
) -> None:
    template, municipality, _ = municipal
    template.ensure_spec().scenarios[0].param_values['inventory_factor'] = 4
    template.save(update_fields=['spec'])
    template.invalidate_cache()
    revision = publish_template_instance(template)
    upgrade_template_instance(municipality, revision)
    municipality.refresh_from_db()
    context = InstanceLoader.from_snapshot(build_instance_snapshot(municipality), instance_config=municipality).instance.context
    parameter = context.get_parameter('inventory_factor')
    assert parameter.value == 4
    weather = context.scenarios['weather']
    with weather.override():
        assert parameter.value == 2
    assert parameter.value == 4
    context.activate_scenario(weather)
    assert parameter.value == 2
    assert context.get_parameter('weather_correction').value is True


def test_override_carries_the_visitors_edits_unless_isolated(
    municipal: tuple[InstanceConfig, InstanceConfig, User],
) -> None:
    _, municipality, _ = municipal
    context = InstanceLoader.from_snapshot(build_instance_snapshot(municipality), instance_config=municipality).instance.context
    parameter = context.get_parameter('inventory_factor')
    parameter.set(9)
    parameter.is_customized = True
    weather = context.scenarios['weather']
    with weather.override():
        # A baseline comparison must see the same edits as the visitor's own scenario.
        assert parameter.value == 9
    with weather.override(isolated=True):
        assert parameter.value == 2
    assert parameter.value == 9
    assert parameter.is_customized


def test_local_parameter_addition_can_restore_its_declared_default(
    municipal: tuple[InstanceConfig, InstanceConfig, User],
) -> None:
    _, municipality, user = municipal
    municipality.ensure_spec().params.append(NumberParameter(local_id='local_factor', value=2))
    municipality.save(update_fields=['spec'])
    set_scenario_parameter(municipality, 'local_factor', 9, user=user)
    municipality.refresh_from_db()
    set_scenario_parameter(municipality, 'local_factor', 2, user=user)
    municipality.refresh_from_db()
    assert municipality.ensure_spec().scenarios == []
    assert next(p for p in build_instance_snapshot(municipality).spec.params if p.local_id == 'local_factor').value == 2


def test_legacy_node_values_move_to_sparse_defaults_and_formula_settings_retire(
    municipal: tuple[InstanceConfig, InstanceConfig, User],
) -> None:

    template, municipality, _ = municipal
    node = template.nodes.get()
    spec = node.spec
    assert spec is not None
    spec.params = [NumberParameter(local_id='multiplier', value=2)]
    node.spec = spec
    node.save(update_fields=['spec'])
    base = build_instance_snapshot(template)
    settings = [
        InheritedNodeSettings(
            node_uuid=node.uuid,
            parameter_values={'multiplier': 5, 'formula': 'stale formula'},
        )
    ]
    assert migrate_inherited_node_settings(municipality.ensure_spec(), settings, base) == []
    assert municipality.ensure_spec().scenario_overrides[0].param_values == {'outcome.multiplier': 5}


def test_upgrade_to_a_cyclic_draft_is_inspectable_and_repairable(
    municipal: tuple[InstanceConfig, InstanceConfig, User],
) -> None:
    template, municipality, _ = municipal
    first = template.nodes.get_queryset().with_spec().get()
    second = NodeConfigFactory.create(instance=template, identifier='second')
    assert first.spec is not None
    assert second.spec is not None
    for node in (first, second):
        assert node.spec is not None
        node.spec.input_ports = [InputPortDef(id=uuid4(), unit=node.spec.output_ports[0].unit, binding_owner='instance')]
        node.save(update_fields=['spec'])
    revision = publish_template_instance(template)
    upgrade_template_instance(municipality, revision)
    municipality.refresh_from_db()
    binding = InputBindingSnapshot(
        uuid=uuid4(),
        node_id=second.uuid,
        port_id=second.spec.input_ports[0].id,
        source=NodePortSource(node_id=first.uuid, port_id=first.spec.output_ports[0].id),
    )
    replace_input_port_bindings(municipality, second.uuid, binding.port_id, [binding])
    NodeInputPortBinding.objects.create(
        instance=template,
        node=first,
        port_id=first.spec.input_ports[0].id,
        source_node=second,
        source_port_id=second.spec.output_ports[0].id,
    )
    revision = publish_template_instance(template)
    upgrade_template_instance(municipality, revision)
    municipality.refresh_from_db()
    assert any('cycle' in error for error in build_instance_snapshot(municipality).composition_errors)
    with pytest.raises(ValidationError, match='cycle'):
        municipality.publish_instance()
    replace_input_port_bindings(municipality, second.uuid, binding.port_id, None)
    assert build_instance_snapshot(municipality).composition_errors == []


def test_publication_retains_only_local_authoring_inputs(municipal: tuple[InstanceConfig, InstanceConfig, User]) -> None:
    template, municipality, user = municipal
    set_scenario_parameter(municipality, 'inventory_factor', 9, user=user)
    municipality.publish_instance()
    municipality.refresh_from_db()
    revision = municipality.live_revision
    assert revision is not None
    stored = InstanceSnapshot.from_serialized_data(revision.content['model_snapshot']['structured'], compose=False)
    assert stored.snapshot_kind == 'authored'
    assert stored.nodes == []
    assert stored.spec.params == []
    assert stored.spec.result_excels == []
    assert stored.template_revision_id == municipality.template_revision_id
    assert stored.template_content_hash
    resolved = stored.resolve()
    assert resolved.spec.is_composed
    assert len(resolved.nodes) == 1
    assert resolved.spec.scenarios[0].param_values == {'inventory_factor': 9}
    assert resolved.provenance['params/inventory_factor'].instance_uuid == template.uuid
    weather_origin = resolved.parameter_value_origin('inventory_factor', 'weather')
    assert weather_origin is not None
    assert weather_origin.instance_uuid == municipality.uuid
    assert resolved.provenance['scenarios/default/param_values/inventory_factor'].instance_uuid == municipality.uuid
    assert resolved.provenance[f'nodes/{resolved.nodes[0].uuid}'].revision_id == municipality.template_revision_id


@pytest.mark.parametrize('operation', ['save', 'update', 'bulk_update', 'bulk_create'])
def test_composed_spec_cannot_be_persisted(
    municipal: tuple[InstanceConfig, InstanceConfig, User],
    operation: str,
) -> None:
    _, municipality, _ = municipal
    municipality.spec = build_instance_snapshot(municipality).spec

    def persist() -> None:
        if operation == 'save':
            municipality.save(update_fields=['spec'])
        elif operation == 'update':
            type(municipality).objects.filter(pk=municipality.pk).update(spec=municipality.spec)
        elif operation == 'bulk_update':
            type(municipality).objects.bulk_update([municipality], ['spec'])
        else:
            type(municipality).objects.bulk_create([
                type(municipality)(identifier='composed-spec-guard', name='Guard', owner='Test', spec=municipality.spec),
            ])

    with pytest.raises(ValueError, match='Cannot store a composed spec'):
        persist()


def test_scalar_overrides_preserve_field_presence(municipal: tuple[InstanceConfig, InstanceConfig, User]) -> None:
    template, municipality, _ = municipal
    template.ensure_spec().theme_identifier = 'template-theme'
    template.ensure_spec().sample_size = 5
    template.ensure_spec().terms.enabled_label = TranslatedString('Enabled in template', default_language='en')
    template.save(update_fields=['spec'])
    revision = publish_template_instance(template)
    upgrade_template_instance(municipality, revision)
    municipality.refresh_from_db()
    local = municipality.spec
    assert local is not None
    local.theme_identifier = None
    local.sample_size = 0
    local.features.baseline_visible_in_graphs = False
    local.terms.enabled_label = None
    municipality.save(update_fields=['spec'])
    municipality.refresh_from_db()
    assert municipality.ensure_spec().model_dump(mode='json')['features'] == {'baseline_visible_in_graphs': False}
    effective = build_instance_snapshot(municipality)
    assert effective.spec.theme_identifier is None
    assert effective.spec.sample_size == 0
    assert effective.spec.features.baseline_visible_in_graphs is False
    assert effective.spec.features.show_accumulated_effects is True
    assert effective.spec.terms.enabled_label is None
    assert effective.provenance['features/baseline_visible_in_graphs'].instance_uuid == municipality.uuid
    assert effective.provenance['features/show_accumulated_effects'].instance_uuid == template.uuid


def test_restore_revision_restores_local_values_and_template_pin(
    municipal: tuple[InstanceConfig, InstanceConfig, User],
) -> None:
    template, municipality, user = municipal
    set_scenario_parameter(municipality, 'inventory_factor', 9, user=user)
    local = NodeConfigFactory.create(instance=municipality, identifier='local_node', name='Original name')
    municipality.publish_instance()
    municipality.refresh_from_db()
    revision = municipality.live_revision
    assert revision is not None
    pinned = municipality.template_revision_id
    template.ensure_spec().params[0].value = 4
    template.save(update_fields=['spec'])
    upgrade_template_instance(municipality, publish_template_instance(template))
    set_scenario_parameter(municipality, 'inventory_factor', 12, user=user)
    type(local).objects.filter(pk=local.pk).update(name='Changed name')
    extra = NodeConfigFactory.create(instance=municipality, identifier='later_node')
    municipality.restore_revision(revision)
    assert municipality.template_revision_id == pinned
    assert municipality.ensure_spec().params == []
    assert municipality.ensure_spec().result_excels == []
    assert municipality.ensure_spec().scenario_overrides[0].param_values == {'inventory_factor': 9}
    local.refresh_from_db()
    extra.refresh_from_db()
    assert local.name == 'Original name'
    assert extra.is_stale is True
    assert {node.identifier for node in build_instance_snapshot(municipality).nodes} == {'outcome', 'local_node'}


def test_export_round_trip_keeps_template_inheritance(municipal: tuple[InstanceConfig, InstanceConfig, User]) -> None:

    template, municipality, user = municipal
    set_scenario_parameter(municipality, 'inventory_factor', 9, user=user)
    municipality.refresh_from_db()
    exported = export_instance(municipality)
    assert exported.template is not None
    assert exported.template.instance.metadata.uuid == template.uuid
    assert exported.instance.spec.params == []
    assert exported.instance.nodes == []
    loaded = InstanceExport.from_serialized_data(exported.model_dump(mode='json'))
    clone = InstanceConfigFactory.create(name='Clone', owner='Test owner', config_source='database', spec=InstanceModelSpec())
    import_instance_copy(clone, loaded)
    assert clone.template_revision_id == municipality.template_revision_id
    assert clone.nodes.count() == 0
    assert clone.ensure_spec().params == []
    assert build_instance_snapshot(clone).spec.scenarios[0].param_values == {'inventory_factor': 9}


def _restore_without_template(template: InstanceConfig, municipality: InstanceConfig) -> tuple[InstanceExport, InstanceConfig]:
    """
    Export a template-built instance, delete it and its template, and import it back.

    The instance is taken out of its framework first: a member's template is the framework's,
    which an import finds rather than installs, while an instance outside a framework brings
    its template along and installs it.
    """
    FrameworkConfig.objects.filter(instance_config=municipality).delete()
    municipality.refresh_from_db()
    exported = export_instance(municipality)
    assert exported.framework is None
    assert exported.template is not None
    organization = str(municipality.organization.uuid)
    municipality.delete()
    template.delete()
    restored = import_instance_export(
        InstanceExport.from_serialized_data(exported.model_dump(mode='json')), organization=organization
    )
    return exported, restored


def test_import_installs_a_missing_bundled_template_under_a_revision_of_this_database(
    municipal: tuple[InstanceConfig, InstanceConfig, User],
) -> None:
    template, municipality, _ = municipal
    exported, restored = _restore_without_template(template, municipality)
    assert exported.template is not None
    base = exported.template.instance
    assert restored.template_revision_id not in (None, exported.instance.template_revision_id)
    effective = build_instance_snapshot(restored)
    assert effective.nodes[0].uuid == base.nodes[0].uuid
    assert effective.provenance['params/inventory_factor'].instance_uuid == base.metadata.uuid


def test_publication_protects_old_template_revision(municipal: tuple[InstanceConfig, InstanceConfig, User]) -> None:

    template, municipality, _ = municipal
    municipality.publish_instance()
    municipality.refresh_from_db()
    old = municipality.template_revision
    assert old is not None
    template.ensure_spec().sample_size = 2
    template.save(update_fields=['spec'])
    upgrade_template_instance(municipality, publish_template_instance(template))
    with pytest.raises(ProtectedError):
        old.delete()


def test_old_flattened_snapshot_restores_sparse_authoring_inputs(
    municipal: tuple[InstanceConfig, InstanceConfig, User],
) -> None:

    _, municipality, user = municipal
    set_scenario_parameter(municipality, 'inventory_factor', 9, user=user)
    municipality.refresh_from_db()
    old_data = build_instance_snapshot(municipality).model_dump(mode='json')
    old_data['schema_version'] = 13
    old_data.pop('snapshot_kind')
    old = Revision.objects.create(
        content_type=ContentType.objects.get_for_model(type(municipality)),
        base_content_type=ContentType.objects.get_for_model(type(municipality)),
        object_id=str(municipality.pk),
        content={'model_snapshot': {'structured': old_data}},
    )
    set_scenario_parameter(municipality, 'inventory_factor', 12, user=user)
    municipality.restore_revision(cast('Revision[InstanceConfig]', old))
    assert municipality.ensure_spec().params == []
    assert municipality.ensure_spec().result_excels == []
    assert municipality.nodes.count() == 0
    assert build_instance_snapshot(municipality).spec.scenarios[0].param_values == {'inventory_factor': 9}


def test_old_override_container_is_migrated_with_scalar_presence(
    municipal: tuple[InstanceConfig, InstanceConfig, User],
) -> None:

    _, municipality, _ = municipal
    data = municipality.ensure_spec().model_dump(mode='json')
    data.update(features={'baseline_visible_in_graphs': True, 'show_accumulated_effects': True}, sample_size=0)
    data['overrides'] = {
        'features': {'baseline_visible_in_graphs': False},
        'theme_identifier': 'local-theme',
        'scenarios': {'default': {'param_values': {'inventory_factor': 9}, 'parameter_types': {'inventory_factor': 'number'}}},
    }
    with connection.cursor() as cursor:
        cursor.execute('UPDATE nodes_instanceconfig SET spec = %s::jsonb WHERE id = %s', (json.dumps(data), municipality.pk))
    migration = import_module('nodes.migrations.0083_authored_template_snapshots')
    migration.migrate_authoring_inputs(apps, connection.schema_editor())
    municipality.refresh_from_db()
    stored = municipality.ensure_spec().model_dump(mode='json')
    assert 'overrides' not in stored
    assert 'sample_size' not in stored
    assert stored['features'] == {'baseline_visible_in_graphs': False}
    assert stored['theme_identifier'] == 'local-theme'
    assert build_instance_snapshot(municipality).spec.scenarios[0].param_values == {'inventory_factor': 9}


def test_export_uses_pinned_template_dataset_body_and_import_remaps_payload_revision(
    municipal: tuple[InstanceConfig, InstanceConfig, User],
) -> None:
    template, municipality, _ = municipal
    node = template.nodes.get_queryset().with_spec().get()
    assert node.spec is not None
    unit = str(node.spec.output_ports[0].unit)
    port = InputPortDef(id=uuid4(), unit=node.spec.output_ports[0].unit)
    node.spec.input_ports = [port]
    node.save(update_fields=['spec'])
    schema = DatasetSchemaFactory.create()
    metric = DatasetMetricFactory.create(schema=schema, name='Value', unit=unit)
    dataset = DatasetFactory.create(
        schema=schema,
        scope_content_type=ContentType.objects.get_for_model(type(template)),
        scope_id=template.pk,
        identifier='reference-input',
    )
    point = DataPointFactory.create(dataset=dataset, metric=metric, date=date(2020, 1, 1), value=42)
    NodeInputPortBinding.objects.create(instance=template, node=node, port_id=port.id, dataset=dataset, metric=metric)
    upgrade_template_instance(municipality, publish_template_instance(template))
    municipality.refresh_from_db()
    type(point).objects.filter(pk=point.pk).update(value=99)

    exported, restored = _restore_without_template(template, municipality)

    assert exported.template is not None
    assert [point.value for point in exported.template.datasets[0].points] == [42], 'the pinned body, not the live row'
    effective = build_instance_snapshot(restored)
    pin = effective.dataset_revisions[0]
    assert pin.revision_id != exported.template.instance.dataset_revisions[0].revision_id
    assert [point['value'] for point in Revision.objects.get(pk=pin.revision_id).content['points']] == [42]
    assert effective.template_content_hash == exported.instance.template_content_hash
    assert isinstance(effective.bindings[0].source, DatasetMetricSource)
    assert effective.bindings[0].source.dataset_revision == pin.revision_id


def test_upgrade_gives_a_new_placeholder_input_the_instances_own_empty_copy(
    municipal: tuple[InstanceConfig, InstanceConfig, User],
) -> None:
    template, municipality, _ = municipal
    upgrade_template_instance(municipality, publish_template_instance(template))
    node = template.nodes.get_queryset().with_spec().get()
    assert node.spec is not None
    unit = node.spec.output_ports[0].unit
    schema = DatasetSchemaFactory.create()
    metric = DatasetMetricFactory.create(schema=schema, name='population', unit=str(unit))
    placeholder = DatasetFactory.create(
        schema=schema,
        scope_content_type=ContentType.objects.get_for_model(type(template)),
        scope_id=template.pk,
        identifier='kommune/population',
        is_external_placeholder=True,
    )
    # The next revision introduces an input every instance has to supply.
    port = InputPortDef(id=uuid4(), unit=unit, binding_owner='instance')
    node.spec.input_ports = [*node.spec.input_ports, port]
    node.save(update_fields=['spec'])
    NodeInputPortBinding.objects.create(instance=template, node=node, port_id=port.id, dataset=placeholder, metric=metric)
    template.invalidate_cache()
    upgrade_template_instance(municipality, publish_template_instance(template))
    municipality.refresh_from_db()

    own = Dataset.objects.for_instance_config(municipality).get(identifier='kommune/population')
    assert own.pk != placeholder.pk
    assert own.schema_id == schema.pk
    assert not own.data_points.exclude(value=None).exists()
    source = {binding.port_id: binding.source for binding in build_instance_snapshot(municipality).bindings}[port.id]
    assert isinstance(source, DatasetMetricSource)
    assert source.dataset_uuid == own.uuid


def test_upgrade_binds_a_new_placeholder_input_to_a_replacement_on_its_schema(
    municipal: tuple[InstanceConfig, InstanceConfig, User],
) -> None:
    """
    A city holding the placeholder's data under its own name gets no second copy.

    testcity-bisko keeps its end energy as `schwerin/final_energy`, a `dataset_replacements`
    target on the schema of `kommune/endenergieverbrauch`. A copy beside it shared its metric
    UUIDs, and the upgraded instance could not be composed.
    """
    template, municipality, _ = municipal
    upgrade_template_instance(municipality, publish_template_instance(template))
    node = template.nodes.get_queryset().with_spec().get()
    assert node.spec is not None
    unit = node.spec.output_ports[0].unit
    schema = DatasetSchemaFactory.create()
    metric = DatasetMetricFactory.create(schema=schema, name='Value', unit=str(unit))
    placeholder = DatasetFactory.create(
        schema=schema,
        scope_content_type=ContentType.objects.get_for_model(type(template)),
        scope_id=template.pk,
        identifier='kommune/energy',
        is_external_placeholder=True,
    )
    replacement = DatasetFactory.create(
        schema=schema,
        scope_content_type=ContentType.objects.get_for_model(type(municipality)),
        scope_id=municipality.pk,
        identifier='city/final_energy',
    )
    port = InputPortDef(id=uuid4(), unit=unit, binding_owner='instance')
    node.spec.input_ports = [*node.spec.input_ports, port]
    node.save(update_fields=['spec'])
    NodeInputPortBinding.objects.create(instance=template, node=node, port_id=port.id, dataset=placeholder, metric=metric)
    template.invalidate_cache()

    upgrade_template_instance(municipality, publish_template_instance(template))
    municipality.refresh_from_db()

    assert not Dataset.objects.for_instance_config(municipality).filter(identifier='kommune/energy').exists()
    snapshot = build_instance_snapshot(municipality)
    source = {binding.port_id: binding.source for binding in snapshot.bindings}[port.id]
    assert isinstance(source, DatasetMetricSource)
    assert (source.dataset, source.dataset_uuid, source.metric_uuid) == ('city/final_energy', replacement.uuid, metric.uuid)
    build_instance_graph(snapshot)


def test_upgrade_copies_a_new_placeholder_whose_shape_only_the_new_revision_declares(
    municipal: tuple[InstanceConfig, InstanceConfig, User],
) -> None:
    """The copy is materialized at once, which resolves its shape in the instance as it is stored."""
    template, municipality, _ = municipal
    upgrade_template_instance(municipality, publish_template_instance(template))
    shape = ShapeSpec(uuid=uuid4(), identifier='kommune/new_shape', dimensions=['sector'])
    spec = template.ensure_spec()
    spec.shapes = [*spec.shapes, shape]
    template.spec = spec
    template.save(update_fields=['spec'])
    node = template.nodes.get_queryset().with_spec().get()
    assert node.spec is not None
    unit = node.spec.output_ports[0].unit
    schema = DatasetSchemaFactory.create()
    metric = DatasetMetricFactory.create(schema=schema, name='share', unit=str(unit))
    placeholder = DatasetFactory.create(
        schema=schema,
        scope_content_type=ContentType.objects.get_for_model(type(template)),
        scope_id=template.pk,
        identifier='kommune/new_input',
        is_external_placeholder=True,
        spec={SHAPE_SPEC_KEY: str(shape.uuid)},
    )
    port = InputPortDef(id=uuid4(), unit=unit, binding_owner='instance')
    node.spec.input_ports = [*node.spec.input_ports, port]
    node.save(update_fields=['spec'])
    NodeInputPortBinding.objects.create(instance=template, node=node, port_id=port.id, dataset=placeholder, metric=metric)
    template.invalidate_cache()

    upgrade_template_instance(municipality, publish_template_instance(template))

    own = Dataset.objects.for_instance_config(municipality).get(identifier='kommune/new_input')
    assert own.spec[SHAPE_SPEC_KEY] == str(shape.uuid)
    assert DatasetMaterialization.objects.filter(dataset=own).exists()


def _rebind_to_new_placeholder(
    template: InstanceConfig, municipality: InstanceConfig, own_identifier: str
) -> tuple[UUID, Dataset]:
    """
    Bind an instance-owned port to a placeholder, give the municipality an override reading its dataset `own_identifier`.

    Then the template reads a different placeholder on that port. Returns the port id and the new placeholder.
    """
    node = template.nodes.get_queryset().with_spec().get()
    assert node.spec is not None
    unit = node.spec.output_ports[0].unit
    port = InputPortDef(id=uuid4(), unit=unit, binding_owner='instance')
    node.spec.input_ports = [*node.spec.input_ports, port]
    node.save(update_fields=['spec'])

    def placeholder(identifier: str) -> tuple[Dataset, DatasetMetric]:
        schema = DatasetSchemaFactory.create()
        metric = DatasetMetricFactory.create(schema=schema, name='Value', unit=str(unit))
        dataset = DatasetFactory.create(
            schema=schema,
            scope_content_type=ContentType.objects.get_for_model(type(template)),
            scope_id=template.pk,
            identifier=identifier,
            is_external_placeholder=True,
        )
        return dataset, metric

    old, old_metric = placeholder('kommune/old_input')
    binding = NodeInputPortBinding.objects.create(instance=template, node=node, port_id=port.id, dataset=old, metric=old_metric)
    template.invalidate_cache()
    upgrade_template_instance(municipality, publish_template_instance(template))
    if own_identifier == old.identifier:
        # The upgrade gave the municipality its own copy; that is what conversion binds, too.
        own = Dataset.objects.for_instance_config(municipality).get(identifier=own_identifier)
        own_metric = old_metric
    else:
        own_schema = DatasetSchemaFactory.create()
        own_metric = DatasetMetricFactory.create(schema=own_schema, name='Value', unit=str(unit))
        own = DatasetFactory.create(
            schema=own_schema,
            scope_content_type=ContentType.objects.get_for_model(type(municipality)),
            scope_id=municipality.pk,
            identifier=own_identifier,
        )
    InputPortBindingSet.objects.filter(instance=municipality, port_uuid=port.id).delete()
    source = DatasetMetricSource(dataset=own_identifier, metric='Value', dataset_uuid=own.uuid, metric_uuid=own_metric.uuid)
    InputPortBindingSet.objects.create(
        instance=municipality,
        node_uuid=node.uuid,
        port_uuid=port.id,
        bindings=[InputBindingSnapshot(node_id=node.uuid, port_id=port.id, source=source)],
    )

    # The next revision reads another dataset on the same port.
    new, new_metric = placeholder('kommune/new_input')
    binding.dataset, binding.metric = new, new_metric
    binding.save(update_fields=['dataset', 'metric'])
    template.invalidate_cache()
    upgrade_template_instance(municipality, publish_template_instance(template))
    municipality.refresh_from_db()
    return port.id, new


def test_upgrade_moves_an_override_of_the_instances_copy_to_the_new_template_dataset(
    municipal: tuple[InstanceConfig, InstanceConfig, User],
) -> None:
    """The override only followed the template, so it follows it to the dataset the port reads now."""
    template, municipality, _ = municipal
    port_id, _new = _rebind_to_new_placeholder(template, municipality, 'kommune/old_input')

    own_new = Dataset.objects.for_instance_config(municipality).get(identifier='kommune/new_input')
    source = {binding.port_id: binding.source for binding in build_instance_snapshot(municipality).bindings}[port_id]
    assert isinstance(source, DatasetMetricSource)
    assert source.dataset_uuid == own_new.uuid


def test_upgrade_keeps_an_override_that_reads_a_replacement_dataset(
    municipal: tuple[InstanceConfig, InstanceConfig, User],
) -> None:
    """A city's own replacement is its choice; a mismatch with the new revision is for it to repair."""
    template, municipality, _ = municipal
    port_id, _new = _rebind_to_new_placeholder(template, municipality, 'city/own_input')

    override = InputPortBindingSet.objects.get(instance=municipality, port_uuid=port_id)
    [binding] = override.bindings
    assert isinstance(binding.source, DatasetMetricSource)
    assert binding.source.dataset == 'city/own_input'


def test_upgrade_points_new_instance_owned_ports_at_the_instances_own_copy(
    municipal: tuple[InstanceConfig, InstanceConfig, User],
) -> None:
    template, municipality, _ = municipal
    node = template.nodes.get_queryset().with_spec().get()
    assert node.spec is not None
    unit = node.spec.output_ports[0].unit
    schema = DatasetSchemaFactory.create()
    metrics = {name: DatasetMetricFactory.create(schema=schema, name=name, unit=str(unit)) for name in ('first', 'second')}

    def plant_parameters(scope: InstanceConfig) -> Dataset:
        return DatasetFactory.create(
            schema=schema,
            scope_content_type=ContentType.objects.get_for_model(type(scope)),
            scope_id=scope.pk,
            identifier='kommune/plant',
        )

    shared, own = plant_parameters(template), plant_parameters(municipality)
    first = InputPortDef(id=uuid4(), unit=unit, binding_owner='instance')
    node.spec.input_ports = [first]
    node.save(update_fields=['spec'])
    NodeInputPortBinding.objects.create(instance=template, node=node, port_id=first.id, dataset=shared, metric=metrics['first'])
    upgrade_template_instance(municipality, publish_template_instance(template))
    assert municipality.binding_overrides.get().port_uuid == first.id

    # The next revision reads the same dataset from a second port, as a split into one port per column does.
    node = template.nodes.get_queryset().with_spec().get()
    assert node.spec is not None
    second = InputPortDef(id=uuid4(), unit=unit, binding_owner='instance')
    node.spec.input_ports = [first, second]
    node.save(update_fields=['spec'])
    NodeInputPortBinding.objects.create(instance=template, node=node, port_id=second.id, dataset=shared, metric=metrics['second'])
    template.invalidate_cache()
    upgrade_template_instance(municipality, publish_template_instance(template))
    municipality.refresh_from_db()

    sources = {binding.port_id: binding.source for binding in build_instance_snapshot(municipality).bindings}
    assert {source.dataset_uuid for source in sources.values() if isinstance(source, DatasetMetricSource)} == {own.uuid}
    second_source = sources[second.id]
    assert isinstance(second_source, DatasetMetricSource)
    assert second_source.metric_uuid == metrics['second'].uuid


def test_export_import_retains_inherited_sources_for_local_nodes(
    municipal: tuple[InstanceConfig, InstanceConfig, User],
) -> None:
    template, municipality, _ = municipal
    shared = template.nodes.get_queryset().with_spec().get()
    local = NodeConfigFactory.create(instance=municipality, identifier='local_target')
    assert local.spec is not None
    assert shared.spec is not None
    port = InputPortDef(id=uuid4(), unit=shared.spec.output_ports[0].unit, binding_owner='instance')
    local.spec.input_ports = [port]
    local.save(update_fields=['spec'])
    NodeInputPortBinding.objects.create(
        instance=municipality, node=local, port_id=port.id, source_node=shared, source_port_id=shared.spec.output_ports[0].id
    )
    exported = export_instance(municipality)
    clone = InstanceConfigFactory.create(
        name='Local edge clone', owner='Test owner', config_source='database', spec=InstanceModelSpec()
    )
    import_instance_copy(clone, exported)
    effective = build_instance_snapshot(clone)
    assert len(effective.bindings) == 1
    binding = effective.bindings[0]
    assert isinstance(binding.source, NodePortSource)
    assert binding.source.node_id == shared.uuid
    own = clone.nodes.get()
    assert binding.node_id == own.uuid
    assert own.uuid != local.uuid
    assert clone.binding_overrides.get().node_uuid == own.uuid


def test_node_owned_dataset_round_trip_preserves_local_ownership(
    municipal: tuple[InstanceConfig, InstanceConfig, User],
) -> None:
    _, municipality, _ = municipal
    local = NodeConfigFactory.create(instance=municipality, identifier='dataset_owner')
    assert local.spec is not None
    port = InputPortDef(id=uuid4(), unit=local.spec.output_ports[0].unit)
    local.spec.input_ports = [port]
    local.save(update_fields=['spec'])
    schema = DatasetSchemaFactory.create()
    metric = DatasetMetricFactory.create(schema=schema, name='Value', unit=str(port.unit))
    dataset = DatasetFactory.create(
        schema=schema,
        scope_content_type=ContentType.objects.get_for_model(type(local)),
        scope_id=local.pk,
        identifier='owned-input',
    )
    DataPointFactory.create(dataset=dataset, metric=metric, date=date(2020, 1, 1), value=13)
    NodeInputPortBinding.objects.create(instance=municipality, node=local, port_id=port.id, dataset=dataset, metric=metric)
    exported = export_instance(municipality)
    assert any(item.meta.identifier == 'owned-input' for item in exported.datasets)
    clone = InstanceConfigFactory.create(
        name='Owner clone', owner='Test owner', config_source='database', spec=InstanceModelSpec()
    )
    import_instance_copy(clone, exported)
    own = clone.nodes.get()
    effective = build_instance_snapshot(clone)
    copied = next(item for item in effective.nodes if item.uuid == own.uuid)
    assert len(copied.datasets) == 1
    assert copied.datasets[0].identifier == 'owned-input'
    assert len(effective.bindings) == 1


def _strings_outside_provenance(value: object) -> set[str]:
    """Every string and key in a dumped document, except under a ``copy_of`` key."""
    if isinstance(value, dict):
        found = {str(key) for key in value}
        for key, item in value.items():
            if key != 'copy_of':
                found |= _strings_outside_provenance(item)
        return found
    if isinstance(value, list):
        return set().union(*(_strings_outside_provenance(item) for item in value))
    return {value} if isinstance(value, str) else set()


def test_a_rekeyed_municipality_copies_its_own_and_refers_to_the_template(
    municipal: tuple[InstanceConfig, InstanceConfig, User],
) -> None:
    """A copy mints the municipality's own uuids and keeps every reference into the template."""
    template, municipality, _ = municipal
    shared = template.nodes.get_queryset().with_spec().get()
    assert shared.spec is not None
    local = NodeConfigFactory.create(instance=municipality, identifier='local_target')
    assert local.spec is not None
    edge_port = InputPortDef(id=uuid4(), unit=shared.spec.output_ports[0].unit, binding_owner='instance')
    data_port = InputPortDef(id=uuid4(), unit=local.spec.output_ports[0].unit)
    local.spec.input_ports = [edge_port, data_port]
    local.save(update_fields=['spec'])
    NodeInputPortBinding.objects.create(
        instance=municipality, node=local, port_id=edge_port.id, source_node=shared, source_port_id=shared.spec.output_ports[0].id
    )
    schema = DatasetSchemaFactory.create()
    metric = DatasetMetricFactory.create(schema=schema, name='Value', unit=str(data_port.unit))
    dataset = DatasetFactory.create(
        schema=schema, scope_content_type=ContentType.objects.get_for_model(type(local)), scope_id=local.pk, identifier='owned'
    )
    point = DataPointFactory.create(dataset=dataset, metric=metric, date=date(2020, 1, 1), value=13)
    NodeInputPortBinding.objects.create(instance=municipality, node=local, port_id=data_port.id, dataset=dataset, metric=metric)
    exported = export_instance(municipality)

    copy, rekeying = exported.rekeyed()

    assert copy.template == exported.template
    framework = municipality.framework_config.framework
    assert rekeying.outside() == {'framework': {framework.uuid}}, 'all else outside the municipality is in the bundled template'
    owned = {local.uuid, edge_port.id, data_port.id, dataset.uuid, metric.uuid, point.uuid, municipality.uuid}
    assert owned <= rekeying.mapping.keys()
    assert shared.uuid not in rekeying.mapping
    assert {str(item) for item in owned}.isdisjoint(
        _strings_outside_provenance(copy.model_dump(mode='json', exclude={'template'}))
    )
    assert copy.instance.copy_of == municipality.uuid
    (copied_local,) = (node for node in copy.instance.nodes if node.identifier == 'local_target')
    assert copied_local.uuid == rekeying.mapping[local.uuid]
    (edge,) = (binding for binding in copy.instance.bindings if binding.port_id == rekeying.mapping[edge_port.id])
    assert edge.node_id == copied_local.uuid
    assert isinstance(edge.source, NodePortSource)
    assert edge.source.node_id == shared.uuid
    (body,) = (item for item in copy.datasets if item.meta.identifier == 'owned')
    assert body.meta.id == rekeying.mapping[dataset.uuid]
    assert [p.id for p in body.points] == [rekeying.mapping[point.uuid]]

    clone = InstanceConfigFactory.create(
        name='Rekeyed clone', owner='Test owner', config_source='database', spec=InstanceModelSpec()
    )
    import_instance_copy(clone, exported)
    assert clone.nodes.get().identifier == 'local_target'


def _comparable(export: InstanceExport) -> dict:
    """Return the part of an export a round trip promises to keep: not when, from where, or the edit token."""
    dumped = export.model_dump(mode='json', exclude={'exported_at', 'exported_from', 'draft_head_token', 'pages'})
    for key in ('exported_at', 'exported_from'):
        (dumped.get('template') or {}).pop(key, None)
    return dumped


def test_a_member_municipality_round_trips_with_its_membership_and_measures(
    municipal: tuple[InstanceConfig, InstanceConfig, User],
) -> None:
    """A restore finds the framework and its template here, and brings back the membership and its measures."""
    from frameworks.models import Measure, MeasureDataPoint, MeasureTemplate, Section

    template, municipality, _ = municipal
    shared = template.nodes.get_queryset().with_spec().get()
    assert shared.spec is not None
    local = NodeConfigFactory.create(instance=municipality, identifier='local_target')
    assert local.spec is not None
    port = InputPortDef(id=uuid4(), unit=shared.spec.output_ports[0].unit, binding_owner='instance')
    local.spec.input_ports = [port]
    local.save(update_fields=['spec'])
    # As the editor stores a template-built instance's selections: by uuid, not by template rows.
    InputPortBindingSet.objects.create(
        instance=municipality,
        node_uuid=local.uuid,
        port_uuid=port.id,
        bindings=[
            InputBindingSnapshot(
                uuid=uuid4(),
                node_id=local.uuid,
                port_id=port.id,
                source=NodePortSource(node_id=shared.uuid, port_id=shared.spec.output_ports[0].id),
            )
        ],
    )
    config = municipality.framework_config
    config.organization_name = 'Gifhorn'
    config.organization_identifier = '03151009'
    config.save(update_fields=['organization_name', 'organization_identifier'])
    section = Section.add_root(instance=Section(framework=config.framework, name='Root'))
    measure_template = MeasureTemplate.objects.create(section=section, name='Energy', unit='MWh/a')
    measure = Measure.objects.create(framework_config=config, measure_template=measure_template, internal_notes='metered')
    MeasureDataPoint.objects.create(measure=measure, year=2020, value=42.0, default_value=7.0)
    municipality.refresh_from_db()
    before = export_instance(municipality)
    assert before.framework is not None
    assert [m.template for m in before.framework.measures] == [measure_template.uuid]

    document = InstanceExport.from_serialized_data(before.model_dump(mode='json'))
    restored = import_instance_export(document, replace=True)

    assert restored.template_revision_id == municipality.template_revision_id, 'the template is found, not installed'
    assert restored.framework_config.organization_identifier == '03151009'
    after = export_instance(restored)
    assert _comparable(after) == _comparable(before)


def test_a_template_others_inherit_from_is_not_replaced(municipal: tuple[InstanceConfig, InstanceConfig, User]) -> None:
    """Its heirs pin revisions of its row, which a replacement does not keep."""
    template, _, _ = municipal
    with pytest.raises(InstanceImportError, match='is the template of'):
        import_instance_export(export_instance(template), replace=True)


def test_a_replaced_template_stays_its_frameworks_template(municipal: tuple[InstanceConfig, InstanceConfig, User]) -> None:
    template, municipality, _ = municipal
    framework = municipality.framework_config.framework
    municipality.delete()
    restored = import_instance_export(export_instance(template), replace=True)
    framework.refresh_from_db()
    assert framework.template_instance == restored
    assert restored.pk != template.pk


def test_rekeying_needs_the_template_bundled(municipal: tuple[InstanceConfig, InstanceConfig, User]) -> None:
    _, municipality, _ = municipal
    exported = export_instance(municipality).model_copy(update={'template': None})
    with pytest.raises(ValueError, match='needs the template bundled'):
        exported.rekeyed()


def test_local_scenario_values_preserve_framework_authored_values(
    municipal: tuple[InstanceConfig, InstanceConfig, User],
) -> None:
    template, municipality, user = municipal
    template.ensure_spec().scenarios[0].param_values['fixed_factor'] = 8
    template.save(update_fields=['spec'])
    upgrade_template_instance(municipality, publish_template_instance(template))
    set_scenario_parameter(municipality, 'inventory_factor', 9, user=user)
    municipality.refresh_from_db()
    effective = build_instance_snapshot(municipality)
    assert effective.composition_errors == []
    assert effective.spec.scenarios[0].param_values == {'fixed_factor': 8, 'inventory_factor': 9}
    origin = effective.parameter_value_origin('fixed_factor', 'default')
    assert origin is not None
    assert origin.instance_uuid == template.uuid


def test_invalid_local_value_does_not_claim_effective_value_provenance(
    municipal: tuple[InstanceConfig, InstanceConfig, User],
) -> None:
    template, municipality, user = municipal
    set_scenario_parameter(municipality, 'inventory_factor', 9, scenario_id='weather', user=user)
    parameter = next(item for item in template.ensure_spec().params if item.local_id == 'inventory_factor')
    assert isinstance(parameter, NumberParameter)
    parameter.max_value = 5
    template.save(update_fields=['spec'])
    upgrade_template_instance(municipality, publish_template_instance(template))
    municipality.refresh_from_db()
    effective = build_instance_snapshot(municipality)
    assert effective.composition_errors
    assert 'inventory_factor' not in effective.spec.scenarios[1].param_values
    origin = effective.parameter_value_origin('inventory_factor', 'weather')
    assert origin is not None
    assert origin.instance_uuid == template.uuid


def test_imported_edition_does_not_publish_an_existing_template_draft(
    municipal: tuple[InstanceConfig, InstanceConfig, User],
) -> None:
    _, municipality, _ = municipal
    exported = export_instance(municipality)
    assert exported.template is not None
    existing = InstanceConfigFactory.create(
        name='Unpublished template draft',
        owner='Test owner',
        config_source='database',
        spec=InstanceModelSpec(sample_size=17),
        live=False,
    )
    assert existing.live_revision_id is None
    exported.template.instance.metadata.uuid = existing.uuid
    exported.instance.template_content_hash = snapshot_content_hash(exported.template.instance)
    # The stand-in template is not the framework's, so the copy stays outside the framework.
    exported.framework = None
    clone = InstanceConfigFactory.create(
        name='Edition clone', owner='Test owner', config_source='database', spec=InstanceModelSpec()
    )
    import_instance_copy(clone, exported)
    existing.refresh_from_db()
    assert existing.live_revision_id is None
    assert existing.live is False
    assert existing.ensure_spec().sample_size == 17
    assert existing.nodes.count() == 0
    assert build_instance_snapshot(clone).nodes
