import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, ClassVar
from uuid import uuid4

from django.core.cache import cache
from django.db import connection
from django.test.utils import CaptureQueriesContext
from django.utils import timezone

import pytest

from kausal_common.datasets.tests.factories import DatasetFactory, DatasetMetricFactory

from paths.context import PathsObjectCache

from frameworks.tests.factories import FrameworkFactory
from nodes.defs.binding_def import DatasetBindingDef, EdgeBindingDef, NodePortRef
from nodes.defs.graph import DatasetMeta, DatasetMetricMeta
from nodes.defs.instance_defs import InstanceMetadata, InstanceModelSpec
from nodes.defs.node_defs import NodeSpec
from nodes.defs.port_def import InputPort, InputPortDeclaration, InputPortDef, OutputPortDef
from nodes.instance_graph import InstanceGraph, NodeMeta, build_instance_graph
from nodes.instance_graph_cache import (
    LoadedInstanceSnapshot,
    ResolvedInstanceSource,
    _build_graph,
    _dump_graph,
    _load_graph,
    get_instance_graph,
    resolve_instance_source,
)
from nodes.instance_serialization import (
    DatasetMetricSource,
    InputBindingSnapshot,
    InstanceSnapshot,
    NodePortSource,
    NodeSnapshot,
    build_instance_snapshot,
    export_instance,
    import_instance_copy,
)
from nodes.models import NodeInputPortBinding, PreferredInstanceSource
from nodes.node import Node
from nodes.template_graph import publish_template_instance, snapshot_content_hash
from nodes.tests.factories import InstanceConfigFactory, InstanceFactory, NodeConfigFactory
from nodes.units import unit_registry

if TYPE_CHECKING:
    from nodes.defs.port_def import InputPortDeclaration

pytestmark = pytest.mark.django_db


class DeclarativePairedNode(Node):
    input_port_declarations: ClassVar[tuple[InputPortDeclaration, ...]] = (InputPort.repeatable('impact', paired_output=True),)


class DeclarativePairedWithAuxiliaryNode(DeclarativePairedNode):
    input_port_declarations = (*DeclarativePairedNode.input_port_declarations, InputPort.multi('auxiliary', required=False))


class DeclarativePairedMultiNode(Node):
    input_port_declarations = (InputPort.multi('impact', aggregation='sum', paired_output=True),)


@pytest.mark.parametrize('direction', ['input', 'output'])
def test_paired_multi_input_multiplicity_survives_port_creation(direction: str) -> None:
    meta = NodeMeta(id=uuid4(), node_class_path='nodes.tests.test_instance_graph.DeclarativePairedMultiNode', spec=NodeSpec())
    unit = unit_registry.parse_units('kWh')
    if direction == 'input':
        spec = meta.add_input_port(InputPortDef(id=uuid4(), identifier='energy', unit=unit, quantity='energy', multi=True))
    else:
        spec = meta.add_output_port(OutputPortDef(id=uuid4(), identifier='energy', unit=unit, quantity='energy'))
    assert spec.input_ports[0].multi is True
    assert spec.input_ports[0].paired_output_port_id == spec.output_ports[0].id


@pytest.mark.parametrize('direction', ['input', 'output'])
def test_add_paired_port_returns_validated_spec_without_mutating_graph(direction: str) -> None:
    auxiliary = InputPortDef(id=uuid4(), identifier='auxiliary', role='auxiliary', multi=True)
    spec = NodeSpec(input_ports=[auxiliary])
    meta = NodeMeta(
        id=uuid4(),
        node_class_path='nodes.tests.test_instance_graph.DeclarativePairedWithAuxiliaryNode',
        spec=spec,
    )
    graph = InstanceGraph(instance_id=uuid4(), metadata=InstanceMetadata(), spec=InstanceModelSpec(), nodes=(meta,))
    original_inputs = meta.spec.input_port_by_id
    original_outputs = meta.spec.output_port_by_id
    port_id = uuid4()
    unit = unit_registry.parse_units('kWh')
    if direction == 'input':
        new_spec = meta.add_input_port(InputPortDef(id=port_id, identifier='energy', role='impact', unit=unit, quantity='energy'))
        assert new_spec.input_port_by_id[port_id].paired_output_port_id == new_spec.output_ports[0].id
    else:
        new_spec = meta.add_output_port(OutputPortDef(id=port_id, identifier='energy', unit=unit, quantity='energy'))
        assert new_spec.input_ports[0].paired_output_port_id == port_id
    assert new_spec.input_ports[0].role == 'impact'
    assert new_spec.input_ports[0].is_editable is False
    assert new_spec.input_ports[0].id != new_spec.output_ports[0].id
    assert new_spec.input_ports[1] == auxiliary
    assert new_spec.output_ports[0].column_id == 'energy'
    assert meta.graph is graph
    assert meta.spec.input_port_by_id == original_inputs == {auxiliary.id: auxiliary}
    assert meta.spec.output_port_by_id == original_outputs == {}


def test_add_unpaired_input_on_paired_node_does_not_create_output() -> None:
    meta = NodeMeta(
        id=uuid4(), node_class_path='nodes.tests.test_instance_graph.DeclarativePairedWithAuxiliaryNode', spec=NodeSpec()
    )
    port = InputPortDef(id=uuid4(), role='auxiliary', multi=True)
    spec = meta.add_input_port(port)
    assert spec.input_ports == [port]
    assert spec.output_ports == []


def test_add_empty_paired_input_uses_neutral_defaults_without_existing_outputs() -> None:
    meta = NodeMeta(id=uuid4(), node_class_path='nodes.tests.test_instance_graph.DeclarativePairedNode', spec=NodeSpec())
    input_id = uuid4()
    spec = meta.add_input_port(InputPortDef(id=input_id))
    assert spec.input_ports[0].id == input_id
    assert spec.input_ports[0].identifier == 'impact'
    assert spec.input_ports[0].quantity == 'number'
    assert spec.input_ports[0].unit == unit_registry.dimensionless
    assert spec.input_ports[0].paired_output_port_id == spec.output_ports[0].id


def test_add_paired_port_rejects_duplicate_identifiers() -> None:
    meta = NodeMeta(id=uuid4(), node_class_path='nodes.tests.test_instance_graph.DeclarativePairedNode', spec=NodeSpec())
    unit = unit_registry.parse_units('kWh')
    first = InputPortDef(id=uuid4(), identifier='energy', unit=unit, quantity='energy')
    spec = meta.add_input_port(first)
    meta = NodeMeta(id=meta.id, node_class_path=meta.node_class_path, spec=spec)
    with pytest.raises(ValueError, match=r'Duplicate .* port identifier'):
        meta.add_input_port(first.model_copy(update={'id': uuid4()}))


def _snapshot() -> InstanceSnapshot:
    source_id, target_id = uuid4(), uuid4()
    output_id, input_id = uuid4(), uuid4()
    unit = unit_registry.parse_units('t/a')
    return InstanceSnapshot(
        metadata=InstanceMetadata(uuid=uuid4(), identifier='test', name='Test'),
        spec=InstanceModelSpec(),
        nodes=[
            NodeSnapshot(
                uuid=source_id,
                identifier='source',
                spec=NodeSpec(output_ports=[OutputPortDef(id=output_id, unit=unit)]),
            ),
            NodeSnapshot(
                uuid=target_id,
                identifier='target',
                spec=NodeSpec(input_ports=[InputPortDef(id=input_id, unit=unit)]),
            ),
        ],
        bindings=[
            InputBindingSnapshot(
                uuid=uuid4(),
                node_id=target_id,
                port_id=input_id,
                source=NodePortSource(node_id=source_id, port_id=output_id),
            )
        ],
    )


def _database_config():
    instance = InstanceFactory.create()
    return InstanceConfigFactory.create(
        identifier=instance.id,
        instance=instance,
        config_source='database',
        spec=InstanceModelSpec(),
    )


def test_graph_round_trip_binds_children_and_omits_derived_state() -> None:
    graph = build_instance_graph(_snapshot())

    assert graph.nodes[0].graph is graph
    assert graph.bindings[0].graph is graph
    assert graph.topological_order == tuple(node.id for node in graph.nodes)

    dumped = _dump_graph(graph)
    public = json.loads(dumped)
    assert 'node_by_id' not in public
    assert 'topological_order' not in public
    assert 'diagnostics' not in public
    assert '_graph' not in public
    assert all('_graph' not in node for node in public['nodes'])
    assert all('_graph' not in binding for binding in public['bindings'])

    reloaded = _load_graph(dumped)
    assert reloaded == graph
    assert reloaded.model_dump(mode='json') == graph.model_dump(mode='json')
    assert reloaded.nodes[0].graph is reloaded
    assert reloaded.bindings[0].graph is reloaded


def test_graph_owned_values_reject_unbound_navigation_rebinding_and_copy() -> None:
    node = NodeMeta(
        id=uuid4(),
        identifier='node',
        node_class_path='nodes.simple.AdditiveNode',
        spec=NodeSpec(),
    )
    with pytest.raises(RuntimeError, match='not bound'):
        _ = node.graph

    first = InstanceGraph(instance_id=uuid4(), metadata=InstanceMetadata(), spec=InstanceModelSpec(), nodes=(node,))
    second = InstanceGraph(instance_id=uuid4(), metadata=InstanceMetadata(), spec=InstanceModelSpec())
    with pytest.raises(RuntimeError, match='already bound'):
        node._bind_graph(second)
    with pytest.raises(RuntimeError, match='cannot be copied'):
        node.model_copy()
    assert node.graph is first


def test_invalid_references_are_diagnostics_but_cycles_are_not_orderable() -> None:
    graph = build_instance_graph(_snapshot())
    source, target = graph.nodes
    broken = EdgeBindingDef(
        id=uuid4(),
        port_ref=NodePortRef(node_uuid=source.id, node_id='source', port_id=uuid4()),
        from_ref=NodePortRef(
            node_uuid=target.id,
            node_id='target',
            port_id=target.spec.input_ports[0].id,
        ),
    )
    graph_data = graph.model_dump(mode='python')
    graph_data['bindings'] = [*graph_data['bindings'], broken.model_dump(mode='python')]
    cyclic = InstanceGraph.model_validate(graph_data)

    codes = {diagnostic.code for diagnostic in cyclic.diagnostics}
    assert {'unknown_input_port', 'unknown_output_port', 'directed_cycle'} <= codes
    with pytest.raises(ValueError, match='directed cycle'):
        _ = cyclic.topological_order


def test_draft_graph_cache_round_trips_through_l2_and_invalidates(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _database_config()
    object_cache = PathsObjectCache()
    source = resolve_instance_source(config, PreferredInstanceSource.DRAFT)
    cache.delete(source.cache_key)

    first = get_instance_graph(config, PreferredInstanceSource.DRAFT, object_cache=object_cache)
    object_cache.instance_graphs.clear()
    monkeypatch.setattr(
        'nodes.instance_graph_cache._build_graph',
        lambda *_args, **_kwargs: pytest.fail('L2 cache miss'),
    )
    second = get_instance_graph(
        config,
        PreferredInstanceSource.DRAFT,
        object_cache=object_cache,
        snapshot_loader=lambda: pytest.fail('L2 hit must not load a snapshot'),
    )
    assert second is not first
    assert second.model_dump(mode='json') == first.model_dump(mode='json')

    old_key = source.cache_key
    config.cache_invalidated_at = timezone.now() + timedelta(seconds=1)
    config.save(update_fields=['cache_invalidated_at'])
    updated = resolve_instance_source(config, PreferredInstanceSource.DRAFT)
    assert updated.cache_key != old_key


def test_source_keys_track_published_revision_and_yaml_content(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _database_config()
    config.publish_instance()
    config.refresh_from_db()
    published = resolve_instance_source(config, PreferredInstanceSource.PUBLISHED)

    config.cache_invalidated_at = timezone.now() + timedelta(seconds=1)
    config.save(update_fields=['cache_invalidated_at'])
    assert resolve_instance_source(config, PreferredInstanceSource.PUBLISHED) == published

    config.publish_instance()
    config.refresh_from_db()
    assert resolve_instance_source(config, PreferredInstanceSource.PUBLISHED) != published

    config.config_source = 'yaml'
    monkeypatch.setattr(type(config), 'get_yaml_config_entrypoint', lambda _self: Path('test.yaml').resolve())
    yaml_config = SimpleNamespace(meta=SimpleNamespace(mtime_hash='first'))
    monkeypatch.setattr('nodes.instance_graph_cache._load_yaml_config', lambda _config: yaml_config)
    first_yaml = resolve_instance_source(config, PreferredInstanceSource.DRAFT)
    yaml_config.meta.mtime_hash = 'second'
    assert resolve_instance_source(config, PreferredInstanceSource.DRAFT) != first_yaml


def test_graph_construction_does_not_query_dataset_payloads() -> None:
    config = _database_config()
    unit = unit_registry.parse_units('t/a')
    port_id = uuid4()
    node = NodeConfigFactory.create(
        instance=config,
        spec=NodeSpec(input_ports=[InputPortDef(id=port_id, unit=unit)]),
    )
    dataset = DatasetFactory.create(identifier='structural', scope=config)
    metric = DatasetMetricFactory.create(schema=dataset.schema, name='value', unit='t/a')
    NodeInputPortBinding.objects.create(
        instance=config,
        node=node,
        port_id=port_id,
        dataset=dataset,
        metric=metric,
    )

    with CaptureQueriesContext(connection) as queries:
        graph = get_instance_graph(config, PreferredInstanceSource.DRAFT, refresh=True)

    assert len(graph.datasets) == 1
    binding = graph.bindings[0]
    assert isinstance(binding, DatasetBindingDef)
    assert binding.target_node.id == node.uuid
    assert binding.target_port.id == port_id
    assert binding.dataset.id == dataset.uuid
    assert binding.metric.id == metric.uuid
    sql = '\n'.join(query['sql'].lower() for query in queries.captured_queries)
    assert 'data_point' not in sql
    assert 'datapoint' not in sql


def test_snapshot_catalog_keeps_dataset_references_stable_across_renames() -> None:
    config = _database_config()
    unit = unit_registry.parse_units('t/a')
    port_id = uuid4()
    node = NodeConfigFactory.create(
        instance=config,
        spec=NodeSpec(input_ports=[InputPortDef(id=port_id, unit=unit)]),
    )
    dataset = DatasetFactory.create(identifier='before-dataset', scope=config)
    metric = DatasetMetricFactory.create(schema=dataset.schema, name='before_metric', unit='t/a')
    stored = NodeInputPortBinding.objects.create(
        instance=config,
        node=node,
        port_id=port_id,
        dataset=dataset,
        metric=metric,
    )
    snapshot = build_instance_snapshot(config)

    dataset.identifier = 'after-dataset'
    dataset.save(update_fields=['identifier'])
    metric.name = 'after_metric'
    metric.save(update_fields=['name'])

    graph = build_instance_graph(snapshot)
    binding = graph.binding_by_id[stored.uuid]
    assert isinstance(binding, DatasetBindingDef)
    assert binding.dataset.id == dataset.uuid
    assert binding.dataset.identifier == 'before-dataset'
    assert binding.metric.id == metric.uuid
    assert binding.metric.identifier == 'before_metric'


def test_template_role_survives_snapshot_and_graph_cache_without_inheriting() -> None:
    template = _database_config()
    FrameworkFactory.create(template_instance=template)
    template = type(template).objects.get(pk=template.pk)
    snapshot = build_instance_snapshot(template)
    assert snapshot.metadata.is_template
    graph = build_instance_graph(snapshot)
    assert _load_graph(_dump_graph(graph)).is_template
    revision = publish_template_instance(template)
    follower = InstanceConfigFactory.create(
        name='Follower',
        config_source='database',
        template_revision=revision,
        spec=InstanceModelSpec(),
    )
    composed = build_instance_snapshot(follower)
    assert composed.snapshot_kind == 'composed'
    assert not build_instance_graph(composed).is_template
    copied = InstanceConfigFactory.create(name='Copied template', config_source='database', spec=InstanceModelSpec())
    import_instance_copy(copied, export_instance(template))
    assert not build_instance_graph(build_instance_snapshot(copied)).is_template


def test_legacy_template_role_is_filled_without_modifying_frozen_metadata() -> None:
    template = _database_config()
    FrameworkFactory.create(template_instance=template)
    template = type(template).objects.get(pk=template.pk)
    data = build_instance_snapshot(template).model_dump(mode='json')
    data['metadata'].pop('is_template')
    legacy = InstanceSnapshot.model_validate(data)
    assert legacy.model_dump(mode='json') == data
    original_hash = snapshot_content_hash(legacy)
    hydrated = legacy.with_instance_role(template)
    assert hydrated.metadata.is_template
    assert snapshot_content_hash(legacy) == original_hash
    assert 'is_template' not in legacy.metadata.model_fields_set
    source = resolve_instance_source(template, PreferredInstanceSource.PUBLISHED)
    graph = _build_graph(template, source, LoadedInstanceSnapshot(legacy, legacy.schema_version))
    assert graph.is_template


def test_yaml_graph_completes_datasets_the_mirror_does_not_hold() -> None:
    """A YAML `datasets:` entry has no metrics, and the mirror holds no row for a DVC-only dataset."""
    config = _database_config()
    node_id, port_id = uuid4(), uuid4()
    unit = unit_registry.parse_units('t/a')
    declared = DatasetMeta(id=uuid4(), identifier='module/declared', schema_id=uuid4(), is_editable=False)
    snapshot = InstanceSnapshot(
        metadata=InstanceMetadata(uuid=uuid4(), identifier='test', name='Test'),
        spec=InstanceModelSpec(),
        datasets=[declared],
        nodes=[NodeSnapshot(uuid=node_id, identifier='reader', spec=NodeSpec(input_ports=[InputPortDef(id=port_id, unit=unit)]))],
        bindings=[
            InputBindingSnapshot(
                node_id=node_id, port_id=port_id, source=DatasetMetricSource(dataset='module/declared', metric='emissions')
            ),
            InputBindingSnapshot(
                node_id=node_id,
                port_id=port_id,
                position=1,
                source=DatasetMetricSource(dataset='module/undeclared', metric='Value'),
            ),
        ],
    )
    source = ResolvedInstanceSource(instance_uuid=str(config.uuid), kind='yaml', version='test')

    graph = _build_graph(config, source, LoadedInstanceSnapshot(snapshot, snapshot.schema_version))

    datasets = {dataset.identifier: dataset for dataset in graph.datasets}
    assert datasets.keys() == {'module/declared', 'module/undeclared'}
    assert datasets['module/declared'].id == declared.id
    assert all(dataset.is_external_placeholder for dataset in datasets.values())
    assert [metric.identifier for metric in datasets['module/declared'].metrics] == ['emissions']
    assert datasets['module/declared'].metrics[0].unit == str(unit)
    bindings = [binding for binding in graph.bindings if isinstance(binding, DatasetBindingDef)]
    assert {binding.external_metric_id for binding in bindings} == {'emissions', 'Value'}


def test_yaml_loader_graph_treats_declared_datasets_as_dvc_sources(tmp_path: Path) -> None:
    """
    A `datasets:` entry in YAML has a parser-invented UUID, so it is no database row.

    The graph the loader builds (which `test_instance` validates) must mark it external, as
    `get_instance_graph()` does, or shape validation looks the UUID up in the database and fails.
    """
    from nodes.instance_loader import InstanceLoader

    yaml_path = tmp_path / 'test.yaml'
    yaml_path.write_text(
        """
id: declared-datasets
default_language: en
name: Declared datasets
owner: Owner
target_year: 2030
reference_year: 2020
minimum_historical_year: 2020
maximum_historical_year: 2020
dataset_repo:
  url: https://example.invalid/repo.git
datasets:
- id: module/declared
  name_en: Declared
  is_editable: true
  metrics:
  - id: emissions
    label_en: Emissions
nodes:
- id: reader
  name: Reader
  type: simple.AdditiveNode2
  quantity: emissions
  unit: t/a
  input_datasets:
  - id: module/declared
    column: emissions
""".lstrip()
    )

    graph = InstanceLoader.from_yaml(yaml_path).context.instance_graph

    assert graph is not None
    (dataset,) = (dataset for dataset in graph.datasets if dataset.identifier == 'module/declared')
    assert dataset.is_external_placeholder
    assert dataset.is_editable


def test_graph_cache_key_changes_when_instance_becomes_template() -> None:
    config = _database_config()
    before = resolve_instance_source(config, PreferredInstanceSource.DRAFT)
    FrameworkFactory.create(template_instance=config)
    refreshed = type(config).objects.get(pk=config.pk)
    after = resolve_instance_source(refreshed, PreferredInstanceSource.DRAFT)
    assert before.cache_key != after.cache_key


def test_uncertain_nodes_follow_declared_metrics_downstream() -> None:
    def node(identifier: str) -> NodeMeta:
        return NodeMeta(
            id=uuid4(),
            identifier=identifier,
            node_class_path='nodes.simple.AdditiveNode',
            spec=NodeSpec(
                input_ports=[InputPortDef(id=uuid4())],
                output_ports=[OutputPortDef(id=uuid4(), unit=unit_registry.parse_units('t/a'))],
            ),
        )

    def edge(source: NodeMeta, target: NodeMeta) -> EdgeBindingDef:
        return EdgeBindingDef(
            id=uuid4(),
            port_ref=NodePortRef(node_uuid=target.id, node_id=str(target.identifier), port_id=target.spec.input_ports[0].id),
            from_ref=NodePortRef(node_uuid=source.id, node_id=str(source.identifier), port_id=source.spec.output_ports[0].id),
        )

    def reads(target: NodeMeta, dataset: DatasetMeta, metric: DatasetMetricMeta) -> DatasetBindingDef:
        return DatasetBindingDef(
            id=uuid4(),
            port_ref=NodePortRef(node_uuid=target.id, node_id=str(target.identifier), port_id=target.spec.input_ports[0].id),
            dataset_uuid=dataset.id,
            metric_uuid=metric.id,
        )

    certain = DatasetMetricMeta(id=uuid4(), identifier='certain')
    uncertain = DatasetMetricMeta(id=uuid4(), identifier='uncertain', uncertain=True)
    dataset = DatasetMeta(id=uuid4(), schema_id=uuid4(), metrics=(certain, uncertain))
    # factor -> emissions -> total <- activity; side reads only the certain metric.
    factor, activity, emissions, total, side = (node(name) for name in ('factor', 'activity', 'emissions', 'total', 'side'))
    graph = InstanceGraph(
        instance_id=uuid4(),
        metadata=InstanceMetadata(),
        spec=InstanceModelSpec(),
        nodes=(factor, activity, emissions, total, side),
        datasets=(dataset,),
        bindings=(
            reads(factor, dataset, uncertain),
            reads(activity, dataset, certain),
            reads(side, dataset, certain),
            edge(factor, emissions),
            edge(emissions, total),
            edge(activity, total),
        ),
    )

    assert graph.uncertain_node_ids == {factor.id, emissions.id, total.id}
