"""A sample run: datasets with uncertain metrics give each sample's values, and only their readers are recomputed."""

from datetime import date
from decimal import Decimal
from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np
import polars as pl
import pytest

from kausal_common.datasets.models import DataPoint, Dataset
from kausal_common.datasets.tests.factories import DataPointFactory, DatasetFactory, DatasetMetricFactory

from datasets.defs import UNCERTAIN_SPEC_KEY
from datasets.distributions import set_data_point_distribution
from datasets.materialization import materialize_dataset
from datasets.runtime import DBDataset, SerializedDBDataset
from datasets.snapshot import data_point_variable_id
from nodes.constants import SAMPLE_COLUMN, VALUE_COLUMN, YEAR_COLUMN
from nodes.defs.instance_defs import InstanceModelSpec, YearsSpec
from nodes.defs.node_defs import NodeSpec, SimpleConfig
from nodes.defs.port_def import InputPortDef, OutputPortDef
from nodes.models import InstanceConfig, NodeConfig, NodeInputPortBinding, PreferredInstanceSource
from nodes.node_cache import HashingState
from nodes.tests.factories import InstanceConfigFactory, InstanceFactory
from nodes.uncertainty.distributions import Normal
from nodes.uncertainty.reference import run_samples
from nodes.uncertainty.sample_frames import unstack_samples
from nodes.uncertainty.sampling import ActiveSample, AllSamples, SampleDesign, UncertainVariable, sample
from nodes.uncertainty.vectorised import run_all_samples
from nodes.units import unit_registry

if TYPE_CHECKING:
    from common.polars import PathsDataFrame

pytestmark = pytest.mark.django_db

DESIGN = SampleDesign(size=8, seed=5)
DISTRIBUTION = Normal(mean=10, sd=2)


def _instance() -> InstanceConfig:
    instance = InstanceFactory.create()
    spec = InstanceModelSpec(years=YearsSpec(reference=2020, min_historical=2020, max_historical=2020, target=2030))
    spec.features.use_datasets_from_db = True
    return InstanceConfigFactory.create(
        identifier=instance.id, instance=instance, config_source='database', owner='Test Owner', spec=spec
    )


def _node_reading(ic: InstanceConfig, identifier: str, *, uncertain: bool, empty_year: int | None = None) -> int | None:
    dataset = DatasetFactory.create(identifier=f'test/{identifier}', scope=ic)
    metric = DatasetMetricFactory.create(
        schema=dataset.schema, name='value', label='Value', unit='t/a', spec={UNCERTAIN_SPEC_KEY: True} if uncertain else {}
    )
    point = DataPointFactory.create(dataset=dataset, metric=metric, date=date(2020, 1, 1), value=Decimal(4))
    if empty_year is not None:
        DataPointFactory.create(dataset=dataset, metric=metric, date=date(empty_year, 1, 1), value=None)
    if uncertain:
        set_data_point_distribution(point, DISTRIBUTION)
    materialize_dataset(dataset)
    port_id = uuid4()
    node = NodeConfig.objects.create(
        instance=ic,
        identifier=identifier,
        name=identifier,
        spec=NodeSpec(
            type_config=SimpleConfig(node_class='nodes.simple.AdditiveNode'),
            input_ports=[InputPortDef(id=port_id, unit=unit_registry.parse_units('t/a'), quantity='emissions')],
            output_ports=[OutputPortDef(id=uuid4(), unit=unit_registry.parse_units('t/a'), quantity='emissions', dimensions=[])],
        ),
    )
    NodeInputPortBinding.objects.create(instance=ic, node=node, port_id=port_id, dataset=dataset, metric=metric)
    return point.pk if uncertain else None


def _value_2020(df: pl.DataFrame) -> list[float]:
    return df.filter(pl.col(YEAR_COLUMN) == 2020).sort(SAMPLE_COLUMN)[VALUE_COLUMN].to_list()


def test_a_sample_run_reads_each_samples_value_and_recomputes_only_uncertain_nodes() -> None:
    ic = _instance()
    point_pk = _node_reading(ic, 'uncertain', uncertain=True)
    _node_reading(ic, 'certain', uncertain=False)
    instance = ic._create_from_config(source=PreferredInstanceSource.DRAFT)
    context = instance.context
    uncertain, certain = context.nodes['uncertain'], context.nodes['certain']
    assert isinstance(uncertain.input_dataset_instances[0], SerializedDBDataset)

    # The deterministic value is the distribution's expectation.
    with context.run():
        assert uncertain.get_output_pl()[VALUE_COLUMN][0] == pytest.approx(10.0)
        assert certain.get_output_pl()[VALUE_COLUMN][0] == pytest.approx(4.0)
    certain_hash = certain.hasher.calculate_hash(HashingState())
    uncertain_hash = uncertain.hasher.calculate_hash(HashingState())

    assert point_pk is not None
    point = DataPoint.objects.get(pk=point_pk)
    expected = sample(UncertainVariable(id=data_point_variable_id(point.uuid), distribution=DISTRIBUTION), DESIGN)
    out = run_samples(context, uncertain, DESIGN)
    assert np.allclose(_value_2020(out), expected)
    assert _value_2020(run_samples(context, certain, DESIGN)) == [4.0] * DESIGN.size

    # Switching samples changes the hash of a node that reads an uncertain metric and nothing else's.
    context.set_active_sample(ActiveSample(design=DESIGN, index=3))
    assert certain.hasher.calculate_hash(HashingState()) == certain_hash
    assert uncertain.hasher.calculate_hash(HashingState()) != uncertain_hash
    context.set_active_sample(None)

    # After the loop the model is deterministic again.
    assert context.active_sample is None
    assert uncertain.hasher.calculate_hash(HashingState()) == uncertain_hash
    with context.run():
        assert uncertain.get_output_pl()[VALUE_COLUMN][0] == pytest.approx(10.0)


def test_the_same_samples_in_every_run_and_scenario_instance() -> None:
    ic = _instance()
    _node_reading(ic, 'uncertain', uncertain=True)
    first = ic._create_from_config(source=PreferredInstanceSource.DRAFT).context
    second = ic._create_from_config(source=PreferredInstanceSource.DRAFT).context
    a = run_samples(first, first.nodes['uncertain'], DESIGN)
    b = run_samples(second, second.nodes['uncertain'], DESIGN)
    assert _value_2020(a) == _value_2020(b)


def test_a_run_without_a_design_is_refused() -> None:
    ic = _instance()
    _node_reading(ic, 'uncertain', uncertain=True)
    context = ic._create_from_config(source=PreferredInstanceSource.DRAFT).context
    assert context.sample_design is None
    with pytest.raises(ValueError, match='no sample design'):
        run_samples(context, context.nodes['uncertain'])


def test_a_dataset_read_from_its_rows_refuses_to_be_sampled() -> None:
    """The row-backed fallback reads only the expectation, so in a sample run it refuses rather than pass it off as a sample."""
    ic = _instance()
    _node_reading(ic, 'uncertain', uncertain=True)
    context = ic._create_from_config(source=PreferredInstanceSource.DRAFT).context
    dataset = DBDataset(id='test/uncertain', context=context, db_dataset_obj=Dataset.objects.get(identifier='test/uncertain'))
    assert dataset.uncertain_columns() == {'value'}
    assert dataset.get_copy()['value'][0] == pytest.approx(10.0)
    dataset.forget_sample()
    context.set_active_sample(ActiveSample(design=DESIGN, index=0))
    with pytest.raises(Exception, match='cannot be sampled'):
        dataset.get_copy()


def _sum_node(ic: InstanceConfig, identifier: str, sources: list[str]) -> None:
    """Add a node summing the nodes ``sources``, connected by edges."""
    ports = [InputPortDef(id=uuid4(), unit=unit_registry.parse_units('t/a'), quantity='emissions') for _ in sources]
    node = NodeConfig.objects.create(
        instance=ic,
        identifier=identifier,
        name=identifier,
        spec=NodeSpec(
            type_config=SimpleConfig(node_class='nodes.simple.AdditiveNode'),
            input_ports=ports,
            output_ports=[OutputPortDef(id=uuid4(), unit=unit_registry.parse_units('t/a'), quantity='emissions', dimensions=[])],
        ),
    )
    for position, (source_id, port) in enumerate(zip(sources, ports, strict=True)):
        source = NodeConfig.objects.with_spec().get(instance=ic, identifier=source_id)
        assert source.spec is not None
        NodeInputPortBinding.objects.create(
            instance=ic,
            source_node=source,
            node=node,
            source_port_id=source.spec.output_ports[0].id,
            port_id=port.id,
            position=position,
        )


def test_all_samples_at_once_equals_the_reference_loop() -> None:
    ic = _instance()
    _node_reading(ic, 'uncertain', uncertain=True)
    _node_reading(ic, 'certain', uncertain=False)
    _sum_node(ic, 'total', ['uncertain', 'certain'])
    context = ic._create_from_config(source=PreferredInstanceSource.DRAFT).context
    total = context.nodes['total']

    reference = run_samples(context, total, DESIGN)
    vectors = run_all_samples(context, total, DESIGN)

    assert vectors.schema[VALUE_COLUMN] == pl.Array(pl.Float64, DESIGN.size)
    long = unstack_samples(vectors, SAMPLE_COLUMN)
    keys = [YEAR_COLUMN, SAMPLE_COLUMN]
    assert long.select([*keys, VALUE_COLUMN]).sort(keys).equals(reference.select([*keys, VALUE_COLUMN]).sort(keys))
    # A node with only certain inputs keeps plain values, and the model is deterministic again afterwards.
    assert context.active_sample is None
    with context.run():
        assert total.get_output_pl()[VALUE_COLUMN][0] == pytest.approx(14.0)


def test_an_empty_cell_of_an_uncertain_metric_is_empty_in_every_sample() -> None:
    """
    The sample frame makes an empty cell a null vector that still holds values underneath.

    Polars' ``arr.get`` reads those, so a sample's read must check for the null itself.
    """
    ic = _instance()
    _node_reading(ic, 'uncertain', uncertain=True, empty_year=2019)
    context = ic._create_from_config(source=PreferredInstanceSource.DRAFT).context
    dataset = context.nodes['uncertain'].input_dataset_instances[0]
    assert isinstance(dataset, SerializedDBDataset)

    def value_2019() -> list[object]:
        with context.run():
            return dataset.get_copy().filter(pl.col(YEAR_COLUMN) == 2019)['value'].to_list()

    assert value_2019() == [None]
    for index in (0, 5):
        context.set_active_sample(ActiveSample(design=DESIGN, index=index))
        assert value_2019() == [None]
    context.set_active_sample(AllSamples(design=DESIGN))
    assert value_2019() == [None]
    context.set_active_sample(None)


def _node_of_class(ic: InstanceConfig, identifier: str, node_class: str, unit: str, quantity: str, role: str | None) -> None:
    """Add a node of ``node_class`` reading an uncertain 2020 value and a certain 2023 value, with no years between."""
    dataset = DatasetFactory.create(identifier=f'test/{identifier}', scope=ic)
    metric = DatasetMetricFactory.create(
        schema=dataset.schema, name='value', label='Value', unit=unit, spec={UNCERTAIN_SPEC_KEY: True}
    )
    point = DataPointFactory.create(dataset=dataset, metric=metric, date=date(2020, 1, 1), value=Decimal(4))
    DataPointFactory.create(dataset=dataset, metric=metric, date=date(2023, 1, 1), value=Decimal(8))
    set_data_point_distribution(point, DISTRIBUTION)
    materialize_dataset(dataset)
    port_id = uuid4()
    node = NodeConfig.objects.create(
        instance=ic,
        identifier=identifier,
        name=identifier,
        spec=NodeSpec(
            type_config=SimpleConfig(node_class=node_class),
            input_ports=[InputPortDef(id=port_id, unit=unit_registry.parse_units(unit), quantity=quantity, role=role)],
            output_ports=[OutputPortDef(id=uuid4(), unit=unit_registry.parse_units(unit), quantity=quantity, dimensions=[])],
        ),
    )
    NodeInputPortBinding.objects.create(instance=ic, node=node, port_id=port_id, dataset=dataset, metric=metric)


@pytest.mark.parametrize(
    ('node_class', 'unit', 'quantity', 'role'),
    [('nodes.generic.GenericNode', 't/a', 'emissions', None), ('nodes.simple.MixNode', '%', 'mix', 'activity')],
)
def test_a_vectorised_node_class_equals_the_reference_loop(node_class: str, unit: str, quantity: str, role: str | None) -> None:
    """The class takes the vectors, and the years it fills between the dataset's values are filled in each sample."""
    ic = _instance()
    _node_of_class(ic, 'node', node_class, unit, quantity, role)
    context = ic._create_from_config(source=PreferredInstanceSource.DRAFT).context
    node = context.nodes['node']
    assert node.takes_sample_vectors()

    reference = run_samples(context, node, DESIGN)
    vectors = run_all_samples(context, node, DESIGN)

    assert vectors.schema[VALUE_COLUMN] == pl.Array(pl.Float64, DESIGN.size)
    long = unstack_samples(vectors, SAMPLE_COLUMN)
    keys = [YEAR_COLUMN, SAMPLE_COLUMN]
    a = long.select([*keys, VALUE_COLUMN]).sort(keys)
    b = reference.select([*keys, VALUE_COLUMN]).sort(keys)
    assert a[keys].equals(b[keys])
    assert np.allclose(a[VALUE_COLUMN].to_numpy(), b[VALUE_COLUMN].to_numpy())
    if node_class.endswith('GenericNode'):
        # GenericNode fills the years between a dataset's values; a mix leaves them out.
        assert set(a[YEAR_COLUMN]) >= {2021, 2022}


def test_a_step_without_vector_support_runs_once_per_sample() -> None:
    ic = _instance()
    _node_reading(ic, 'uncertain', uncertain=True)
    context = ic._create_from_config(source=PreferredInstanceSource.DRAFT).context
    node = context.nodes['uncertain']
    vectors = run_all_samples(context, node, DESIGN)

    def square_root(df: PathsDataFrame | None) -> PathsDataFrame | None:
        # Polars has no square root of an array column, so this works only on one sample at a time.
        assert df is not None
        return df.with_columns(pl.col(VALUE_COLUMN).sqrt())

    context.set_active_sample(AllSamples(design=DESIGN))
    try:
        result = node.per_sample(square_root, vectors)
    finally:
        context.set_active_sample(None)
    assert result is not None
    expected = np.sqrt(np.array(vectors.filter(pl.col(YEAR_COLUMN) == 2020)[VALUE_COLUMN].to_list()[0]))
    assert np.allclose(result.filter(pl.col(YEAR_COLUMN) == 2020)[VALUE_COLUMN].to_list()[0], expected)
