"""A sample run: datasets with uncertain metrics give each sample's values, and only their readers are recomputed."""

from datetime import date
from decimal import Decimal
from io import StringIO
from typing import TYPE_CHECKING
from uuid import uuid4

from django.core.management import call_command

import numpy as np
import polars as pl
import pytest

from kausal_common.datasets.models import DataPoint, Dataset
from kausal_common.datasets.tests.factories import DataPointFactory, DatasetFactory, DatasetMetricFactory

from datasets.catalogue import FORECAST_FROM_SPEC_KEY
from datasets.defs import UNCERTAIN_SPEC_KEY
from datasets.distributions import set_data_point_distribution
from datasets.materialization import materialize_dataset
from datasets.runtime import DBDataset, SerializedDBDataset
from datasets.snapshot import data_point_variable_id
from nodes.constants import IMPACT_COLUMN, IMPACT_GROUP, SAMPLE_COLUMN, VALUE_COLUMN, YEAR_COLUMN
from nodes.defs.instance_defs import InstanceModelSpec, YearsSpec
from nodes.defs.node_defs import ActionConfig, NodeSpec, SimpleConfig
from nodes.defs.port_def import InputPortDef, OutputPortDef
from nodes.goals import NodeGoals
from nodes.models import InstanceConfig, NodeConfig, NodeInputPortBinding, PreferredInstanceSource, test_instance_registry
from nodes.node_cache import HashingState
from nodes.scenario import ScenarioKind
from nodes.tests.factories import InstanceConfigFactory, InstanceFactory
from nodes.uncertainty import summaries
from nodes.uncertainty.distributions import Normal
from nodes.uncertainty.reference import run_action_impact_samples, run_samples
from nodes.uncertainty.sample_frames import summarise, unstack_samples
from nodes.uncertainty.sampling import ActiveSample, AllSamples, SampleDesign, UncertainVariable, sample
from nodes.uncertainty.vectorised import run_all_action_impact, run_all_samples
from nodes.units import unit_registry

if TYPE_CHECKING:
    from django.test import Client

    from common.polars import PathsDataFrame
from paths.tests.graphql import PathsTestClient

pytestmark = pytest.mark.django_db

DESIGN = SampleDesign(size=8, seed=5)
DISTRIBUTION = Normal(mean=10, sd=2)


def _instance(sample_size: int = 0) -> InstanceConfig:
    instance = InstanceFactory.create()
    spec = InstanceModelSpec(
        years=YearsSpec(reference=2020, min_historical=2020, max_historical=2020, target=2030), sample_size=sample_size
    )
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


def _sum_node(ic: InstanceConfig, identifier: str, sources: list[str], *, is_outcome: bool = False) -> None:
    """Add a node summing the nodes ``sources``, connected by edges."""
    ports = [InputPortDef(id=uuid4(), unit=unit_registry.parse_units('t/a'), quantity='emissions') for _ in sources]
    node = NodeConfig.objects.create(
        instance=ic,
        identifier=identifier,
        name=identifier,
        spec=NodeSpec(
            type_config=SimpleConfig(node_class='nodes.simple.AdditiveNode'),
            is_outcome=is_outcome,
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
    is_action = '.actions.' in node_class
    # An action's values are its effect, which begins with the forecast.
    dataset = DatasetFactory.create(
        identifier=f'test/{identifier}', scope=ic, spec={FORECAST_FROM_SPEC_KEY: 2021} if is_action else {}
    )
    metric = DatasetMetricFactory.create(
        schema=dataset.schema, name='value', label='Value', unit=unit, spec={UNCERTAIN_SPEC_KEY: True}
    )
    point = DataPointFactory.create(dataset=dataset, metric=metric, date=date(2020, 1, 1), value=Decimal(4))
    DataPointFactory.create(dataset=dataset, metric=metric, date=date(2023, 1, 1), value=Decimal(8))
    set_data_point_distribution(point, DISTRIBUTION)
    materialize_dataset(dataset)
    port_id, output_id = uuid4(), uuid4()
    # An additive action passes each input port through to the output port it is paired with.
    node = NodeConfig.objects.create(
        instance=ic,
        identifier=identifier,
        name=identifier,
        spec=NodeSpec(
            type_config=ActionConfig(node_class=node_class) if is_action else SimpleConfig(node_class=node_class),
            input_ports=[
                InputPortDef(
                    id=port_id,
                    unit=unit_registry.parse_units(unit),
                    quantity=quantity,
                    role=role,
                    paired_output_port_id=output_id if is_action else None,
                )
            ],
            output_ports=[
                OutputPortDef(
                    id=output_id,
                    unit=unit_registry.parse_units(unit),
                    quantity=quantity,
                    dimensions=[],
                    column_id=VALUE_COLUMN if is_action else None,
                )
            ],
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


def test_an_action_impact_for_all_samples_at_once_equals_the_reference_loop() -> None:
    """Both sides of the impact use the same samples, so it varies only with the action's own uncertainty."""
    ic = _instance()
    _node_of_class(ic, 'action', 'nodes.actions.simple.AdditiveAction', 't/a', 'emissions', 'input')
    _node_reading(ic, 'certain', uncertain=False)
    _sum_node(ic, 'total', ['action', 'certain'])
    context = ic._create_from_config(source=PreferredInstanceSource.DRAFT).context
    action = context.get_action('action')
    total = context.nodes['total']

    reference = run_action_impact_samples(context, action, total, DESIGN)
    vectors = run_all_action_impact(context, action, total, DESIGN)

    long = unstack_samples(vectors, SAMPLE_COLUMN)
    keys = [YEAR_COLUMN, IMPACT_COLUMN, SAMPLE_COLUMN]
    a = long.select([*keys, VALUE_COLUMN]).sort(keys)
    b = reference.select([*keys, VALUE_COLUMN]).sort(keys)
    assert a[keys].equals(b[keys])
    assert np.allclose(a[VALUE_COLUMN].to_numpy(), b[VALUE_COLUMN].to_numpy())
    impact_2020 = a.filter((pl.col(IMPACT_COLUMN) == IMPACT_GROUP) & (pl.col(YEAR_COLUMN) == 2020))[VALUE_COLUMN]
    # The impact is the action's own value, so it varies with its samples.
    assert impact_2020.n_unique() == DESIGN.size


def _model_with_outcome(sample_size: int) -> InstanceConfig:
    """Return an instance with an uncertain action and a certain node, summed by an outcome node."""
    ic = _instance(sample_size=sample_size)
    _node_of_class(ic, 'action', 'nodes.actions.simple.AdditiveAction', 't/a', 'emissions', 'input')
    _node_reading(ic, 'certain', uncertain=False)
    _sum_node(ic, 'total', ['action', 'certain'], is_outcome=True)
    # The factory registers a runtime of its own, which the command and the API would otherwise get.
    test_instance_registry.pop(ic.identifier, None)
    return ic


def test_a_node_distribution_summarises_every_sample_and_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    ic = _model_with_outcome(sample_size=DESIGN.size)
    context = ic._create_from_config(source=PreferredInstanceSource.DRAFT).context
    total = context.nodes['total']
    design = context.sample_design
    assert design is not None

    distribution = summaries.node_distribution(total)

    assert distribution is not None
    assert distribution.sample_size == DESIGN.size
    assert distribution.unit == str(unit_registry.parse_units('t/a'))
    expected = summarise(run_all_samples(context, total, design), VALUE_COLUMN).sort(YEAR_COLUMN)
    by_year = {entry.year: entry for entry in distribution.values}
    for row in expected.iter_rows(named=True):
        entry = by_year[row[YEAR_COLUMN]]
        assert entry.mean == pytest.approx(row[f'{VALUE_COLUMN}_mean'])
        assert entry.sd == pytest.approx(row[f'{VALUE_COLUMN}_sd'])
        assert entry.quantiles == pytest.approx((
            row[f'{VALUE_COLUMN}_q05'],
            row[f'{VALUE_COLUMN}_q50'],
            row[f'{VALUE_COLUMN}_q95'],
        ))
    spread_2020 = by_year[2020].sd
    assert spread_2020 is not None
    assert spread_2020 > 0

    # A second request is served from the cache, without sampling.
    def no_sampling(*_args: object, **_kwargs: object) -> None:
        raise AssertionError('the summary should come from the cache')

    monkeypatch.setattr(summaries, 'computing_all_samples', no_sampling)
    assert summaries.node_distribution(total) == distribution
    # A refresh samples again, for a change the cache key does not see.
    with pytest.raises(AssertionError, match='from the cache'):
        summaries.node_distribution(total, refresh=True)


def test_an_impact_distribution_summarises_the_impact_in_every_sample() -> None:
    ic = _model_with_outcome(sample_size=DESIGN.size)
    context = ic._create_from_config(source=PreferredInstanceSource.DRAFT).context
    action, total = context.get_action('action'), context.nodes['total']
    design = context.sample_design
    assert design is not None

    distribution = summaries.impact_distribution(action, total)

    assert distribution is not None
    impact = run_all_action_impact(context, action, total, design).filter(pl.col(IMPACT_COLUMN) == IMPACT_GROUP)
    expected = summarise(impact.drop(IMPACT_COLUMN), VALUE_COLUMN)
    means = dict(zip(expected[YEAR_COLUMN].to_list(), expected[f'{VALUE_COLUMN}_mean'].to_list(), strict=True))
    for entry in distribution.values:
        assert entry.mean == pytest.approx(means[entry.year])


def test_no_distributions_without_monte_carlo_or_in_a_custom_scenario(monkeypatch: pytest.MonkeyPatch) -> None:
    off = _model_with_outcome(sample_size=0)
    context = off._create_from_config(source=PreferredInstanceSource.DRAFT).context
    with pytest.raises(summaries.DistributionUnavailable, match='not enabled'):
        summaries.node_distribution(context.nodes['total'])

    on = _model_with_outcome(sample_size=DESIGN.size)
    context = on._create_from_config(source=PreferredInstanceSource.DRAFT).context
    assert summaries.has_distributions(context)
    monkeypatch.setattr(context, 'active_scenario', context.custom_scenario)
    assert not summaries.has_distributions(context)
    with pytest.raises(summaries.DistributionUnavailable, match='saved scenarios'):
        summaries.node_distribution(context.nodes['total'])


def test_the_command_computes_the_outcome_and_impact_distributions_of_each_saved_scenario() -> None:
    ic = _model_with_outcome(sample_size=DESIGN.size)
    out = StringIO()
    call_command('compute_distributions', ic.identifier, stdout=out)
    scenarios = ic._create_from_config(source=PreferredInstanceSource.DRAFT).context.scenarios.values()
    saved = sum(1 for scenario in scenarios if scenario.kind != ScenarioKind.CUSTOM)
    # The outcome node and the action's impact on it, in each saved scenario.
    assert f'{ic.identifier}: {2 * saved} distributions' in out.getvalue()


def test_the_api_serves_distributions(client: Client) -> None:
    ic = _model_with_outcome(sample_size=DESIGN.size)
    gql = PathsTestClient(client)
    gql.set_instance(ic)
    query = """
        query {
          instance { monteCarlo { sampleSize } }
          node(id: "total") {
            metricDistribution(quantiles: [0.1, 0.9]) {
              sampleSize
              unit { short }
              values { year forecast mean sd probabilityAtOrBelowGoal quantiles { probability value } }
            }
          }
          action(id: "action") { impactDistribution(targetNodeId: "total") { values { year mean } } }
        }
    """
    data = gql.query_data(query)
    assert data['instance']['monteCarlo'] == {'sampleSize': DESIGN.size}
    distribution = data['node']['metricDistribution']
    assert distribution['sampleSize'] == DESIGN.size
    first = distribution['values'][0]
    assert [q['probability'] for q in first['quantiles']] == [0.1, 0.9]
    assert first['quantiles'][0]['value'] <= first['mean'] <= first['quantiles'][1]['value']
    assert first['probabilityAtOrBelowGoal'] is None  # the node has no goal
    assert data['action']['impactDistribution']['values']


def test_the_api_refuses_distributions_without_monte_carlo(client: Client) -> None:
    ic = _model_with_outcome(sample_size=0)
    gql = PathsTestClient(client)
    gql.set_instance(ic)
    data = gql.query_data('query { instance { monteCarlo { sampleSize } } }')
    assert data['instance']['monteCarlo'] is None
    gql.query_errors('query { node(id: "total") { metricDistribution { sampleSize } } }', assert_error_message='not enabled')


def test_the_api_reads_the_sample_size_of_a_yaml_sourced_instance(client: Client, settings, tmp_path) -> None:
    """A yaml-sourced instance stores the minimal spec derived from its YAML, which must carry the sample size."""
    configs = tmp_path / 'configs'
    configs.mkdir()
    settings.BASE_DIR = tmp_path
    (configs / 'yaml-monte-carlo.yaml').write_text(
        'id: yaml-monte-carlo\n'
        'default_language: en\n'
        'name: YAML Monte Carlo\n'
        'owner: Kausal\n'
        'reference_year: 2020\n'
        'minimum_historical_year: 2020\n'
        'maximum_historical_year: 2020\n'
        'target_year: 2030\n'
        'model_end_year: 2030\n'
        'sample_size: 50\n',
        encoding='utf8',
    )
    ic = InstanceConfigFactory.create(identifier='yaml-monte-carlo', name='YAML Monte Carlo', config_source='yaml', spec=None)
    gql = PathsTestClient(client)
    gql.set_instance(ic)

    data = gql.query_data('query { instance { monteCarlo { sampleSize } } }')

    assert data['instance']['monteCarlo'] == {'sampleSize': 50}


def test_the_share_at_or_below_a_goal_counts_the_samples_that_have_a_value() -> None:
    vectors = pl.DataFrame(
        {YEAR_COLUMN: [2030, 2040, 2050], VALUE_COLUMN: [[1.0, 2.0, 3.0, None], [5.0, 5.0, 6.0, 7.0], None]},
        schema={YEAR_COLUMN: pl.Int64, VALUE_COLUMN: pl.Array(pl.Float64, 4)},
    )
    # 2030: two of the three samples with a value; 2040: the goal itself counts; 2050: no value; 2060: no row.
    shares = summaries.goal_shares(vectors, VALUE_COLUMN, {2030: 2.0, 2040: 5.0, 2050: 1.0, 2060: 1.0})
    assert shares == {2030: pytest.approx(2 / 3), 2040: 0.5, 2050: None}

    plain = pl.DataFrame({YEAR_COLUMN: [2030, 2040], VALUE_COLUMN: [1.0, 3.0]})
    assert summaries.goal_shares(plain, VALUE_COLUMN, {2030: 2.0, 2040: 2.0}) == {2030: 1.0, 2040: 0.0}


def test_a_node_distribution_gives_the_probability_of_staying_at_or_below_its_goal() -> None:
    ic = _model_with_outcome(sample_size=DESIGN.size)
    context = ic._create_from_config(source=PreferredInstanceSource.DRAFT).context
    total = context.nodes['total']
    design = context.sample_design
    assert design is not None
    samples = run_all_samples(context, total, design).filter(pl.col(YEAR_COLUMN) == 2020)[VALUE_COLUMN].to_list()[0]
    median = float(np.median(samples))

    def with_goal(value: float) -> None:
        goals = NodeGoals.model_validate([{'values': [{'year': 2020, 'value': value}]}])
        goals.set_node(total)
        total.goals = goals

    without_goal = summaries.node_distribution(total)
    assert without_goal is not None
    assert all(entry.probability_at_or_below_goal is None for entry in without_goal.values)

    with_goal(median)
    distribution = summaries.node_distribution(total)
    assert distribution is not None
    by_year = {entry.year: entry for entry in distribution.values}
    expected = sum(1 for sample in samples if sample <= median) / len(samples)
    assert by_year[2020].probability_at_or_below_goal == pytest.approx(expected)
    assert all(entry.probability_at_or_below_goal is None for year, entry in by_year.items() if year != 2020)

    # A changed goal value is a new summary, not the cached one.
    with_goal(max(samples))
    changed = summaries.node_distribution(total)
    assert changed is not None
    assert {entry.year: entry for entry in changed.values}[2020].probability_at_or_below_goal == 1.0
