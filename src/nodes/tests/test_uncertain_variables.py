"""
Shared uncertain variables (`nodes.uncertainty.variables`): one quantity, the same draws wherever it is used.

What is checked: cells referring to one variable move together, so their sum keeps the
variable's relative spread where independent cells cancel; a factor keeps each value as its
expectation; the YAML declares variables and refuses a reference to an undeclared one; a
module's variables merge into the city's; a parameter referring to a variable gives the same
samples in the reference loop and in a run of every sample at once, in every scenario, and
leaves the deterministic model as it was; a database instance samples a data point that refers
to a variable of its spec; and the summary cache key changes with a variable's distribution.
"""

from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np
import polars as pl
import pytest
from ruamel.yaml.comments import CommentedMap

from kausal_common.datasets.tests.factories import DataPointFactory, DatasetFactory, DatasetMetricFactory
from kausal_common.i18n.pydantic import TranslatedString

from common.polars import DataFrameMeta, PathsDataFrame, to_ppdf
from datasets.defs import UNCERTAIN_SPEC_KEY
from datasets.distributions import set_data_point_distribution
from datasets.materialization import materialize_dataset
from datasets.snapshot import DataPointSnapshot, DatasetSnapshot
from nodes.constants import FORECAST_COLUMN, SAMPLE_COLUMN, VALUE_COLUMN, YEAR_COLUMN
from nodes.defs.graph import DatasetMeta, DatasetMetricMeta, DimensionCategoryMeta, DimensionMeta
from nodes.defs.instance_defs import InstanceModelSpec, YearsSpec
from nodes.defs.node_defs import NodeSpec, SimpleConfig
from nodes.defs.port_def import InputPortDef, OutputPortDef
from nodes.instance_loader import InstanceYAMLConfig
from nodes.instance_parser import InstanceParseError, parse_instance_snapshot
from nodes.models import InstanceConfig, NodeConfig, NodeInputPortBinding, PreferredInstanceSource
from nodes.node import Node
from nodes.node_cache import HashingState
from nodes.tests.factories import InstanceConfigFactory, InstanceFactory
from nodes.uncertainty.distributions import Discrete, LogNormal, LogNormalRange, Normal, Poisson
from nodes.uncertainty.reference import run_samples
from nodes.uncertainty.sample_frames import unstack_samples
from nodes.uncertainty.sampling import SampleDesign
from nodes.uncertainty.variables import UncertainVariableSpec, UnknownVariableError, VariableReference, factor_samples
from nodes.uncertainty.vectorised import run_all_samples
from nodes.units import unit_registry
from params.param import NumberParameter

if TYPE_CHECKING:
    from nodes.context import Context

pytestmark = pytest.mark.django_db

DESIGN = SampleDesign(size=400, seed=7)
FUEL = UncertainVariableSpec(id='fuel_factor', distribution=LogNormalRange(low=0.85, high=1.15))
REFERENCE = VariableReference(variable='fuel_factor')

SECTOR = DimensionMeta(
    id=uuid4(),
    identifier='sector',
    categories=tuple(DimensionCategoryMeta(id=uuid4(), identifier=f's{i}') for i in range(10)),
)
FACTOR = DatasetMetricMeta(id=uuid4(), identifier='factor', unit='t/MWh', uncertain=True)


def _snapshot(*points: DataPointSnapshot) -> DatasetSnapshot:
    meta = DatasetMeta(
        id=uuid4(), identifier='test/factors', schema_id=uuid4(), metrics=(FACTOR,), declared_dimension_ids=(SECTOR.id,)
    )
    return DatasetSnapshot(meta=meta, dimension_columns={}, points=list(points))


def _point(category: DimensionCategoryMeta, value: float, distribution: object) -> DataPointSnapshot:
    return DataPointSnapshot.model_validate({
        'id': uuid4(),
        'date': date(2020, 1, 1),
        'metric': FACTOR.id,
        'categories': {SECTOR.id: category.id},
        'value': value,
        'distribution': distribution,
    })


def _total_samples(snapshot: DatasetSnapshot) -> np.ndarray:
    df = snapshot.to_sample_frame({SECTOR.id: SECTOR}, DESIGN, {FUEL.id: FUEL})
    return np.array(df['factor'].to_list()).sum(axis=0)


def test_cells_sharing_a_variable_keep_its_spread_in_their_sum() -> None:
    """Ten cells with a shared 9 % error have 9 % on their total; ten independent ones about 3 %."""
    shared = _snapshot(*(_point(category, 1.0, REFERENCE) for category in SECTOR.categories))
    own = LogNormalRange(low=0.85, high=1.15)
    independent = _snapshot(*(_point(category, own.expectation, own) for category in SECTOR.categories))

    shared_total = _total_samples(shared)
    independent_total = _total_samples(independent)

    cell_spread = np.std(factor_samples(FUEL, DESIGN))
    # Relative to the total's expectation, 10.
    assert np.std(shared_total) / 10 == pytest.approx(cell_spread, rel=1e-9)
    assert np.std(independent_total) / 10 == pytest.approx(cell_spread / np.sqrt(10), rel=0.15)


def test_a_factor_keeps_each_value_as_its_expectation_and_moves_all_cells_together() -> None:
    snapshot = _snapshot(_point(SECTOR.categories[0], 2.0, REFERENCE), _point(SECTOR.categories[1], 5.0, REFERENCE))
    df = snapshot.to_sample_frame({SECTOR.id: SECTOR}, DESIGN, {FUEL.id: FUEL}).sort('sector')
    first, second = (np.array(row) for row in df['factor'].to_list())
    assert first.mean() == pytest.approx(2.0, rel=1e-3)
    assert second.mean() == pytest.approx(5.0, rel=1e-3)
    assert np.allclose(second / first, 2.5)


def test_an_exponent_widens_one_draw_on_the_log_scale_and_keeps_the_mean() -> None:
    """X**k / E[X**k] of a lognormal X has mean 1 and log-scale sd k sigma, and is a monotone function of X."""
    distribution = LogNormal(mean=1.0, sd=0.5)
    error = UncertainVariableSpec(id='projection_error', distribution=distribution)
    _, sigma = distribution.log_params()
    design = SampleDesign(size=20000, seed=3)
    base = factor_samples(error, design)
    for exponent in (0.5, 1.5, 2.0):
        factors = factor_samples(error, design, exponent)
        assert factors.mean() == pytest.approx(1.0, abs=0.02 * exponent)
        assert np.std(np.log(factors)) == pytest.approx(exponent * sigma, rel=0.01)
        # The same draw: the order of the samples is kept.
        assert (np.argsort(factors) == np.argsort(base)).all()
    assert np.array_equal(factor_samples(error, design, 0.0), np.ones(design.size))
    # An exponent of 1 is the plain factor, the draws divided by the expectation.
    assert np.allclose(factor_samples(error, design, 1.0), base)


def test_an_exponent_needs_a_lognormal() -> None:
    variable = UncertainVariableSpec(id='range', distribution=Normal(mean=1, sd=0.1))
    with pytest.raises(ValueError, match='lognormal'):
        factor_samples(variable, DESIGN, 2.0)


def test_cells_with_different_exponents_share_one_draw() -> None:
    """Two years of one series: the later, with a larger exponent, spreads more, and the two move together."""
    near = VariableReference(variable='fuel_factor', exponent=0.5)
    far = VariableReference(variable='fuel_factor', exponent=2.0)
    snapshot = _snapshot(_point(SECTOR.categories[0], 1.0, near), _point(SECTOR.categories[1], 1.0, far))
    df = snapshot.to_sample_frame({SECTOR.id: SECTOR}, DESIGN, {FUEL.id: FUEL}).sort('sector')
    first, second = (np.array(row) for row in df['factor'].to_list())
    assert np.std(np.log(second)) == pytest.approx(4 * np.std(np.log(first)), rel=1e-9)
    assert np.corrcoef(np.log(first), np.log(second))[0, 1] == pytest.approx(1.0)


def test_an_exponent_of_one_is_not_stored() -> None:
    plain = VariableReference(variable='fuel_factor').model_dump()
    assert plain == {'kind': 'variable', 'variable': 'fuel_factor', 'role': 'factor'}
    assert VariableReference(variable='fuel_factor', exponent=1.5).model_dump()['exponent'] == 1.5


def test_a_reference_to_an_undeclared_variable_is_refused() -> None:
    snapshot = _snapshot(_point(SECTOR.categories[0], 2.0, REFERENCE))
    with pytest.raises(UnknownVariableError, match='fuel_factor'):
        snapshot.to_sample_frame({SECTOR.id: SECTOR}, DESIGN, {})


def test_a_factor_needs_a_nonzero_expectation() -> None:
    variable = UncertainVariableSpec(id='centred', distribution=Normal(mean=0, sd=1))
    with pytest.raises(ValueError, match='nonzero expectation'):
        factor_samples(variable, DESIGN)


def test_a_count_is_a_factor_too() -> None:
    """A Poisson count of 2 as a factor turns a cell holding two plants' total into 0, 1, 2, ... plants' total."""
    plants = UncertainVariableSpec(id='plants', distribution=Poisson(lam=2))
    factors = factor_samples(plants, DESIGN)
    assert np.isfinite(factors).all()
    assert factors.mean() == pytest.approx(1.0, abs=0.01)
    counts = factors * 2
    assert np.allclose(counts, np.round(counts))
    assert {0.0, 1.0, 2.0, 3.0} <= set(counts.tolist())


def test_a_negative_expectation_is_normalised_like_any_other() -> None:
    losses = UncertainVariableSpec(id='losses', distribution=Discrete(values=(-3.0, -1.0)))
    factors = factor_samples(losses, DESIGN)
    assert set(factors.tolist()) == {1.5, 0.5}
    assert factors.mean() == pytest.approx(1.0)


def _yaml_config(**extra: object) -> dict[str, object]:
    return {
        'id': 'variables',
        'name': 'Variables',
        'owner': 'Owner',
        'default_language': 'en',
        'reference_year': 2020,
        'minimum_historical_year': 2020,
        'target_year': 2030,
        **extra,
    }


def test_yaml_declares_variables_and_parameters_refer_to_them() -> None:
    config = _yaml_config(
        uncertain_variables=[
            {
                'id': 'uptake',
                'name_en': 'Uptake of heat pumps',
                'distribution': {'kind': 'lognormal_range', 'low': 0.7, 'high': 1.3},
                'sources': ['Expert judgement, 2026'],
            }
        ],
        params=[{'id': 'heat_pump_share', 'type': 'number', 'value': 0.4, 'uncertainty': {'variable': 'uptake'}}],
    )
    instance_uuid = uuid4()
    spec = parse_instance_snapshot(config, instance_uuid=instance_uuid).spec
    (variable,) = spec.uncertain_variables
    assert variable.id == 'uptake'
    assert variable.distribution == LogNormalRange(low=0.7, high=1.3)
    assert variable.sources == ['Expert judgement, 2026']
    # The uuid is minted from the instance and the identifier, so the draws survive a reparse.
    assert parse_instance_snapshot(config, instance_uuid=instance_uuid).spec.uncertain_variables[0].uuid == variable.uuid
    (param,) = spec.params
    assert isinstance(param, NumberParameter)
    assert param.uncertainty == VariableReference(variable='uptake')
    # The spec survives a round trip through its stored form.
    stored = InstanceModelSpec.model_validate(spec.model_dump(mode='json'))
    assert stored.uncertain_variables[0].distribution == variable.distribution


def test_yaml_refuses_a_parameter_referring_to_an_undeclared_variable() -> None:
    config = _yaml_config(params=[{'id': 'share', 'type': 'number', 'value': 0.4, 'uncertainty': {'variable': 'missing'}}])
    with pytest.raises(InstanceParseError, match='missing'):
        parse_instance_snapshot(config, instance_uuid=uuid4())


def test_a_spec_without_variables_dumps_as_before() -> None:
    assert 'uncertain_variables' not in InstanceModelSpec().model_dump(mode='json')
    assert 'uncertainty' not in NumberParameter(local_id='x').model_dump(mode='json')


def test_a_city_overrides_the_distribution_of_a_module_variable() -> None:
    own = [CommentedMap({'id': 'fuel_factor', 'distribution': {'kind': 'normal', 'mean': 1, 'sd': 0.2}})]
    module = [
        CommentedMap({'id': 'fuel_factor', 'name': 'Fuel factor', 'distribution': {'kind': 'normal', 'mean': 1, 'sd': 0.1}}),
        CommentedMap({'id': 'grid_factor', 'distribution': {'kind': 'normal', 'mean': 1, 'sd': 0.1}}),
    ]
    sources: dict[str, Path] = {}
    InstanceYAMLConfig._merge_include_params(
        own, module, own_ids={'fuel_factor'}, sources=sources, config_path=Path('module.yaml'), entity='uncertain variable'
    )
    assert [v['id'] for v in own] == ['fuel_factor', 'grid_factor']
    assert own[0]['distribution']['sd'] == 0.2
    assert own[0]['name'] == 'Fuel factor'
    with pytest.raises(ValueError, match='Uncertain variable grid_factor is declared by two includes'):
        InstanceYAMLConfig._merge_include_params(
            own, module[1:], own_ids={'fuel_factor'}, sources=sources, config_path=Path('other.yaml'), entity='uncertain variable'
        )


class _Scaled(Node):
    """Output: a fixed series times the global parameter ``share``; not vectorised. Test-only."""

    global_parameters = ['share']
    allow_unknown_dimensions = True

    def compute(self) -> PathsDataFrame:
        share = self.get_global_parameter_value('share', required=True)
        assert isinstance(share, float)
        df = pl.DataFrame({YEAR_COLUMN: [2020, 2021], VALUE_COLUMN: [1.0 * share, 2.0 * share], FORECAST_COLUMN: [False, True]})
        meta = DataFrameMeta(units={VALUE_COLUMN: unit_registry.parse_units('kt/a')}, primary_keys=[YEAR_COLUMN])
        return to_ppdf(df, meta)


def _context_with_uncertain_parameter(identifier: str) -> tuple[Context, NumberParameter, Node]:
    instance = InstanceFactory.create(id=identifier, name=identifier)
    InstanceConfigFactory.create(identifier=instance.id, instance=instance, name=identifier)
    context = instance.context
    context.uncertain_variables = {FUEL.id: FUEL}
    param = NumberParameter(local_id='share', is_customizable=True, uncertainty=REFERENCE)
    param.set(2.0)
    context.add_global_parameter(param)
    node = _Scaled(
        id='scaled',
        context=context,
        name=TranslatedString('scaled', default_language='en'),
        unit=unit_registry.parse_units('kt/a'),
        quantity='emissions',
    )
    context.add_node(node)
    node.finalize_init()
    return context, param, node


def _by_sample(df: PathsDataFrame, year: int) -> np.ndarray:
    return df.filter(pl.col(YEAR_COLUMN) == year).sort(SAMPLE_COLUMN)[VALUE_COLUMN].to_numpy()


def test_a_parameter_referring_to_a_variable_is_multiplied_by_its_factor_in_both_routes() -> None:
    context, param, node = _context_with_uncertain_parameter('variables-parameter')
    with context.run():
        deterministic_hash = node.hasher.calculate_hash(HashingState())
        assert node.get_output_pl()[VALUE_COLUMN].to_list() == [2.0, 4.0]

    reference = run_samples(context, node, DESIGN)
    vectors = run_all_samples(context, node, DESIGN)

    factors = factor_samples(FUEL, DESIGN)
    assert np.allclose(_by_sample(reference, 2020), 2.0 * factors)
    assert vectors.schema[VALUE_COLUMN] == pl.Array(pl.Float64, DESIGN.size)
    assert np.allclose(_by_sample(unstack_samples(vectors, SAMPLE_COLUMN), 2020), _by_sample(reference, 2020))
    assert np.allclose(_by_sample(unstack_samples(vectors, SAMPLE_COLUMN), 2021), 4.0 * factors)

    # The model is deterministic again afterwards: the value, the hash and the output are as before.
    assert param.value == 2.0
    with context.run():
        assert node.hasher.calculate_hash(HashingState()) == deterministic_hash
        assert node.get_output_pl()[VALUE_COLUMN].to_list() == [2.0, 4.0]


def test_a_parameter_set_by_a_scenario_keeps_the_same_draws() -> None:
    """Every scenario sees the same samples, so the factor multiplies whatever value it sets."""
    context, param, node = _context_with_uncertain_parameter('variables-scenario')
    first = _by_sample(unstack_samples(run_all_samples(context, node, DESIGN), SAMPLE_COLUMN), 2020)
    param.set(3.0)
    second = _by_sample(unstack_samples(run_all_samples(context, node, DESIGN), SAMPLE_COLUMN), 2020)
    assert np.allclose(second / first, 1.5)


def _instance_with_variable() -> InstanceConfig:
    instance = InstanceFactory.create()
    spec = InstanceModelSpec(
        years=YearsSpec(reference=2020, min_historical=2020, max_historical=2020, target=2030),
        uncertain_variables=[FUEL],
    )
    spec.features.use_datasets_from_db = True
    return InstanceConfigFactory.create(
        identifier=instance.id, instance=instance, config_source='database', owner='Test Owner', spec=spec
    )


def _node_referring_to_variable(ic: InstanceConfig, identifier: str, value: int) -> None:
    dataset = DatasetFactory.create(identifier=f'test/{identifier}', scope=ic)
    metric = DatasetMetricFactory.create(
        schema=dataset.schema, name='value', label='Value', unit='t/a', spec={UNCERTAIN_SPEC_KEY: True}
    )
    point = DataPointFactory.create(dataset=dataset, metric=metric, date=date(2020, 1, 1), value=Decimal(value))
    set_data_point_distribution(point, REFERENCE)
    point.refresh_from_db()
    assert point.value == Decimal(value)  # a factor leaves the value as entered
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


def test_a_database_instance_samples_data_points_referring_to_its_variable() -> None:
    ic = _instance_with_variable()
    _node_referring_to_variable(ic, 'homes', 4)
    _node_referring_to_variable(ic, 'shops', 6)
    context = ic._create_from_config(source=PreferredInstanceSource.DRAFT).context
    assert set(context.uncertain_variables) == {'fuel_factor'}

    with context.run():
        assert context.nodes['homes'].get_output_pl()[VALUE_COLUMN][0] == pytest.approx(4.0)
    homes = run_samples(context, context.nodes['homes'], DESIGN)
    shops = unstack_samples(run_all_samples(context, context.nodes['shops'], DESIGN), SAMPLE_COLUMN)

    factors = factor_samples(FUEL, DESIGN)
    assert np.allclose(_by_sample(homes, 2020), 4.0 * factors)
    # Two datasets, one variable: the same draw in each sample.
    assert np.allclose(_by_sample(shops, 2020), 6.0 * factors)


def test_the_summary_key_changes_with_a_variable() -> None:
    context = _context_with_uncertain_parameter('variables-key')[0]
    before = context.uncertain_variables_hash
    context.uncertain_variables = {FUEL.id: FUEL.model_copy(update={'distribution': LogNormalRange(low=0.5, high=1.5)})}
    assert context.uncertain_variables_hash != before
