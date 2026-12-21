"""
The draft uncertainty pieces in ``nodes.uncertainty``; see ``docs/plans/monte-carlo-uncertainty.md``.

What is checked: every distribution kind round-trips through JSON, offers its fields in the
JSON schema, refuses invalid parameters, and has the expectation and median its samples show;
the old text grammar imports into the right object; a variable's samples depend on its id and
the seed only; a Latin hypercube puts one sample in each stratum; sums over sample vectors
equal sums done sample by sample; and the outer loop gives one output per sample, with the
same samples in every scenario.
"""

from typing import TYPE_CHECKING

from pydantic import ValidationError

import numpy as np
import polars as pl
import pytest

from kausal_common.i18n.pydantic import TranslatedString

from common.polars import DataFrameMeta, PathsDataFrame, to_ppdf
from nodes.constants import FORECAST_COLUMN, SAMPLE_COLUMN, VALUE_COLUMN, YEAR_COLUMN
from nodes.node import Node
from nodes.tests.factories import InstanceConfigFactory, InstanceFactory
from nodes.uncertainty.distributions import (
    Beta,
    Discrete,
    Distribution,
    DistributionAdapter,
    Exponential,
    LogNormal,
    LogNormalRange,
    LogUniform,
    Normal,
    NormalRange,
    Point,
    Poisson,
    Triangular,
    Uniform,
    parse_distribution,
)
from nodes.uncertainty.reference import run_parameter_samples
from nodes.uncertainty.sample_frames import samples_of, sum_samples, summarise, with_samples
from nodes.uncertainty.sampling import SampleDesign, UncertainVariable, sample, sample_all, uniforms
from nodes.units import unit_registry
from params.param import NumberParameter

if TYPE_CHECKING:
    from nodes.context import Context

pytestmark = pytest.mark.django_db


ALL_KINDS: list[Distribution] = [
    Point(value=4.0),
    Normal(mean=10.0, sd=2.0),
    NormalRange(low=6.0, high=14.0),
    LogNormal(mean=12.0, sd=3.0),
    LogNormalRange(low=2.0, high=8.0, level=0.95),
    Uniform(low=-2.0, high=3.0),
    LogUniform(low=1.0, high=100.0),
    Triangular(low=0.0, mode=1.0, high=4.0),
    Beta(a=2.0, b=5.0),
    Poisson(lam=4.0),
    Exponential(mean=0.5),
    Discrete(values=(3.0, 1.0, 2.0)),
]


@pytest.mark.parametrize('dist', ALL_KINDS, ids=lambda d: d.kind)
def test_every_kind_round_trips_through_json(dist: Distribution) -> None:
    dumped = DistributionAdapter.dump_json(dist)
    assert DistributionAdapter.validate_json(dumped) == dist


def test_parameters_are_stored_under_their_names() -> None:
    assert DistributionAdapter.dump_python(Normal(mean=10.0, sd=2.0)) == {'kind': 'normal', 'mean': 10.0, 'sd': 2.0}
    assert DistributionAdapter.validate_python({'kind': 'lognormal', 'mean': 12, 'sd': 3}) == LogNormal(mean=12.0, sd=3.0)


def test_json_schema_offers_every_kind_with_its_fields() -> None:
    """A form is built from this: the kinds to choose from, and each kind's fields."""
    schema = DistributionAdapter.json_schema()
    kinds = {name: d['properties']['kind']['const'] for name, d in schema['$defs'].items()}
    assert set(kinds.values()) == {d.kind for d in ALL_KINDS}
    assert set(schema['$defs']['Triangular']['properties']) == {'kind', 'low', 'mode', 'high'}
    assert schema['$defs']['Normal']['properties']['sd']['exclusiveMinimum'] == 0


@pytest.mark.parametrize(
    'bad',
    [
        {'kind': 'normal', 'mean': 1, 'sd': 0},
        {'kind': 'uniform', 'low': 5, 'high': 1},
        {'kind': 'lognormal_range', 'low': 0, 'high': 3},
        {'kind': 'normal_range', 'low': 1, 'high': 2, 'level': 1.0},
        {'kind': 'triangular', 'low': 0, 'mode': 5, 'high': 4},
        {'kind': 'discrete', 'values': []},
        {'kind': 'normal', 'mean': 1, 'sd': 1, 'extra': 2},
        {'kind': 'gamma', 'shape': 2},
    ],
)
def test_invalid_distributions_are_refused(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        DistributionAdapter.validate_python(bad)


@pytest.mark.parametrize('dist', ALL_KINDS, ids=lambda d: d.kind)
def test_mean_and_median_agree_with_the_samples(dist: Distribution) -> None:
    samples = sample(UncertainVariable(id='x', distribution=dist), SampleDesign(size=200_000))
    assert samples.mean() == pytest.approx(dist.expectation, rel=0.01, abs=1e-3)
    assert np.median(samples) == pytest.approx(dist.median, rel=0.02, abs=0.02)


def test_lognormal_range_is_centred_on_a_log_scale() -> None:
    dist = LogNormalRange(low=2.0, high=8.0)
    assert dist.median == pytest.approx(4.0)
    assert dist.expectation > dist.median
    assert dist.ppf(np.array([0.05, 0.95])) == pytest.approx([2.0, 8.0])


def test_normal_range_covers_its_level() -> None:
    assert NormalRange(low=6.0, high=14.0, level=0.8).ppf(np.array([0.1, 0.9])) == pytest.approx([6.0, 14.0])


@pytest.mark.parametrize(
    ('text', 'expected'),
    [
        ('1-10(log)', LogUniform(low=1.0, high=10.0)),
        ('-2 - 3', Uniform(low=-2.0, high=3.0)),
        ('12±3(log)', LogNormal(mean=12.0, sd=3.0)),
        ('12+-3', Normal(mean=12.0, sd=3.0)),
        ('1.5e3±200', Normal(mean=1500.0, sd=200.0)),
        ('beta(2, 5)', Beta(a=2.0, b=5.0)),
        ('Poisson(4)', Poisson(lam=4.0)),
        ('exponential(0.5)', Exponential(mean=0.5)),
        ('[3, 1, 2]', Discrete(values=(1.0, 2.0, 3.0))),
        ('42', Point(value=42.0)),
        ('.5', Point(value=0.5)),
    ],
)
def test_import_old_text(text: str, expected: Distribution) -> None:
    assert parse_distribution(text) == expected


def test_import_old_normal_interval() -> None:
    dist = parse_distribution('10(6,14)')
    assert isinstance(dist, Normal)
    assert dist.mean == 10.0
    assert dist.sd == pytest.approx(4 / 1.959963984540054)


@pytest.mark.parametrize('text', ['12x5', 'abc', '5-1', '0-3(log)', '3±0', '', 'beta(0,1)'])
def test_import_refuses_bad_text(text: str) -> None:
    with pytest.raises(ValueError, match='distribution'):
        parse_distribution(text)


def test_samples_depend_on_variable_id_and_seed_only() -> None:
    design = SampleDesign(size=50, seed=7)
    a = UncertainVariable.from_text('grid_factor', '0.2±0.05')
    b = UncertainVariable.from_text('heat_price', '80-120')
    alone = sample(a, design)
    together = sample_all([b, a], design)
    assert np.array_equal(alone, together['grid_factor'])
    assert not np.array_equal(uniforms('grid_factor', design), uniforms('heat_price', design))
    assert not np.array_equal(alone, sample(a, SampleDesign(size=50, seed=8)))


def test_variable_with_two_distributions_is_refused() -> None:
    with pytest.raises(ValueError, match='two different distributions'):
        sample_all([UncertainVariable.from_text('x', '1-2'), UncertainVariable.from_text('x', '1-3')], SampleDesign(size=3))


def test_latin_hypercube_puts_one_sample_in_each_stratum() -> None:
    u = uniforms('x', SampleDesign(size=100, method='lhs'))
    assert sorted(np.floor(u * 100).astype(int).tolist()) == list(range(100))


def test_lognormal_keeps_its_arithmetic_mean() -> None:
    samples = sample(UncertainVariable.from_text('x', '12±3(log)'), SampleDesign(size=20000))
    assert samples.mean() == pytest.approx(12.0, rel=0.01)
    assert samples.std() == pytest.approx(3.0, rel=0.03)


def test_sum_samples_equals_summing_each_sample() -> None:
    rng = np.random.default_rng(0)
    n = 8
    keys = pl.DataFrame({'sector': ['a', 'b', 'a', 'c', 'b', 'a'], 'fuel': ['x', 'x', 'y', 'x', 'x', 'x']})
    array = rng.random((keys.height, n))
    df = with_samples(keys, 'value', array)
    out = sum_samples(df, ['sector'], 'value').sort('sector')
    expected = {s: array[keys['sector'].to_numpy() == s].sum(axis=0) for s in ['a', 'b', 'c']}
    assert out['sector'].to_list() == ['a', 'b', 'c']
    got = samples_of(out, 'value')
    for i, s in enumerate(['a', 'b', 'c']):
        assert np.allclose(got[i], expected[s])


def test_sample_vectors_multiply_elementwise_after_a_join() -> None:
    activity = with_samples(pl.DataFrame({'fuel': ['x', 'y']}), 'activity', np.array([[1.0, 2.0], [3.0, 4.0]]))
    factor = with_samples(pl.DataFrame({'fuel': ['x', 'y']}), 'factor', np.array([[10.0, 20.0], [30.0, 40.0]]))
    product = activity.join(factor, on='fuel').with_columns((pl.col('activity') * pl.col('factor')).alias('value'))
    assert samples_of(product.sort('fuel'), 'value').tolist() == [[10.0, 40.0], [90.0, 160.0]]


def test_summarise() -> None:
    df = with_samples(pl.DataFrame({'sector': ['a']}), 'value', np.arange(1.0, 101.0).reshape(1, 100))
    out = summarise(df, 'value')
    assert out.columns == ['sector', 'value_mean', 'value_q05', 'value_q50', 'value_q95']
    assert out['value_mean'][0] == pytest.approx(50.5)
    assert out['value_q50'][0] == pytest.approx(50.5)


class _ScaledByParameter(Node):
    """Output: a fixed series times the global parameter ``factor``. Test-only."""

    global_parameters = ['factor']
    allow_unknown_dimensions = True

    def compute(self) -> PathsDataFrame:
        factor = self.get_global_parameter_value('factor', required=True)
        assert isinstance(factor, float)
        df = pl.DataFrame(
            {YEAR_COLUMN: [2020, 2021], VALUE_COLUMN: [1.0 * factor, 2.0 * factor], FORECAST_COLUMN: [False, True]},
        )
        meta = DataFrameMeta(units={VALUE_COLUMN: unit_registry.parse_units('kt/a')}, primary_keys=[YEAR_COLUMN])
        return to_ppdf(df, meta)


def _context_with_parameter(identifier: str) -> tuple[Context, NumberParameter, Node]:
    instance = InstanceFactory.create(id=identifier, name=identifier)
    InstanceConfigFactory.create(identifier=instance.id, instance=instance, name=identifier)
    context = instance.context
    param = NumberParameter(local_id='factor', is_customizable=True)
    param.set(1.0)
    context.add_global_parameter(param)
    node = _ScaledByParameter(
        id='scaled',
        context=context,
        name=TranslatedString('scaled', default_language='en'),
        unit=unit_registry.parse_units('kt/a'),
        quantity='emissions',
    )
    context.add_node(node)
    node.finalize_init()
    return context, param, node


def test_reference_loop_gives_one_output_per_sample_and_restores_the_parameter() -> None:
    context, param, node = _context_with_parameter('uncertainty-reference')
    design = SampleDesign(size=5, seed=3)
    variable = UncertainVariable.from_text('factor', '2-4')

    out = run_parameter_samples(context, node, {'factor': variable}, design)

    assert SAMPLE_COLUMN in out.primary_keys
    draws = sample(variable, design)
    first_year = out.filter(pl.col(YEAR_COLUMN) == 2020).sort(SAMPLE_COLUMN)
    assert np.allclose(first_year[VALUE_COLUMN].to_numpy(), draws)
    assert param.value == 1.0
    assert node.get_output_pl()[VALUE_COLUMN].to_list() == [1.0, 2.0]


def test_reference_loop_uses_the_same_samples_in_every_run() -> None:
    context, _param, node = _context_with_parameter('uncertainty-crn')
    design = SampleDesign(size=4, seed=11)
    variable = UncertainVariable.from_text('factor', '1±0.1')
    first = run_parameter_samples(context, node, {'factor': variable}, design)
    second = run_parameter_samples(context, node, {'factor': variable}, design)
    assert first.sort([SAMPLE_COLUMN, YEAR_COLUMN]).equals(second.sort([SAMPLE_COLUMN, YEAR_COLUMN]))


def test_context_sample_design_follows_sample_size(context: Context) -> None:
    context.sample_size = 0
    assert context.sample_design is None
    context.sample_size = 50
    assert context.sample_design == SampleDesign(size=50, method='lhs', seed=0)
