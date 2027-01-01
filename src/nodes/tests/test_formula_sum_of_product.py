"""
``sum_dim(a * b * ..., dim)`` in a formula sums as early as it can and gives the literal result.

The formula's product is planned: a dimension only one factor has is summed out of it before
the join, so ``sum_dim(activity * factor, building)`` does not build the frame over every
dimension of both. These tests check that the result is the one multiplying first and
summing afterwards gives, and that the planned route really is taken.
"""

import itertools
from typing import TYPE_CHECKING, Literal

import numpy as np
import polars as pl
import pytest

from kausal_common.i18n.pydantic import TranslatedString

from common.polars import DataFrameMeta, PathsDataFrame, to_ppdf
from common.polars_ext import PathsExt
from nodes.constants import FORECAST_COLUMN, VALUE_COLUMN, YEAR_COLUMN
from nodes.defs.node_defs import FormulaConfig, NodeSpec
from nodes.edges import Edge
from nodes.formula import FormulaNode
from nodes.node import Node
from nodes.tests.factories import InstanceConfigFactory, InstanceFactory
from nodes.units import unit_registry

if TYPE_CHECKING:
    from nodes.context import Context

pytestmark = pytest.mark.django_db

CATEGORIES: dict[str, list[str]] = {
    'sector': ['housing', 'services'],
    'building': ['detached', 'apartment', 'office'],
    'region': ['north', 'south'],
    'fuel': ['gas', 'oil', 'heat_pump'],
}
YEARS = [2020, 2021, 2022]


class _FixedOutputNode(Node):
    """A leaf node whose output is a fixed frame. Test-only."""

    allow_unknown_dimensions: bool = True

    def __init__(self, *args, fixed_df: PathsDataFrame, **kwargs):
        super().__init__(*args, **kwargs)
        self._fixed_df = fixed_df

    def compute(self) -> PathsDataFrame:
        return self._fixed_df


def _frame(dims: list[str], unit: str, rng: np.random.Generator) -> PathsDataFrame:
    rows = []
    for year in YEARS:
        for cats in itertools.product(*(CATEGORIES[dim] for dim in dims)):
            if rng.random() < 0.25:
                continue
            value = None if rng.random() < 0.15 else rng.uniform(0.5, 10.0)
            rows.append({
                YEAR_COLUMN: year,
                **dict(zip(dims, cats, strict=True)),
                VALUE_COLUMN: value,
                FORECAST_COLUMN: year >= 2022,
            })
    schema = {YEAR_COLUMN: pl.Int64, **dict.fromkeys(dims, pl.String), VALUE_COLUMN: pl.Float64, FORECAST_COLUMN: pl.Boolean}
    meta = DataFrameMeta(units={VALUE_COLUMN: unit_registry.parse_units(unit)}, primary_keys=[YEAR_COLUMN, *dims])
    return to_ppdf(pl.DataFrame(rows, schema=schema), meta=meta)


def _formula_node(context: Context, formula: str, inputs: dict[str, PathsDataFrame], unit: str) -> FormulaNode:
    target = FormulaNode(
        id='target',
        context=context,
        name=TranslatedString('target', default_language='en'),
        unit=unit_registry.parse_units(unit),
        quantity='emissions',
    )
    target._spec = NodeSpec(type_config=FormulaConfig(formula=formula))
    for node_id, df in inputs.items():
        source = _FixedOutputNode(
            id=node_id,
            context=context,
            name=TranslatedString(node_id, default_language='en'),
            unit=df.get_unit(VALUE_COLUMN),
            quantity='emissions',
            fixed_df=df,
        )
        edge = Edge(input_node=source, output_node=target, tags=[])
        source.add_edge(edge)
        target.add_edge(edge)
    return target


def _context(identifier: str) -> Context:
    instance = InstanceFactory.create(id=identifier, name=identifier)
    InstanceConfigFactory.create(identifier=instance.id, instance=instance, name=identifier)
    return instance.context


def _assert_same(expected: PathsDataFrame, actual: PathsDataFrame) -> None:
    keys = sorted(expected.primary_keys)
    assert sorted(actual.primary_keys) == keys
    cols = [*keys, VALUE_COLUMN, FORECAST_COLUMN]
    exp = pl.DataFrame(expected).select(cols).sort(keys)
    act = pl.DataFrame(actual).select(cols).sort(keys)
    assert exp.select(keys).equals(act.select(keys))
    assert exp[FORECAST_COLUMN].equals(act[FORECAST_COLUMN])
    assert exp[VALUE_COLUMN].is_null().equals(act[VALUE_COLUMN].is_null())
    assert ((exp[VALUE_COLUMN] - act[VALUE_COLUMN]).abs().fill_null(0.0) < 1e-9).all()


def _literal(frames: list[PathsDataFrame], dims: list[str] | None) -> PathsDataFrame:
    product = frames[0]
    for frame in frames[1:]:
        product = product.paths.multiply_with_dims(frame, how='inner')
    if dims is None:
        return product.paths.sum_over_dims()
    for dim in dims:
        product = product.paths.sum_over_dims(dim)
    return product


ACTIVITY_FACTOR = {'activity': ['sector', 'building', 'region'], 'factor': ['building', 'fuel']}

CASES: list[tuple[str, dict[str, list[str]], list[str] | None]] = [
    # A dimension only the first factor has.
    ('sum_dim(activity * factor, region)', ACTIVITY_FACTOR, ['region']),
    # Only a contracted dimension: nothing can be summed early, the result must still agree.
    ('sum_dim(activity * factor, building)', ACTIVITY_FACTOR, ['building']),
    # Nested sums are planned together: region and fuel early, building after the product.
    ('sum_dim(sum_dim(sum_dim(activity * factor, building), region), fuel)', ACTIVITY_FACTOR, ['building', 'region', 'fuel']),
    # A dimension only the first factor has, in a chain of three.
    (
        'sum_dim(activity * share * factor, region)',
        {'activity': ['sector', 'region'], 'share': ['sector', 'fuel'], 'factor': ['fuel']},
        ['region'],
    ),
    # A dimension the first factor has and the last one needs again: not summed early.
    (
        'sum_dim(activity * share * factor, fuel)',
        {'activity': ['sector', 'fuel'], 'share': ['sector'], 'factor': ['fuel']},
        ['fuel'],
    ),
    # Every dimension.
    ('sum_dim(activity * factor)', ACTIVITY_FACTOR, None),
]


@pytest.mark.parametrize(('formula', 'layout', 'dims'), CASES)
@pytest.mark.parametrize('seed', range(3))
def test_sum_of_product_equals_literal(formula: str, layout: dict[str, list[str]], dims: list[str] | None, seed: int) -> None:
    rng = np.random.default_rng(seed)
    names = list(layout)
    units = {name: 'GWh/a' if i == 0 else 't/GWh' if i == len(names) - 1 else 'dimensionless' for i, name in enumerate(names)}
    inputs = {name: _frame(layout[name], units[name], rng) for name in names}
    target = _formula_node(_context(f'sum-of-product-{seed}'), formula, inputs, unit='t/a')

    out = target.compute()

    t_per_a = unit_registry.parse_units('t/a')
    _assert_same(_literal(list(inputs.values()), dims).ensure_unit(VALUE_COLUMN, t_per_a), out.ensure_unit(VALUE_COLUMN, t_per_a))


def test_sum_of_product_takes_the_planned_route(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(0)
    inputs = {
        'activity': _frame(['sector', 'building', 'region'], 'GWh/a', rng),
        'factor': _frame(['building', 'fuel'], 't/GWh', rng),
    }
    formula = 'sum_dim(sum_dim(activity * factor, region), fuel)'
    target = _formula_node(_context('sum-of-product-route'), formula, inputs, unit='t/a')
    joined: list[set[str]] = []
    original = PathsExt._multiply_with_dims

    def spy(self: PathsExt, odf: PathsDataFrame, how: Literal['left', 'inner', 'outer']) -> PathsDataFrame:
        out = original(self, odf, how)
        joined.append(set(out.dim_ids))
        return out

    monkeypatch.setattr(PathsExt, '_multiply_with_dims', spy)
    target.compute()

    # region and fuel were summed out of their factors before the join.
    assert joined == [{'sector', 'building'}]
