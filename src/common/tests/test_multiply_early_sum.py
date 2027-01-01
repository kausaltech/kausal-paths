"""
The early-sum route of ``multiply_with_dims(keep_dims=...)`` against the literal one.

``multiply_with_dims(odf, how, keep_dims=K)`` must give what multiplying first and summing
over every dimension outside ``K`` afterwards gives: the same rows, values, nulls, forecast
flags and unit. The frames are sparse and hold nulls, because those are the cases where a
sum moved past a join could change the result.
"""

import itertools
from typing import Literal

import numpy as np
import polars as pl
import pytest

from common.polars import DataFrameMeta, PathsDataFrame, to_ppdf
from common.polars_ext import PathsExt
from nodes.constants import FORECAST_COLUMN, VALUE_COLUMN, YEAR_COLUMN
from nodes.units import unit_registry

CATEGORIES: dict[str, list[str]] = {
    'sector': ['housing', 'services', 'industry'],
    'building': ['detached', 'terraced', 'apartment', 'office'],
    'region': ['north', 'south', 'east'],
    'fuel': ['gas', 'oil', 'heat_pump'],
}
YEARS = [2020, 2021, 2022, 2023]

How = Literal['left', 'inner', 'outer']

# An autouse fixture of the suite needs the database, though these tests do not.
pytestmark = pytest.mark.django_db


def make_frame(
    dims: list[str], unit: str, rng: np.random.Generator, null_share: float = 0.15, drop_share: float = 0.3
) -> PathsDataFrame:
    rows = []
    for year in YEARS:
        for cats in itertools.product(*(CATEGORIES[dim] for dim in dims)):
            if rng.random() < drop_share:
                continue
            value = None if rng.random() < null_share else rng.uniform(0.5, 10.0)
            rows.append({
                YEAR_COLUMN: year,
                **dict(zip(dims, cats, strict=True)),
                VALUE_COLUMN: value,
                FORECAST_COLUMN: year >= 2022,
            })
    schema = {YEAR_COLUMN: pl.Int64, **dict.fromkeys(dims, pl.String), VALUE_COLUMN: pl.Float64, FORECAST_COLUMN: pl.Boolean}
    meta = DataFrameMeta(units={VALUE_COLUMN: unit_registry.parse_units(unit)}, primary_keys=[YEAR_COLUMN, *dims])
    return to_ppdf(pl.DataFrame(rows, schema=schema), meta=meta)


def literal(left: PathsDataFrame, right: PathsDataFrame, how: How, keep: set[str]) -> PathsDataFrame:
    product = left.paths.multiply_with_dims(right, how=how)
    dropped = [dim for dim in product.dim_ids if dim not in keep]
    return product.paths.sum_over_dims(dropped) if dropped else product


def assert_same(expected: PathsDataFrame, actual: PathsDataFrame) -> None:
    assert set(expected.primary_keys) == set(actual.primary_keys)
    assert expected.get_unit(VALUE_COLUMN) == actual.get_unit(VALUE_COLUMN)
    keys = sorted(expected.primary_keys)
    cols = [*keys, VALUE_COLUMN, FORECAST_COLUMN]
    exp = pl.DataFrame(expected).select(cols).sort(keys, nulls_last=True)
    act = pl.DataFrame(actual).select(cols).sort(keys, nulls_last=True)
    assert exp.height == act.height
    assert exp.select(keys).equals(act.select(keys))
    assert exp[FORECAST_COLUMN].equals(act[FORECAST_COLUMN])
    assert exp[VALUE_COLUMN].is_null().equals(act[VALUE_COLUMN].is_null())
    diff = (exp[VALUE_COLUMN] - act[VALUE_COLUMN]).abs().fill_null(0.0)
    assert diff.max() <= 1e-9 * max(1.0, exp[VALUE_COLUMN].abs().max() or 0.0)  # type: ignore[operator]


LAYOUTS: list[tuple[list[str], list[str], set[str]]] = [
    # activity[sector, building, region] x factor[building, fuel] -> [sector]:
    # region and fuel are summed early, building after the product.
    (['sector', 'building', 'region'], ['building', 'fuel'], {'sector'}),
    # No contracted dimension: only the early sums.
    (['sector', 'building', 'region'], ['building', 'fuel'], {'sector', 'building'}),
    # A unique dimension that is kept is broadcast, not summed.
    (['sector', 'building', 'region'], ['building', 'fuel'], {'sector', 'fuel'}),
    # Only a contracted dimension.
    (['building'], ['building'], set()),
    # Only the left operand has something to drop.
    (['sector', 'region'], ['sector'], {'sector'}),
    # Nothing dropped: the plain product.
    (['sector', 'region'], ['sector'], {'sector', 'region'}),
]


@pytest.mark.parametrize('how', ['inner', 'left', 'outer'])
@pytest.mark.parametrize(('left_dims', 'right_dims', 'keep'), LAYOUTS)
@pytest.mark.parametrize('seed', range(5))
def test_early_sum_equals_literal(left_dims: list[str], right_dims: list[str], keep: set[str], how: How, seed: int) -> None:
    rng = np.random.default_rng(seed)
    left = make_frame(left_dims, 'GWh/a', rng)
    right = make_frame(right_dims, 't/GWh', rng)
    assert_same(literal(left, right, how, keep), left.paths.multiply_with_dims(right, how=how, keep_dims=keep))


def test_unique_dimension_is_summed_before_the_join(monkeypatch: pytest.MonkeyPatch) -> None:
    """The early route joins frames that no longer carry the dropped unique dimensions."""
    rng = np.random.default_rng(0)
    left = make_frame(['sector', 'building', 'region'], 'GWh/a', rng, null_share=0.0, drop_share=0.0)
    right = make_frame(['building', 'fuel'], 't/GWh', rng, null_share=0.0, drop_share=0.0)
    heights: list[int] = []
    original = PathsExt._multiply_with_dims

    def spy(self: PathsExt, odf: PathsDataFrame, how: How) -> PathsDataFrame:
        out = original(self, odf, how)
        heights.append(out.height)
        return out

    monkeypatch.setattr(PathsExt, '_multiply_with_dims', spy)
    left.paths.multiply_with_dims(right, keep_dims={'sector'})
    # year x sector x building, not year x sector x building x region x fuel.
    assert heights == [len(YEARS) * 3 * 4]
