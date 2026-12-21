"""
Frames whose values are sample vectors, the representation for computing every Monte Carlo sample at once.

Every helper is checked against the same operation done one sample at a time, since that is
what the vector form must reproduce: slicing and stacking are inverse, a group sum treats a
null as a missing row, filling handles nulls of whole rows and of single samples, arithmetic
with a null operand gives a null row, and the vectorised flag is not inherited.
"""

from typing import Any

import numpy as np
import polars as pl
import pytest

from common.polars import DataFrameMeta, PathsDataFrame, keep_null_rows, to_ppdf
from nodes.constants import FORECAST_COLUMN, SAMPLE_COLUMN, VALUE_COLUMN, YEAR_COLUMN
from nodes.node import Node
from nodes.uncertainty.sample_frames import (
    fill_null,
    forward_fill,
    slice_samples,
    stack_samples,
    sum_sample_groups,
    unstack_samples,
)
from nodes.units import unit_registry

# The autouse instance_config fixture in conftest.py writes to the database.
pytestmark = pytest.mark.django_db

VECTOR = pl.Array(pl.Float64, 3)


def _frame(values: list[float | None], sectors: list[str], years: list[int]) -> PathsDataFrame:
    meta = DataFrameMeta(units={VALUE_COLUMN: unit_registry.parse_units('t/a')}, primary_keys=[YEAR_COLUMN, 'sector'])
    data = pl.DataFrame({YEAR_COLUMN: years, 'sector': sectors, FORECAST_COLUMN: [False] * len(years), VALUE_COLUMN: values})
    return to_ppdf(data, meta)


def _samples() -> list[PathsDataFrame]:
    return [
        _frame([1.0, 2.0, None], ['a', 'b', 'a'], [2020, 2020, 2021]),
        _frame([3.0, 4.0, 5.0], ['a', 'b', 'a'], [2020, 2020, 2021]),
        _frame([6.0], ['a'], [2020]),
    ]


def test_stack_and_slice_are_inverse() -> None:
    stacked = stack_samples(_samples())

    assert stacked.schema[VALUE_COLUMN] == VECTOR
    assert stacked.primary_keys == [YEAR_COLUMN, 'sector']
    assert stacked.get_unit(VALUE_COLUMN) == unit_registry.parse_units('t/a')
    rows = {(row[YEAR_COLUMN], row['sector']): row[VALUE_COLUMN] for row in stacked.iter_rows(named=True)}
    assert rows[2020, 'a'] == [1.0, 3.0, 6.0]
    # A row some samples lack is null in those samples.
    assert rows[2020, 'b'] == [2.0, 4.0, None]
    assert rows[2021, 'a'] == [None, 5.0, None]
    for index, sample in enumerate(_samples()):
        sliced = slice_samples(stacked, index).drop_nulls(VALUE_COLUMN).sort([YEAR_COLUMN, 'sector'])
        assert sliced.equals(sample.drop_nulls(VALUE_COLUMN).sort([YEAR_COLUMN, 'sector']))


def test_a_row_null_in_every_sample_stays_a_null_row() -> None:
    stacked = stack_samples([_frame([None], ['a'], [2020]), _frame([None], ['a'], [2020])])

    assert stacked[VALUE_COLUMN].null_count() == 1


def test_unstack_gives_one_row_per_sample() -> None:
    long = unstack_samples(stack_samples(_samples()), SAMPLE_COLUMN)

    assert long.height == 9
    assert long.primary_keys == [YEAR_COLUMN, 'sector', SAMPLE_COLUMN]
    assert long.filter(pl.col(SAMPLE_COLUMN) == 1)[VALUE_COLUMN].sum() == pytest.approx(12.0)


def test_group_sum_equals_the_sum_of_each_sample() -> None:
    stacked = pl.DataFrame(stack_samples(_samples()))

    sums = sum_sample_groups(stacked, [YEAR_COLUMN], [VALUE_COLUMN]).sort(YEAR_COLUMN)

    for index, sample in enumerate(_samples()):
        expected = pl.DataFrame(sample).group_by(YEAR_COLUMN).agg(pl.col(VALUE_COLUMN).sum())
        for year, total in expected.iter_rows():
            row = sums.filter(pl.col(YEAR_COLUMN) == year)
            assert row[VALUE_COLUMN].to_list()[0][index] == pytest.approx(total)
    # A year missing from one sample sums to zero there, as an empty group does.
    assert sums.filter(pl.col(YEAR_COLUMN) == 2021)[VALUE_COLUMN].to_list()[0] == [0.0, 5.0, 0.0]


def test_sum_over_dims_sums_sample_vectors() -> None:
    stacked = stack_samples(_samples())

    summed = stacked.paths.sum_over_dims('sector').sort(YEAR_COLUMN)

    assert summed.schema[VALUE_COLUMN] == VECTOR
    assert summed[VALUE_COLUMN].to_list() == [[3.0, 7.0, 6.0], [0.0, 5.0, 0.0]]
    assert summed[FORECAST_COLUMN].to_list() == [False, False]


def test_fill_null_fills_rows_and_single_samples() -> None:
    df = pl.DataFrame({'v': [[1.0, None, 2.0], None]}, schema={'v': VECTOR})

    assert df.select(fill_null(df, 'v', 0.0))['v'].to_list() == [[1.0, 0.0, 2.0], [0.0, 0.0, 0.0]]
    plain = pl.DataFrame({'v': [1.0, None]})
    assert plain.select(fill_null(plain, 'v', 0.0))['v'].to_list() == [1.0, 0.0]


def test_forward_fill_fills_each_sample_as_it_would_alone() -> None:
    df = pl.DataFrame(
        {'d': ['a', 'a', 'a', 'b'], 'v': [[1.0, 2.0, 3.0], None, [None, 5.0, None], None]},
        schema={'d': pl.String, 'v': VECTOR},
    )

    filled = df.select(forward_fill(df, 'v', ['d']).alias('v'))['v'].to_list()

    assert filled == [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.0, 5.0, 3.0], None]
    whole_rows = df.filter(pl.col('d') == 'b').vstack(df.head(2))
    assert whole_rows.select(forward_fill(whole_rows, 'v', ['d']).alias('v'))['v'].to_list()[2] == [1.0, 2.0, 3.0]


def test_arithmetic_with_a_null_operand_gives_a_null_row() -> None:
    df = pl.DataFrame({'v': [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], 'f': [2.0, None]}, schema={'v': VECTOR, 'f': pl.Float64})

    # Polars itself broadcasts the null into a vector of nulls, which drop_nulls would keep.
    assert df.select(pl.col('v') * pl.col('f'))['v'].to_list()[1] == [None, None, None]
    product = df.select(keep_null_rows(pl.col('v') * pl.col('f'), [pl.col('v'), pl.col('f')]).alias('v'))
    assert product['v'].to_list() == [[2.0, 4.0, 6.0], None]


def test_multiply_cols_keeps_null_rows_for_sample_vectors() -> None:
    meta = DataFrameMeta(
        units={'v': unit_registry.parse_units('t'), 'f': unit_registry.parse_units('1/a')}, primary_keys=[YEAR_COLUMN]
    )
    data = pl.DataFrame(
        {YEAR_COLUMN: [2020, 2021], 'v': [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], 'f': [2.0, None]},
        schema={YEAR_COLUMN: pl.Int64, 'v': VECTOR, 'f': pl.Float64},
    )

    product = to_ppdf(data, meta).multiply_cols(['v', 'f'], 'out').drop_nulls('out')

    assert product[YEAR_COLUMN].to_list() == [2020]
    assert np.allclose(product['out'].to_list()[0], [2.0, 4.0, 6.0])


def test_vectorised_is_declared_per_class() -> None:
    class Vectorised(Node):
        vectorised = True

        def compute(self) -> Any:
            raise NotImplementedError

    class Child(Vectorised):
        pass

    assert Vectorised.vectorised
    assert not Child.vectorised
    assert not Node.vectorised
