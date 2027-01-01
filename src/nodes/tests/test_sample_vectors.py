"""
Frames whose values are sample vectors, the representation for computing every Monte Carlo sample at once.

Every helper is checked against the same operation done one sample at a time, since that is
what the vector form must reproduce: slicing and stacking are inverse, a group sum treats a
null as a missing row, filling handles nulls of whole rows and of single samples, arithmetic
with a null operand gives a null row, and the vectorised flag is not inherited.
"""

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import polars as pl
import pytest

from common import qualifiers
from common.polars import DataFrameMeta, PathsDataFrame, keep_null_rows, to_ppdf
from nodes.constants import FORECAST_COLUMN, SAMPLE_COLUMN, VALUE_COLUMN, YEAR_COLUMN
from nodes.defs.transform_def import ExtendFutureOp, ExtendOp
from nodes.node import Node
from nodes.transforms import PipelineEnv, _takes_vectors, apply_operation
from nodes.uncertainty.sample_frames import (
    coalesce_samples,
    constant,
    fill_null,
    forward_fill,
    has_nan,
    interpolate_samples,
    interpolate_then_backfill,
    map_samples,
    sample_element,
    slice_samples,
    stack_samples,
    sum_sample_groups,
    summarise,
    unstack_samples,
)
from nodes.units import unit_registry

if TYPE_CHECKING:
    from nodes.context import Context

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


def _masked_nulls() -> pl.DataFrame:
    """Sample vectors whose null rows are made by when/then, so that values remain underneath them."""
    hidden = pl.Series('v', np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]), dtype=VECTOR)
    return pl.DataFrame({'d': ['a', 'a', 'a'], 'v': [1.0, None, None]}).with_columns(
        pl.when(pl.col('v').is_not_null()).then(pl.lit(hidden)).alias('v'),
    )


def test_a_sample_of_a_null_row_is_null_whatever_lies_underneath() -> None:
    df = _masked_nulls()

    # Polars reads the values under a null row; sample_element does not.
    assert df.select(pl.col('v').arr.get(1))['v'].to_list() == [2.0, 5.0, 8.0]
    assert df.select(sample_element('v', 1))['v'].to_list() == [2.0, None, None]
    meta = DataFrameMeta(units={'v': unit_registry.parse_units('t')}, primary_keys=['d'])
    assert slice_samples(to_ppdf(df.with_row_index('i'), meta), 0)['v'].to_list() == [1.0, None, None]
    assert df.select(forward_fill(df, 'v', ['d']).alias('v'))['v'].to_list() == [[1.0, 2.0, 3.0]] * 3


def test_coalesce_takes_each_sample_from_where_it_has_a_value() -> None:
    df = pl.DataFrame(
        {'left': [[1.0, None, 3.0], None, [5.0, 6.0, 7.0], None], 'right': [[9.0, 9.0, 9.0], [4.0, 4.0, 4.0], None, None]},
        schema={'left': VECTOR, 'right': VECTOR},
    )
    assert coalesce_samples(df, 'left', 'right').to_list() == [[1.0, 9.0, 3.0], [4.0, 4.0, 4.0], [5.0, 6.0, 7.0], None]
    plain = pl.DataFrame(
        {'left': [[1.0, 2.0, 3.0], None, None], 'right': [8.0, 9.0, None]}, schema={'left': VECTOR, 'right': pl.Float64}
    )
    assert coalesce_samples(plain, 'left', 'right').to_list() == [[1.0, 2.0, 3.0], [9.0, 9.0, 9.0], None]
    assert coalesce_samples(
        _masked_nulls().rename({'v': 'left'}).with_columns(pl.lit(0.0).alias('right')), 'left', 'right'
    ).to_list() == [
        [1.0, 2.0, 3.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ]


def test_an_operation_mapped_over_samples_sees_one_sample_at_a_time() -> None:
    stacked = stack_samples(_samples())
    seen: list[pl.DataType] = []

    def operation(df: PathsDataFrame) -> PathsDataFrame:
        seen.append(df.schema[VALUE_COLUMN])
        return df.with_columns(pl.col(VALUE_COLUMN).cum_sum().over('sector'))

    mapped = map_samples(stacked, operation)

    assert seen == [pl.Float64] * 3
    assert mapped.schema[VALUE_COLUMN] == VECTOR
    for index, sample in enumerate(_samples()):
        expected = sample.sort([YEAR_COLUMN, 'sector']).with_columns(pl.col(VALUE_COLUMN).cum_sum().over('sector'))
        got = slice_samples(mapped, index).drop_nulls(VALUE_COLUMN).sort([YEAR_COLUMN, 'sector'])
        assert got[VALUE_COLUMN].to_list() == expected.drop_nulls(VALUE_COLUMN)[VALUE_COLUMN].to_list()


def test_an_unchecked_frame_operation_runs_once_per_sample() -> None:
    stacked = stack_samples(_samples())

    cumulative = stacked.paths.get_operation('cumulative')(stacked, None)

    assert cumulative.schema[VALUE_COLUMN] == VECTOR
    for index in range(3):
        alone = slice_samples(stacked, index)
        expected = alone.paths.get_operation('cumulative')(alone, None)
        assert slice_samples(cumulative, index).sort([YEAR_COLUMN, 'sector']).equals(expected.sort([YEAR_COLUMN, 'sector']))


def _extend_env() -> PipelineEnv:
    instance = SimpleNamespace(maximum_historical_year=2021, model_end_year=2024)
    return PipelineEnv(context=cast('Context', SimpleNamespace(instance=instance, qualifiers=qualifiers.BUILTIN_QUALIFIERS)))


@pytest.mark.parametrize(
    'samples',
    [
        pytest.param(
            [
                _frame([1.0, 2.0, None], ['a', 'b', 'b'], [2020, 2020, 2021]),
                _frame([3.0, 4.0, None], ['a', 'b', 'b'], [2020, 2020, 2021]),
                _frame([5.0, 6.0, None], ['a', 'b', 'b'], [2020, 2020, 2021]),
            ],
            id='whole-row nulls',
        ),
        pytest.param(
            [
                _frame([1.0, 2.0, 7.0], ['a', 'b', 'b'], [2020, 2020, 2021]),
                _frame([3.0, 4.0, None], ['a', 'b', 'b'], [2020, 2020, 2021]),
                _frame([5.0, 6.0, 8.0], ['a', 'b', 'b'], [2020, 2020, 2021]),
            ],
            id='a value null in one sample',
        ),
    ],
)
@pytest.mark.parametrize('op', [ExtendFutureOp(), ExtendOp()], ids=['extend_future', 'extend'])
def test_extending_into_the_forecast_is_each_samples_extension(
    samples: list[PathsDataFrame], op: ExtendFutureOp | ExtendOp
) -> None:
    """
    Carried at once while whole rows are null; sample by sample where a vector is null in some samples only.

    For ``extend_future`` the difference shows with a reported qualifier: a series is carried from
    its last reported row, and a row null in one sample is not reported in that sample. ``extend``
    fills each sample on its own in any case, so it always takes the vectors.
    """
    env = _extend_env()
    stacked = stack_samples(samples)
    stacked = qualifiers.carry_over(stacked, stacked, start=True)
    if isinstance(op, ExtendOp):
        assert _takes_vectors(stacked, op.kind, [VALUE_COLUMN])
    extended = apply_operation(stacked, op, env)

    keys = [YEAR_COLUMN, 'sector']
    assert extended.schema[VALUE_COLUMN] == VECTOR
    for index in range(len(samples)):
        columns = [*keys, VALUE_COLUMN, FORECAST_COLUMN]
        expected = pl.DataFrame(apply_operation(slice_samples(stacked, index), op, env)).sort(keys).select(columns)
        got = pl.DataFrame(slice_samples(extended, index)).sort(keys).select(columns)
        assert got.equals(expected)


def test_a_partial_factor_is_completed_with_unity_in_every_sample() -> None:
    factor = stack_samples([_frame([2.0], ['a'], [2020]), _frame([3.0], ['a'], [2020]), _frame([4.0], ['a'], [2020])])
    target = _frame([10.0, 20.0], ['a', 'b'], [2020, 2020])

    completed = factor.paths.complement_index_from(target).sort('sector')

    assert completed[VALUE_COLUMN].to_list() == [[2.0, 3.0, 4.0], [1.0, 1.0, 1.0]]
    assert completed.select(constant(1.0, VECTOR).alias('c'))['c'].to_list() == [[1.0, 1.0, 1.0]]


def _per_sample(df: pl.DataFrame, column: str, expr: pl.Expr) -> list[list[float | None]]:
    """Apply ``expr`` (on the column renamed ``v``) to each sample of ``column`` on its own, rows by sample."""
    size = df.schema[column].size  # type: ignore[attr-defined]
    columns = [df.select(sample_element(column, i).alias('v')).select(expr.alias('v'))['v'].to_list() for i in range(size)]
    return [list(row) for row in zip(*columns, strict=True)]


def _as_lists(series: pl.Series) -> list[list[float | None]]:
    size = series.dtype.size  # type: ignore[attr-defined]
    return [[None] * size if row is None else list(row) for row in series.to_list()]


def _close(actual: list[list[float | None]], expected: list[list[float | None]]) -> bool:
    """Whether the two agree on where values are missing and are close elsewhere."""
    a = np.array(actual, dtype=float)
    b = np.array(expected, dtype=float)
    return a.shape == b.shape and np.allclose(a, b, equal_nan=True)


GAPPY = pl.DataFrame(
    {'v': [None, [1.0, None, 7.0], None, [3.0, 30.0, None], [5.0, 50.0, 9.0], None]},
    schema={'v': VECTOR},
)


def test_interpolation_of_vectors_is_each_samples_interpolation() -> None:
    """A value missing in one sample only is filled from that sample's neighbours; ends stay empty."""
    assert _close(_as_lists(interpolate_samples(GAPPY, 'v')), _per_sample(GAPPY, 'v', pl.col('v').interpolate()))
    result = interpolate_samples(GAPPY, 'v')
    assert result[0] is None
    assert result[-1] is None


def test_interpolation_then_backfill_of_vectors_is_each_samples() -> None:
    expected = _per_sample(GAPPY, 'v', pl.col('v').interpolate().fill_null(strategy='backward'))
    assert _close(_as_lists(interpolate_then_backfill(GAPPY, 'v')), expected)


def test_nan_is_found_in_a_single_sample() -> None:
    assert not has_nan(GAPPY, 'v')
    with_nan = pl.DataFrame({'v': [[1.0, float('nan'), 2.0], None]}, schema={'v': VECTOR})
    assert has_nan(with_nan, 'v')
    assert has_nan(pl.DataFrame({'v': [float('nan')]}), 'v')
    assert not has_nan(pl.DataFrame({'v': ['a']}), 'v')


def test_a_summary_of_samples_skips_missing_ones_and_keeps_the_unit() -> None:
    df = _frame([1.0, 2.0, 3.0], ['a', 'b', 'c'], [2020, 2020, 2020])
    vectors = pl.Series(VALUE_COLUMN, [[1.0, 2.0, 3.0], [4.0, None, 8.0], None], dtype=VECTOR)
    df = to_ppdf(pl.DataFrame(df).with_columns(vectors), df.get_meta())

    out = summarise(df, VALUE_COLUMN, quantiles=(0.5,))

    rows = {row['sector']: row for row in out.iter_rows(named=True)}
    assert rows['a'][f'{VALUE_COLUMN}_mean'] == pytest.approx(2.0)
    assert rows['a'][f'{VALUE_COLUMN}_sd'] == pytest.approx(1.0)
    assert rows['a'][f'{VALUE_COLUMN}_q50'] == pytest.approx(2.0)
    # The sample where the value is missing is left out.
    assert rows['b'][f'{VALUE_COLUMN}_mean'] == pytest.approx(6.0)
    # Missing in every sample: no statistics.
    assert rows['c'][f'{VALUE_COLUMN}_mean'] is None
    assert rows['c'][f'{VALUE_COLUMN}_sd'] is None
    assert VALUE_COLUMN not in out.columns
    assert out.get_unit(f'{VALUE_COLUMN}_q50') == unit_registry.parse_units('t/a')


def test_a_summary_of_a_plain_value_is_the_value_without_spread() -> None:
    df = _frame([1.0, None], ['a', 'b'], [2020, 2020])
    out = summarise(df, VALUE_COLUMN, quantiles=(0.05, 0.95))
    assert out[f'{VALUE_COLUMN}_mean'].to_list() == [1.0, None]
    assert out[f'{VALUE_COLUMN}_sd'].to_list() == [0.0, None]
    assert out[f'{VALUE_COLUMN}_q05'].to_list() == [1.0, None]
    assert out[f'{VALUE_COLUMN}_q95'].to_list() == [1.0, None]
