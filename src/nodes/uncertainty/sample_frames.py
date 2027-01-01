"""
Samples as a vector column: option C of the plan (§5).

A frame keeps one row per combination of its real dimensions, and its value column holds the
N samples of that cell as a fixed-size ``pl.Array(pl.Float64, N)``. Joins then match the keys
once instead of N times, and the iteration index never becomes a dimension.

Polars already multiplies, divides and adds ``Array`` columns elementwise, and broadcasts a
plain ``Float64`` column against one. What it lacks (checked on 1.43) is a sum over rows:
``group_by().agg(pl.col(c).sum())`` refuses an ``Array`` column. ``sum_samples`` fills that gap
with numpy.

A null row counts as zero in a sum, as a null does in ``pl.sum``. A null *inside* a vector is
not supported in this draft: numpy sees it as NaN, and NaN propagates.
"""

from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import numpy.typing as npt
import polars as pl

from common import polars as ppl

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from .distributions import Samples


def sample_dtype(size: int) -> pl.Array:
    return pl.Array(pl.Float64, size)


def with_samples(df: pl.DataFrame, column: str, samples: Samples) -> pl.DataFrame:
    """Put a (rows, N) array into ``column`` as one vector per row."""
    if samples.ndim != 2 or samples.shape[0] != df.height:
        raise ValueError('Samples must have one row per frame row')
    return df.with_columns(pl.Series(column, samples, dtype=sample_dtype(samples.shape[1])))


def sample_element(column: str, index: int) -> pl.Expr:
    """
    Return element ``index`` of each sample vector of ``column``: the column as sample ``index`` sees it.

    A null row gives null. Polars' ``arr.get`` alone does not ensure that: a row made null by
    ``when/then`` keeps the values it had, and ``arr.get`` (like ``Series.to_numpy``) reads
    them (Polars 1.43).
    """
    return pl.when(pl.col(column).is_not_null()).then(pl.col(column).arr.get(index, null_on_oob=False))


def samples_of(df: pl.DataFrame, column: str) -> Samples:
    """Return the (rows, N) array of ``column``, with null rows as zeros."""
    dtype = df.schema[column]
    if not isinstance(dtype, pl.Array):
        raise TypeError('Column %r holds no samples' % column)
    size = dtype.size
    if df.height == 0:
        return np.zeros((0, size))
    array = np.array(df[column].to_numpy(), dtype=np.float64).reshape(df.height, size)
    nulls = df[column].is_null().to_numpy()
    array[nulls] = 0.0
    return array


def sum_samples(df: pl.DataFrame, keys: Sequence[str], column: str) -> pl.DataFrame:
    """Sum the sample vectors of ``column`` over the rows of each group of ``keys``, as ``group_by().sum()`` would."""
    keys = list(keys)
    size = df.schema[column]
    assert isinstance(size, pl.Array)
    ordered = df.sort(keys, nulls_last=True, maintain_order=True)
    if ordered.height == 0:
        return ordered.select([*keys, column])
    starts = ordered.with_row_index('_row').group_by(keys, maintain_order=True).agg(pl.col('_row').first()).sort('_row')
    sums = np.add.reduceat(samples_of(ordered, column), starts['_row'].to_numpy().astype(np.int64), axis=0)
    return with_samples(starts.drop('_row'), column, sums)


DEFAULT_QUANTILES: tuple[float, ...] = (0.05, 0.5, 0.95)


def summary_columns(column: str, quantiles: Sequence[float] = DEFAULT_QUANTILES) -> list[str]:
    """Return the names `summarise` gives the statistics of ``column``: mean, standard deviation, then each quantile."""
    return [f'{column}_mean', f'{column}_sd', *(f'{column}_q{round(q * 100):02d}' for q in quantiles)]


def summarise[F: pl.DataFrame](df: F, column: str, quantiles: Sequence[float] = DEFAULT_QUANTILES) -> F:
    """
    Replace ``column`` by its mean, standard deviation and ``quantiles`` over the samples (`summary_columns`).

    A plain value is the same in every sample, so it is its own mean and quantiles, with no
    spread. A sample in which the value is missing is left out of that value's statistics, and
    a value missing in every sample has none. The standard deviation is the sample one
    (``ddof=1``). Each statistic keeps the column's unit.
    """
    names = summary_columns(column, quantiles)
    if isinstance(df.schema[column], pl.Array):
        values, nulls = samples_with_nulls(df, column)
        masked = np.where(nulls, np.nan, values)
        present = (~nulls).sum(axis=1)
        some = present > 0
        stats: list[Samples] = [np.full(df.height, np.nan) for _ in names]
        if some.any():
            rows = masked[some]
            stats[0][some] = np.nanmean(rows, axis=1)
            spread = np.zeros(int(some.sum()))
            several = present[some] > 1
            if several.any():
                spread[several] = np.nanstd(rows[several], axis=1, ddof=1)
            stats[1][some] = spread
            for i, q in enumerate(quantiles):
                stats[2 + i][some] = np.nanquantile(rows, q, axis=1)
        exprs = [pl.lit(pl.Series(name, stat)).fill_nan(None).alias(name) for name, stat in zip(names, stats, strict=True)]
    else:
        value = pl.col(column).cast(pl.Float64)
        spread_expr = pl.when(value.is_not_null()).then(pl.lit(0.0))
        exprs = [value.alias(names[0]), spread_expr.alias(names[1]), *(value.alias(name) for name in names[2:])]
    out = df.with_columns(exprs).drop(column)
    if isinstance(df, ppl.PathsDataFrame):
        unit = df.get_unit(column)
        meta = df.get_meta()
        meta.units.pop(column, None)
        meta.units.update(dict.fromkeys(names, unit))
        return cast('F', ppl.to_ppdf(pl.DataFrame(out), meta=meta))
    return cast('F', out)


def sample_columns(df: pl.DataFrame) -> list[str]:
    """Return the columns of ``df`` that hold sample vectors."""
    return [column for column, dtype in df.schema.items() if isinstance(dtype, pl.Array)]


def slice_samples(df: ppl.PathsDataFrame, index: int) -> ppl.PathsDataFrame:
    """Return ``df`` with each sample vector replaced by its element ``index``: the frame of one sample."""
    columns = sample_columns(df)
    if not columns:
        return df
    meta = df.get_meta()
    return ppl.to_ppdf(df.with_columns([sample_element(column, index).alias(column) for column in columns]), meta)


def stack_samples(frames: Sequence[ppl.PathsDataFrame]) -> ppl.PathsDataFrame:
    """
    Combine one frame per sample into one frame whose float values are sample vectors.

    The frames must have the same columns and primary keys. A row missing from some samples
    gets null there; a row whose value is null in every sample is null. Other columns (the
    forecast flag, qualifiers) must agree between samples, and are taken from the first
    sample that has the row.
    """
    if not frames:
        raise ValueError('No samples to stack')
    meta = frames[0].get_meta()
    keys = list(meta.primary_keys)
    size = len(frames)
    values = [column for column, dtype in frames[0].schema.items() if column not in keys and dtype.is_float()]
    others = [column for column in frames[0].columns if column not in keys and column not in values]
    sample = '_sample'
    combined = pl.concat(
        [pl.DataFrame(frame).with_columns(pl.lit(i, dtype=pl.Int64).alias(sample)) for i, frame in enumerate(frames)],
        how='vertical',
    )
    rows = combined.group_by(keys, maintain_order=True).agg([pl.col(column).sort_by(sample).first() for column in others])
    for column in values:
        wide = combined.pivot(on=sample, index=keys, values=column, aggregate_function=None)
        names = [str(i) for i in range(size)]
        wide = wide.with_columns([pl.lit(None, dtype=pl.Float64).alias(name) for name in names if name not in wide.columns])
        array = wide.select(
            *keys,
            pl
            .when(pl.all_horizontal([pl.col(name).is_null() for name in names]))
            .then(None)
            .otherwise(pl.concat_arr([pl.col(name).cast(pl.Float64) for name in names]))
            .alias(column),
        )
        rows = rows.join(array, on=keys, how='left', nulls_equal=True)
    return ppl.to_ppdf(rows.select(frames[0].columns), meta)


def map_samples(df: ppl.PathsDataFrame, operation: Callable[[ppl.PathsDataFrame], ppl.PathsDataFrame]) -> ppl.PathsDataFrame:
    """
    Apply ``operation`` to each sample of ``df`` on its own and stack the results.

    For a frame operation not shown to handle sample vectors: always right, and as slow as a
    loop. A frame without sample vectors is passed to ``operation`` as it is.
    """
    columns = sample_columns(df)
    if not columns:
        return operation(df)
    dtype = df.schema[columns[0]]
    assert isinstance(dtype, pl.Array)
    return stack_samples([operation(slice_samples(df, index)) for index in range(dtype.size)])


def unstack_samples(df: ppl.PathsDataFrame, sample_column: str) -> ppl.PathsDataFrame:
    """Return the long frame of ``df``: one row per sample, numbered in ``sample_column``, as the reference loop gives."""
    columns = sample_columns(df)
    meta = df.get_meta()
    first = df.schema[columns[0]] if columns else None
    size = first.size if isinstance(first, pl.Array) else 1
    frames = [slice_samples(df, i).with_columns(pl.lit(i, dtype=pl.Int64).alias(sample_column)) for i in range(size)]
    meta.primary_keys = [*meta.primary_keys, sample_column]
    return ppl.to_ppdf(pl.concat([pl.DataFrame(frame) for frame in frames], how='vertical'), meta)


def constant(value: float, dtype: pl.DataType) -> pl.Expr:
    """Return ``value`` as a literal of ``dtype``: the same value in every sample when ``dtype`` holds sample vectors."""
    if isinstance(dtype, pl.Array):
        return pl.lit(pl.Series([[value] * dtype.size], dtype=dtype))
    return pl.lit(value).cast(dtype)


def fill_null(df: pl.DataFrame, column: str, value: float) -> pl.Expr:
    """
    Return ``pl.col(column).fill_null(value)``, filling each null sample too when the column holds sample vectors.

    Polars refuses a scalar fill for an ``Array`` column.
    """
    dtype = df.schema[column]
    if not isinstance(dtype, pl.Array):
        return pl.col(column).fill_null(value)
    filled = pl.col(column).arr.eval(pl.element().fill_null(value))
    return filled.fill_null(constant(value, dtype))


def has_nan(df: pl.DataFrame, column: str) -> bool:
    """Return whether some value of ``column``, in some sample if it holds sample vectors, is NaN."""
    dtype = df.schema[column]
    if isinstance(dtype, pl.Array):
        return bool(df.select(pl.col(column).arr.eval(pl.element().is_nan()).arr.any().any()).item())
    if not dtype.is_float():
        return False
    return bool(df.select(pl.col(column).is_nan().any()).item())


def has_null_samples(df: pl.DataFrame, column: str) -> bool:
    """Return whether some vector of ``column`` is null in some samples but not all (a row some samples lack)."""
    if not isinstance(df.schema[column], pl.Array):
        return False
    element_nulls = pl.col(column).arr.eval(pl.element().is_null())
    return bool(df.select((element_nulls.arr.any() & ~element_nulls.arr.all()).any()).item())


def as_samples(df: pl.DataFrame, column: str, size: int) -> pl.Expr:
    """Return ``column`` as sample vectors of ``size``, repeating a plain value in every sample; a null stays a null row."""
    if isinstance(df.schema[column], pl.Array):
        return pl.col(column)
    value = pl.col(column).cast(pl.Float64)
    return pl.when(value.is_not_null()).then(value.repeat_by(size).list.to_array(size))


def coalesce_samples(df: pl.DataFrame, left: str, right: str) -> pl.Series:
    """
    Return ``pl.coalesce(left, right)`` computed for each sample: ``left`` where it has a value, else ``right``.

    Either column may hold plain values. Without null samples a whole row is chosen at once;
    otherwise the vectors are taken apart and chosen element by element.
    """
    dtype = next(df.schema[column] for column in (left, right) if isinstance(df.schema[column], pl.Array))
    assert isinstance(dtype, pl.Array)
    size = dtype.size
    sides = df.select(as_samples(df, left, size).alias('_left'), as_samples(df, right, size).alias('_right'))
    if not (has_null_samples(sides, '_left') or has_null_samples(sides, '_right')):
        return sides.select(pl.coalesce('_left', '_right'))['_left'].alias(left)
    empty = pl.lit(pl.Series([[None] * size], dtype=dtype))
    chosen = (
        sides
        .with_row_index('_row')
        .with_columns(pl.col('_left').fill_null(empty), pl.col('_right').fill_null(empty))
        .explode(['_left', '_right'])
        .group_by('_row', maintain_order=True)
        .agg(pl.coalesce('_left', '_right').alias('_value'))
    )
    value = pl.col('_value')
    vectors = chosen.select(
        pl.when(value.list.eval(pl.element().is_not_null()).list.any()).then(value.list.to_array(size)).alias(left)
    )
    return vectors[left]


def forward_fill(
    df: pl.DataFrame, column: str, over: Sequence[str], strategy: Literal['forward', 'backward'] = 'forward'
) -> pl.Expr:
    """
    Return ``pl.col(column).fill_null(strategy=strategy)`` (within groups of ``over``), per sample for sample vectors.

    Polars fills only whole null rows of an ``Array`` column. A vector null in some samples
    only (a row some samples lack) is filled element by element, as each sample on its own
    would be.
    """
    dtype = df.schema[column]
    if isinstance(dtype, pl.Array) and has_null_samples(df, column):
        parts = [sample_element(column, i).fill_null(strategy=strategy) for i in range(dtype.size)]
        if over:
            parts = [part.over(list(over)) for part in parts]
        return pl.when(pl.all_horizontal([part.is_null() for part in parts])).then(None).otherwise(pl.concat_arr(parts))
    expr = pl.col(column).fill_null(strategy=strategy)
    return expr.over(list(over)) if over else expr


def interpolate_then_backfill(df: pl.DataFrame, column: str) -> pl.Series:
    """Return ``pl.col(column).interpolate().fill_null(strategy='backward')`` computed for each sample."""
    interpolated = pl.DataFrame([interpolate_samples(df, column)])
    return interpolated.select(forward_fill(interpolated, column, [], strategy='backward').alias(column))[column]


def zero_filled_samples(df: pl.DataFrame, column: str) -> Samples:
    """Return the (rows, N) array of ``column`` with every null, of a row or of one sample, as zero."""
    dtype = df.schema[column]
    if not isinstance(dtype, pl.Array):
        raise TypeError('Column %r holds no samples' % column)
    if df.height == 0:
        return np.zeros((0, dtype.size))
    filled = df[column].arr.eval(pl.element().fill_null(0.0)).fill_null(pl.Series([[0.0] * dtype.size], dtype=dtype))
    return np.array(filled.to_numpy(), dtype=np.float64).reshape(df.height, dtype.size)


def samples_with_nulls(df: pl.DataFrame, column: str) -> tuple[Samples, npt.NDArray[np.bool_]]:
    """Return the (rows, N) values of ``column`` and where they are null, whether a whole row or one sample."""
    dtype = df.schema[column]
    if not isinstance(dtype, pl.Array):
        raise TypeError('Column %r holds no samples' % column)
    if df.height == 0:
        return np.zeros((0, dtype.size)), np.zeros((0, dtype.size), dtype=np.bool_)
    all_null = pl.lit(pl.Series([[True] * dtype.size], dtype=pl.Array(pl.Boolean, dtype.size)))
    nulls = df.select(pl.col(column).arr.eval(pl.element().is_null()).fill_null(all_null))[column]
    mask = np.array(nulls.to_numpy(), dtype=np.bool_).reshape(df.height, dtype.size)
    return zero_filled_samples(df, column), mask


def series_of_samples(name: str, values: Samples, nulls: npt.NDArray[np.bool_]) -> pl.Series:
    """Return ``values`` as a sample vector column, null where ``nulls`` says, and a null row where every sample is null."""
    rows, size = values.shape
    flat = pl.Series(name, values.ravel(), dtype=pl.Float64)
    missing = np.flatnonzero(nulls.ravel())
    if len(missing):
        flat = flat.scatter(missing, None)
    vectors = flat.reshape((rows, size)) if rows else pl.Series(name, [], dtype=pl.Array(pl.Float64, size))
    empty_rows = nulls.all(axis=1) if rows else np.zeros(0, dtype=np.bool_)
    if empty_rows.any():
        vectors = pl.select(pl.when(pl.lit(pl.Series(empty_rows))).then(None).otherwise(pl.lit(vectors))).to_series()
    return vectors.alias(name)


def interpolate_samples(df: pl.DataFrame, column: str) -> pl.Series:
    """
    Return ``pl.col(column).interpolate()`` computed for each sample: interior nulls filled linearly by position.

    Leading and trailing nulls stay null, and each sample is interpolated on its own, so a
    value null in one sample is filled from that sample's neighbours.
    """
    values, nulls = samples_with_nulls(df, column)
    rows = values.shape[0]
    if rows == 0 or not nulls.any():
        return df[column]
    position = np.arange(rows)[:, None]
    previous = np.maximum.accumulate(np.where(nulls, -1, position), axis=0)
    following = np.minimum.accumulate(np.where(nulls, rows, position)[::-1], axis=0)[::-1]
    interior = nulls & (previous >= 0) & (following < rows)
    low = np.clip(previous, 0, rows - 1)
    high = np.clip(following, 0, rows - 1)
    samples = np.arange(values.shape[1])[None, :]
    span = np.where(interior, high - low, 1)
    weight = np.where(interior, (position - low) / span, 0.0)
    filled = values[low, samples] + weight * (values[high, samples] - values[low, samples])
    out = np.where(interior, filled, values)
    return series_of_samples(column, out, nulls & ~interior)


def sum_sample_groups(df: pl.DataFrame, keys: Sequence[str], columns: Sequence[str]) -> pl.DataFrame:
    """
    Sum the sample vectors of ``columns`` over the rows of each group of ``keys``, as ``group_by().agg(pl.sum(...))`` would.

    A null, whether a whole row or one sample of it, counts as zero, as a missing row does in a
    sample computed on its own, and a group's sum is never null. Groups come in order of first
    appearance.
    """
    keys = list(keys)
    groups = df.with_row_index('_row').group_by(keys, maintain_order=True).agg(pl.col('_row'))
    rows = groups['_row']
    order = rows.explode().to_numpy().astype(np.int64)
    lengths = rows.list.len().to_numpy()
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64) if len(lengths) else np.zeros(0, np.int64)
    out = groups.drop('_row')
    for column in columns:
        array = zero_filled_samples(df, column)
        size = array.shape[1]
        sums = np.add.reduceat(array[order], starts, axis=0) if len(starts) else np.zeros((0, size))
        out = out.with_columns(pl.Series(column, sums, dtype=pl.Array(pl.Float64, size)))
    return out
