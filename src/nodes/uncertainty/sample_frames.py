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

from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from common import polars as ppl

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .distributions import Samples


def sample_dtype(size: int) -> pl.Array:
    return pl.Array(pl.Float64, size)


def with_samples(df: pl.DataFrame, column: str, samples: Samples) -> pl.DataFrame:
    """Put a (rows, N) array into ``column`` as one vector per row."""
    if samples.ndim != 2 or samples.shape[0] != df.height:
        raise ValueError('Samples must have one row per frame row')
    return df.with_columns(pl.Series(column, samples, dtype=sample_dtype(samples.shape[1])))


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


def summarise(df: pl.DataFrame, column: str, quantiles: Sequence[float] = (0.05, 0.5, 0.95)) -> pl.DataFrame:
    """Replace the sample vectors by their mean and the given quantiles, in columns ``<column>_mean``, ``<column>_q05`` ..."""
    array = samples_of(df, column)
    summary: dict[str, Samples] = {f'{column}_mean': array.mean(axis=1)}
    for q in quantiles:
        summary[f'{column}_q{round(q * 100):02d}'] = np.quantile(array, q, axis=1)
    return df.drop(column).with_columns([pl.Series(name, values) for name, values in summary.items()])


def sample_columns(df: pl.DataFrame) -> list[str]:
    """Return the columns of ``df`` that hold sample vectors."""
    return [column for column, dtype in df.schema.items() if isinstance(dtype, pl.Array)]


def slice_samples(df: ppl.PathsDataFrame, index: int) -> ppl.PathsDataFrame:
    """Return ``df`` with each sample vector replaced by its element ``index``: the frame of one sample."""
    columns = sample_columns(df)
    if not columns:
        return df
    meta = df.get_meta()
    return ppl.to_ppdf(df.with_columns([pl.col(column).arr.get(index, null_on_oob=False) for column in columns]), meta)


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


def unstack_samples(df: ppl.PathsDataFrame, sample_column: str) -> ppl.PathsDataFrame:
    """Return the long frame of ``df``: one row per sample, numbered in ``sample_column``, as the reference loop gives."""
    columns = sample_columns(df)
    meta = df.get_meta()
    first = df.schema[columns[0]] if columns else None
    size = first.size if isinstance(first, pl.Array) else 1
    frames = [slice_samples(df, i).with_columns(pl.lit(i, dtype=pl.Int64).alias(sample_column)) for i in range(size)]
    meta.primary_keys = [*meta.primary_keys, sample_column]
    return ppl.to_ppdf(pl.concat([pl.DataFrame(frame) for frame in frames], how='vertical'), meta)


def fill_null(df: pl.DataFrame, column: str, value: float) -> pl.Expr:
    """
    Return ``pl.col(column).fill_null(value)``, filling each null sample too when the column holds sample vectors.

    Polars refuses a scalar fill for an ``Array`` column.
    """
    dtype = df.schema[column]
    if not isinstance(dtype, pl.Array):
        return pl.col(column).fill_null(value)
    filled = pl.col(column).arr.eval(pl.element().fill_null(value))
    return filled.fill_null(pl.lit(pl.Series([[value] * dtype.size], dtype=dtype)))


def forward_fill(df: pl.DataFrame, column: str, over: Sequence[str]) -> pl.Expr:
    """
    Return ``pl.col(column).fill_null(strategy='forward')`` (within groups of ``over``), per sample for sample vectors.

    Polars fills only whole null rows of an ``Array`` column. A vector null in some samples
    only (a row some samples lack) is filled element by element, as each sample on its own
    would be.
    """
    dtype = df.schema[column]
    if isinstance(dtype, pl.Array) and df.select(pl.col(column).arr.eval(pl.element().is_null()).arr.any().any()).item():
        parts = [pl.col(column).arr.get(i).fill_null(strategy='forward') for i in range(dtype.size)]
        if over:
            parts = [part.over(list(over)) for part in parts]
        return pl.when(pl.all_horizontal([part.is_null() for part in parts])).then(None).otherwise(pl.concat_arr(parts))
    expr = pl.col(column).fill_null(strategy='forward')
    return expr.over(list(over)) if over else expr


def zero_filled_samples(df: pl.DataFrame, column: str) -> Samples:
    """Return the (rows, N) array of ``column`` with every null, of a row or of one sample, as zero."""
    dtype = df.schema[column]
    if not isinstance(dtype, pl.Array):
        raise TypeError('Column %r holds no samples' % column)
    if df.height == 0:
        return np.zeros((0, dtype.size))
    filled = df[column].arr.eval(pl.element().fill_null(0.0)).fill_null(pl.Series([[0.0] * dtype.size], dtype=dtype))
    return np.array(filled.to_numpy(), dtype=np.float64).reshape(df.height, dtype.size)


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
