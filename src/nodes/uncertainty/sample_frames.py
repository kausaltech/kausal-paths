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
