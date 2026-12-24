"""
Distributions in a DVC dataset: the ``<metric>__dist`` companion columns.

A DVC parquet carries a cell's uncertainty in a string column beside its metric, named
``<metric>__dist``, holding one of the forms the database stores in `DataPointDistribution`
(`nodes.uncertainty.variables.DataPointUncertaintyAdapter`) as JSON: a distribution of the
cell's own, such as ``{"kind": "lognormal_range", "low": 0.8, "high": 1.2}``, or a reference to
a shared uncertain variable of the reading instance, ``{"kind": "variable", "variable":
"fuel_factor"}``. A null is a certain cell. A metric with a companion column is uncertain, and
its column is sampled in a Monte Carlo run whether or not any of its cells has a distribution,
as a metric declared uncertain is on the database side. See
`docs/plans/monte-carlo-uncertainty.md` §11, B1.

The metric's own value is the cell's expectation, as on the database side: for a distribution
of the cell's own the value may be left empty, and is then filled with the expectation; a value
that is given must agree with it. For a reference, the value is the one the variable multiplies.

A distribution of the cell's own is sampled as a variable named by the DVC dataset, the metric
and the cell's index values (`cell_variable_id`), so every binding of the dataset and every
scenario reads the same draws. A database dataset names the variable by its data point's uuid
instead, so a dataset imported with `load_dvc_dataset` samples its cells afresh, as a copy does.
"""

import math
from typing import TYPE_CHECKING

from pydantic import ValidationError

import polars as pl

from common import polars as ppl
from nodes.uncertainty.cells import UncertainCell, draw_cells, sampled_column
from nodes.uncertainty.variables import DataPointUncertainty, DataPointUncertaintyAdapter, VariableReference

if TYPE_CHECKING:
    from collections.abc import Mapping

    from nodes.uncertainty.sampling import SampleDesign
    from nodes.uncertainty.variables import UncertainVariableSpec


DISTRIBUTION_SUFFIX = '__dist'

EXPECTATION_TOLERANCE = 1e-6
"""How far, relatively, a given value may be from its distribution's expectation; a producer may compute it differently."""


class DVCDistributionError(ValueError):
    """A companion column, or a value beside it, that cannot be read."""


type RowUncertainties = dict[str, list[DataPointUncertainty | None]]
"""Each uncertain metric's uncertainty per row of the frame, None for a certain cell."""


def distribution_column(metric: str) -> str:
    return f'{metric}{DISTRIBUTION_SUFFIX}'


def distributed_metric(column: str) -> str | None:
    """Return the metric a companion column belongs to, or None for any other column."""
    if not column.endswith(DISTRIBUTION_SUFFIX) or column == DISTRIBUTION_SUFFIX:
        return None
    return column.removesuffix(DISTRIBUTION_SUFFIX)


def distribution_columns(columns: list[str], metrics: list[str], dataset_id: str) -> dict[str, str]:
    """Return each metric's companion column; a companion column of no metric is an error."""
    found: dict[str, str] = {}
    for column in columns:
        metric = distributed_metric(column)
        if metric is None:
            continue
        if metric not in metrics:
            raise DVCDistributionError(f'DVC dataset {dataset_id}: column {column} belongs to no metric (no unit for {metric})')
        found[metric] = column
    return found


def drop_distribution_columns(df: ppl.PathsDataFrame) -> ppl.PathsDataFrame:
    """Drop the companion columns, leaving the frame a dataset without distributions would have."""
    columns = [column for column in df.columns if distributed_metric(column) is not None]
    return df.drop(columns) if columns else df


def cell_variable_id(dataset_id: str, metric: str, keys: Mapping[str, object]) -> str:
    """Name the variable a cell's own distribution is sampled as: the dataset, the metric and the cell's index values."""
    cell = '|'.join(f'{key}={keys[key]}' for key in sorted(keys))
    return f'dvc:{dataset_id}:{metric}:{cell}'


def _row_label(row: dict[str, object], keys: list[str]) -> str:
    return ', '.join(f'{key}={row[key]}' for key in keys) or 'an unindexed row'


def _parse(df: ppl.PathsDataFrame, dataset_id: str) -> RowUncertainties:
    """Return each uncertain metric's uncertainty per row, checking each value against its expectation."""
    columns = distribution_columns(list(df.columns), df.metric_cols, dataset_id)
    keys = list(df.primary_keys)
    parsed: RowUncertainties = {}
    for metric, column in columns.items():
        texts = df[column].cast(pl.String).to_list()
        values = df[metric].cast(pl.Float64).to_list()
        cells: list[DataPointUncertainty | None] = []
        for index, (text, value) in enumerate(zip(texts, values, strict=True)):
            if text is None or not text.strip():
                cells.append(None)
                continue
            where = f'DVC dataset {dataset_id}, metric {metric}, {_row_label(df.row(index, named=True), keys)}'
            try:
                uncertainty = DataPointUncertaintyAdapter.validate_json(text)
            except ValidationError as error:
                raise DVCDistributionError(f'{where}: {column} is not a distribution: {error}') from error
            if not isinstance(uncertainty, VariableReference) and value is not None:
                expectation = uncertainty.expectation
                if not math.isclose(value, expectation, rel_tol=EXPECTATION_TOLERANCE, abs_tol=1e-12):
                    raise DVCDistributionError(
                        f'{where}: the value {value} is not the expectation {expectation} of its distribution; '
                        'leave the value empty or give the expectation'
                    )
            cells.append(uncertainty)
        parsed[metric] = cells
    return parsed


def _with_own_expectations(df: ppl.PathsDataFrame, parsed: RowUncertainties) -> ppl.PathsDataFrame:
    """Fill each value left empty beside a distribution of its own with the expectation."""
    replacements = []
    for metric, cells in parsed.items():
        expectations = [None if cell is None or isinstance(cell, VariableReference) else cell.expectation for cell in cells]
        if all(expectation is None for expectation in expectations):
            continue
        filled = pl.Series(metric, expectations, dtype=pl.Float64)
        replacements.append(pl.col(metric).cast(pl.Float64).fill_null(filled).alias(metric))
    if not replacements:
        return df
    meta = df.get_meta()
    return ppl.to_ppdf(df.with_columns(replacements), meta)


def uncertain_metrics(columns: list[str], metrics: list[str], dataset_id: str) -> frozenset[str]:
    """Return the metrics that have a companion column, which are sampled in a Monte Carlo run."""
    return frozenset(distribution_columns(columns, metrics, dataset_id))


def read_distributions(df: ppl.PathsDataFrame, dataset_id: str) -> tuple[ppl.PathsDataFrame, RowUncertainties]:
    """
    Return the frame with each empty value beside a distribution filled with its expectation, and the uncertainties per row.

    The companion columns stay, so that the rows can still be reordered with them. A value that
    disagrees with its distribution's expectation, or a cell that cannot be read, is an error.
    """
    parsed = _parse(df, dataset_id)
    return _with_own_expectations(df, parsed), parsed


def with_expectations(df: ppl.PathsDataFrame, dataset_id: str) -> ppl.PathsDataFrame:
    """Return the frame the deterministic model reads: each value its expectation, the companion columns dropped."""
    if not any(distributed_metric(column) is not None for column in df.columns):
        return df
    df = _with_own_expectations(df, _parse(df, dataset_id))
    return drop_distribution_columns(df)


def to_sample_frame(
    df: ppl.PathsDataFrame,
    dataset_id: str,
    design: SampleDesign,
    variables: Mapping[str, UncertainVariableSpec],
) -> ppl.PathsDataFrame:
    """
    Return the frame with each uncertain metric's samples, as `DatasetSnapshot.to_sample_frame` gives a database dataset's.

    ``variables`` are the reading instance's shared variables by identifier. The companion
    columns are dropped. A cell's own distribution needs index columns to name it by, so a
    dataset without them cannot carry one, and two rows giving a distribution for one cell are
    an error.
    """
    parsed = _parse(df, dataset_id)
    if not parsed:
        return df
    df = _with_own_expectations(df, parsed)
    keys = list(df.primary_keys)
    cells: dict[tuple[str, int], UncertainCell] = {}
    seen: dict[str, int] = {}
    for metric, uncertainties in parsed.items():
        for index, uncertainty in enumerate(uncertainties):
            if uncertainty is None:
                continue
            row = df.row(index, named=True)
            if not keys:
                raise DVCDistributionError(
                    f'DVC dataset {dataset_id} has no index columns, so its cells cannot have distributions'
                )
            variable_id = cell_variable_id(dataset_id, metric, {key: row[key] for key in keys})
            if variable_id in seen:
                where = f'DVC dataset {dataset_id}, metric {metric}, {_row_label(row, keys)}'
                raise DVCDistributionError(f'{where}: two rows give a distribution for one cell')
            seen[variable_id] = index
            cells[metric, index] = UncertainCell(variable_id, uncertainty)
    draws = draw_cells(
        cells,
        design,
        variables,
        lambda key: f'DVC dataset {dataset_id}, metric {key[0]}, {_row_label(df.row(key[1], named=True), keys)}',
    )
    replacements = [
        sampled_column(df[metric], [draws.get((metric, index)) for index in range(df.height)], design.size) for metric in parsed
    ]
    meta = df.get_meta()
    return drop_distribution_columns(ppl.to_ppdf(df.with_columns(replacements), meta))
