"""
Apply a port binding's transformations.

Transformations adapt a source to what a port expects: they select, filter,
reshape and relabel. They never compute the node's output — that is the node's
own pipeline (``nodes.pipeline``), which is why these are transformations and
not operations. Note that adapting is not always shape-only: flattening sums
over a dimension and unit coercion rescales values.

One literal pass, in the order stored. The list is the complete recipe — the
stages that used to be hardcoded around the filters are transformations too
(see the legacy markers in ``nodes.defs.transform_def``), so nothing implicit
happens between them.

Deliberately decoupled from ``Dataset``: it takes a frame, the transformations
and a small environment. That is what lets edge bindings run the same list
later, and what will make the ``MetricDataFrame`` migration a change of the
transformation bodies rather than a redesign.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NoReturn

import polars as pl
from loguru import logger

from common import polars as ppl, qualifiers
from nodes.constants import FORECAST_COLUMN, VALUE_COLUMN, YEAR_COLUMN
from nodes.defs.transform_def import (
    AssignCategoryTransformation,
    AssignDimensionOp,
    BackfillOp,
    DropNullsOp,
    EnsureUnitOp,
    ExtendFutureOp,
    ExtendHistoryOp,
    ExtendOp,
    FilterColumnOp,
    FilterDimensionOp,
    FilterTemporalOp,
    FlattenTransformation,
    IndexTemporalOp,
    InterpolateOp,
    RemapLegacyYearsOp,
    RenameColumnOp,
    RenameItemOp,
    SelectCategoriesTransformation,
    SelectMetricOp,
    SetForecastFromOp,
    TagOperationOp,
)
from nodes.uncertainty import sample_frames

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pydantic import JsonValue

    from datasets.runtime import Dataset
    from nodes.context import Context
    from nodes.defs.transform_def import PortTransformOp
    from nodes.node import Node


# How close a column value must be to a number parameter for `filter_column` to keep the row.
NUMERIC_FILTER_TOLERANCE = 1e-9


class PipelineError(Exception):
    """A transform operation could not be applied."""


@dataclass(frozen=True)
class QualifierSource:
    """
    Where a dataset's values get their qualifiers when a binding selects them (see `common.qualifiers`).

    ``quality_columns`` maps a metric column to the column holding its grades as scores -- the
    ``quality_of`` projection of the data points' evidence. ``default_quality`` is the score of the
    dataset's declared default grade, for values that have no grade of their own.
    """

    catalog: qualifiers.QualifierCatalog = qualifiers.BUILTIN_QUALIFIERS
    quality_columns: dict[str, str] = field(default_factory=dict)
    default_quality: float | None = None
    quality_identifier: str | None = None

    def covers(self, column: str) -> bool:
        return True

    def hash_data(self) -> dict[str, JsonValue]:
        return {
            'version': qualifiers.QUALIFIER_VERSION,
            'catalog': self.catalog.hash_data(),
            'quality_columns': dict(sorted(self.quality_columns.items())),
            'default_quality': self.default_quality,
            'quality_identifier': self.quality_identifier,
        }

    def qualifier_expr(self, frame: ppl.PathsDataFrame, column: str) -> pl.Expr:
        value = pl.col(column)
        existing = qualifiers.qualifier_column(column)
        assessments = {}
        for definition in self.catalog.assessments:
            assessment = (
                pl.col(existing).struct.field(definition.identifier)
                if existing in frame.columns
                else pl.lit(None, dtype=qualifiers.COVERED_SCORE_DTYPE)
            )
            if definition.identifier == self.quality_identifier:
                score = pl.lit(None, dtype=pl.Float64) if column in self.quality_columns else None
                quality_col = self.quality_columns.get(column)
                if quality_col is not None and quality_col in frame.columns and existing not in frame.columns:
                    score = pl.col(quality_col)
                if self.default_quality is not None:
                    default = pl.lit(self.default_quality, dtype=pl.Float64)
                    score = default if score is None else pl.coalesce(score, default)
                if score is not None:
                    score = pl.when(value.is_not_null()).then(score).otherwise(pl.lit(None, dtype=pl.Float64))
                    fallback = qualifiers.covered_score(score, score.is_not_null().cast(pl.Float64))
                    assessment = pl.coalesce(assessment, fallback)
            assessments[definition.identifier] = assessment
        result = qualifiers.make(
            catalog=self.catalog,
            assessments=assessments,
            reported=value.is_not_null(),
            reporting=pl.col(existing).struct.field(qualifiers.REPORTED) if existing in frame.columns else None,
        )
        if existing in frame.columns:
            for definition in self.catalog.definitions:
                if definition.propagation == qualifiers.Propagation.SOURCES:
                    result = result.struct.with_fields(
                        pl.col(existing).struct.field(definition.identifier).alias(definition.identifier)
                    )
        return result


@dataclass
class PipelineEnv:
    """
    What the transformations need besides the frame.

    ``metric_column`` is what ``select_metric`` resolves to: the binding names
    the metric, the op only says where the selection happens.

    ``dataset`` is optional and only used by the legacy stage markers — for
    tag-operation identity, and to raise ``DatasetError`` instead of a bare
    ``PipelineError`` where callers already handle it.

    ``node`` marks an edge binding: it is the *source* node whose output the
    pipeline reshapes. Errors then raise ``NodeError`` against it, and the
    dimension ops follow the legacy edge semantics (no NaN pruning before a
    flatten-sum, and tolerance for a dimension the node declares but that was
    dropped from the frame as all-null).
    """

    context: Context
    dataset: Dataset | None = None
    metric_column: str | None = None
    node: Node | None = None

    @property
    def source_id(self) -> str:
        if self.dataset is not None:
            return self.dataset.id
        if self.node is not None:
            return self.node.id
        return '<unknown>'

    def error(self, msg: str) -> Exception:
        """Build the failure for this source, so callers can ``raise`` it."""
        from nodes.exceptions import DatasetError, NodeError

        if self.dataset is not None:
            return DatasetError(self.dataset, msg)
        if self.node is not None:
            return NodeError(self.node, msg)
        return PipelineError(msg)

    def fail(self, msg: str) -> NoReturn:
        raise self.error(msg)


def apply_port_transformations(
    df: ppl.PathsDataFrame,
    transformations: Sequence[PortTransformOp],
    env: PipelineEnv,
) -> ppl.PathsDataFrame:
    """Run the transformations against the frame, in order."""
    for op in transformations:
        df = apply_operation(df, op, env)
    return df


_VECTOR_KINDS: frozenset[str] = frozenset({
    'assign_dimension',
    'drop_nulls',
    'ensure_unit',
    # `extend_last_historical_value_pl` fills each sample on its own (`sample_frames.forward_fill`).
    'extend',
    'filter_column',
    'filter_dimension',
    'filter_temporal',
    'index_temporal',
    'interpolate',
    'remap_legacy_years',
    'rename_column',
    'rename_item',
    'select_metric',
    'set_forecast_from',
    # A frame operation is applied to each sample on its own where it needs to be (`PathsExt.get_operation`).
    'tag_operation',
})
"""
Transformations shown to give the right result on sample vectors (`nodes.uncertainty.sample_frames`).

Any other transformation is applied to each sample on its own when the frame holds sample vectors.
"""

_WHOLE_ROW_VECTOR_KINDS: frozenset[str] = frozenset({'extend_future'})
"""
Transformations that give the right result on sample vectors unless a vector is null in only some samples.

They decide by whether a value is null, which for a vector means null in every sample, so they
are applied to each sample on its own when a vector is null in some samples only.
"""


def _takes_vectors(df: ppl.PathsDataFrame, kind: str, columns: Sequence[str]) -> bool:
    if kind in _VECTOR_KINDS:
        return True
    if kind in _WHOLE_ROW_VECTOR_KINDS:
        return not any(sample_frames.has_null_samples(df, column) for column in columns)
    return False


def apply_operation(
    df: ppl.PathsDataFrame,
    op: PortTransformOp,
    env: PipelineEnv,
) -> ppl.PathsDataFrame:
    """Apply one transformation; to each sample on its own if it has not been shown to handle sample vectors."""
    columns = sample_frames.sample_columns(df)
    if columns and not _takes_vectors(df, op.kind, columns):
        return sample_frames.map_samples(df, lambda sample: _apply_operation(sample, op, env))
    return _apply_operation(df, op, env)


def _apply_operation(  # noqa: C901, PLR0911, PLR0912
    df: ppl.PathsDataFrame,
    op: PortTransformOp,
    env: PipelineEnv,
) -> ppl.PathsDataFrame:
    match op:
        case RenameColumnOp():
            return _rename_column(df, op, env)
        case SelectMetricOp():
            return _select_metric(df, env)
        case IndexTemporalOp():
            return _index_temporal(df)
        case RemapLegacyYearsOp():
            return _remap_legacy_years(df, env)
        case SetForecastFromOp():
            return _set_forecast_from(df, op)
        case FilterColumnOp():
            return _filter_column(df, op, env)
        case FilterDimensionOp():
            return _filter_dimension(df, op, env)
        case AssignDimensionOp():
            return _assign_dimension(df, op, env)
        case RenameItemOp():
            return _rename_item(df, op, env)
        case TagOperationOp():
            return _tag_operation(df, op, env)
        case FilterTemporalOp():
            return _filter_temporal(df, op)
        case DropNullsOp():
            return df.drop_nulls()
        case EnsureUnitOp():
            return _ensure_unit(df, op)
        case InterpolateOp():
            return qualifiers.carry_over(df, interpolate_years(df, env), fill='interpolate')
        case BackfillOp():
            return qualifiers.carry_over(df, backfill_leading_values(df), fill='backfill')
        case ExtendHistoryOp():
            return qualifiers.carry_over(df, extend_to_history(df, env), fill='backfill')
        case ExtendFutureOp():
            return qualifiers.carry_over(df, extend_into_forecast_years(df, env), fill='extend')
        case ExtendOp():
            return qualifiers.carry_over(df, extend_to_end_year(df, env), fill='extend')
        case SelectCategoriesTransformation() | AssignCategoryTransformation() | FlattenTransformation():
            # The legacy edge vocabulary. Edges still apply their own
            # transformations on the producing node, so nothing should reach
            # here; saying so beats silently passing the frame through.
            raise env.error(
                f'Transformation {op.kind!r} belongs to the edge vocabulary and is not executable on a dataset binding'
            )


def interpolate_years(df: ppl.PathsDataFrame, env: PipelineEnv) -> ppl.PathsDataFrame:
    """Materialize missing interior years and linearly fill each metric series."""
    if YEAR_COLUMN not in df.columns:
        env.fail(f"'{YEAR_COLUMN}' does not exist. Available columns: {', '.join(df.columns)}.")
    if df.is_empty():
        # Nothing to interpolate between, and no year to span. This is a real input, not a
        # broken one: a binding that selects a metric column drops its nulls, so a city
        # template whose cells are all still blank arrives here with no rows at all. The
        # asserts below read `None` from the empty year series and fail with a bare
        # AssertionError several frames away from the cause.
        return df
    years = df[YEAR_COLUMN].unique().sort()
    min_year = years.min()
    max_year = years.max()
    if not isinstance(min_year, int) or not isinstance(max_year, int):
        env.fail('Cannot interpolate a dataset without a non-empty integer year range')
    df = df.paths.to_wide()
    years_df = pl.DataFrame(data=range(min_year, max_year + 1), schema=[YEAR_COLUMN])
    meta = df.get_meta()
    zdf = years_df.join(df, on=YEAR_COLUMN, how='left').sort(YEAR_COLUMN)
    df = ppl.to_ppdf(zdf, meta=meta)
    cols = [
        pl.lit(sample_frames.interpolate_samples(df, col)).alias(col)
        if isinstance(df.schema[col], pl.Array)
        else pl.col(col).interpolate()
        for col in df.metric_cols
    ]
    if FORECAST_COLUMN in df.columns:
        cols.append(pl.col(FORECAST_COLUMN).fill_null(strategy='forward'))
    return df.with_columns(cols).paths.to_narrow()


def backfill_leading_values(df: ppl.PathsDataFrame) -> ppl.PathsDataFrame:
    """Fill existing leading null rows independently for each category combination."""
    dims = df.dim_ids
    df = df.sort(YEAR_COLUMN)
    exprs = []
    for col in df.metric_cols:
        expr = pl.col(col).fill_null(strategy='backward')
        exprs.append(expr.over(dims) if dims else expr)
    return df.with_columns(exprs)


def extend_to_history(df: ppl.PathsDataFrame, env: PipelineEnv) -> ppl.PathsDataFrame:
    """Carry each series' first value back to the minimum historical year."""
    from nodes.calc import extend_to_history_pl

    if FORECAST_COLUMN not in df.columns:
        df = df.with_columns(pl.lit(value=False).alias(FORECAST_COLUMN))
    return extend_to_history_pl(df, env.context.instance.minimum_historical_year)


def extend_to_end_year(df: ppl.PathsDataFrame, env: PipelineEnv) -> ppl.PathsDataFrame:
    """Carry the last historical value to the model end year."""
    from nodes.calc import extend_last_historical_value_pl

    if FORECAST_COLUMN not in df.columns:
        df = df.with_columns(pl.lit(value=False).alias(FORECAST_COLUMN))
    if df.is_empty():
        return df
    return extend_last_historical_value_pl(df, env.context.instance.model_end_year)


def _reported_rows(df: ppl.PathsDataFrame) -> pl.Expr | None:
    """Whether a row holds a reported value in some metric, or None when the frame does not record it."""
    flags = []
    for metric in df.metric_cols:
        qual = qualifiers.qualifier_column(metric)
        if qual not in df.columns:
            continue
        dtype = df.schema[qual]
        if not isinstance(dtype, pl.Struct) or qualifiers.REPORTED not in {field.name for field in dtype.fields}:
            continue
        reported = pl.col(qual).struct.field(qualifiers.REPORTED).struct.field(qualifiers.ANY)
        flags.append(pl.col(metric).is_not_null() & reported.fill_null(value=False))
    if not flags:
        return None
    return pl.any_horizontal(flags)


def extend_into_forecast_years(df: ppl.PathsDataFrame, env: PipelineEnv) -> ppl.PathsDataFrame:
    """
    Carry each series' last value into the years after the last historical year, to the model end year.

    A series is one combination of the frame's dimensions. Its last reported row supplies the
    values; the years created start after that row or after ``maximum_historical_year``, whichever
    is later, so no balance year is filled. They are marked as forecast.

    Reported, because a zero that ``empty_to_zero`` wrote into a blank cell is not a value the
    series has: carrying it would hold "nothing entered" over the last thing that was entered,
    while a reader of the same dataset without that tag (a ``DataAvailabilityNode2``) carries the
    entry, and the two would choose different routes for the same forecast year. A series with no
    reported row carries its last row, so a blank template still has its dimensions.
    """
    instance = env.context.instance
    last_historical = instance.maximum_historical_year
    if last_historical is None:
        env.fail('extend_future needs the instance to declare maximum_historical_year')
    if FORECAST_COLUMN not in df.columns:
        df = df.with_columns(pl.lit(value=False).alias(FORECAST_COLUMN))
    end_year = instance.model_end_year
    if df.is_empty() or end_year <= last_historical:
        return df
    dims = df.dim_ids
    ordered = pl.DataFrame(df.sort(YEAR_COLUMN))
    reported = _reported_rows(df)
    if reported is not None:
        # A series with a reported row is carried from the last of them, the others from their last row.
        has_reported = reported.any().over(dims) if dims else reported.any()
        ordered = ordered.filter(reported | ~has_reported)
    last_rows = ordered.group_by(dims, maintain_order=True).last() if dims else ordered.tail(1)
    future = pl.DataFrame({'_year': range(last_historical + 1, end_year + 1)}, schema={'_year': df.schema[YEAR_COLUMN]})
    created = (
        last_rows
        .join(future, how='cross')
        .filter(pl.col('_year') > pl.col(YEAR_COLUMN))
        .with_columns(pl.col('_year').alias(YEAR_COLUMN), pl.lit(value=True).alias(FORECAST_COLUMN))
        .select(df.columns)
    )
    if created.is_empty():
        return df
    meta = df.get_meta()
    return ppl.to_ppdf(pl.concat([pl.DataFrame(df), created]).sort(YEAR_COLUMN), meta=meta)


# --- Legacy stage markers ---------------------------------------------------


EMPTY_TO_ZERO_TAG = 'empty_to_zero'
"""Binding tag that turns a missing value into a zero instead of into a missing row.

Selection drops null values, which is right for ordinary data: a blank cell means the
combination has nothing to say, and keeping it would make every sparse frame dense. An empty
template is the opposite case — the rows *are* its content, and dropping them leaves a frame
with no rows and therefore no dimensions, which fails much later as "Dimensions (set()) do not
match in output".

Tagging the binding ``empty_to_zero`` defers to the operation of the same name, which runs
later in the pipeline and fills the metric columns. The tag belongs to the binding rather than
to the dataset, which is what makes it usable here: the node that *consumes* the template can
ask for zeros so it computes, while a ``DataAvailabilityNode`` reading the same dataset leaves
the tag off and still sees the cells as empty, so a city that has filled nothing in is reported
as having filled nothing in.
"""


def _select_metric(df: ppl.PathsDataFrame, env: PipelineEnv) -> ppl.PathsDataFrame:
    """
    Alias the bound column to ``Value``, drop its nulls and narrow the frame.

    Which column that is comes from the binding, not from the op. A binding tagged
    ``empty_to_zero`` keeps its nulls here for that operation to fill; see the tag's docstring.
    """
    column = env.metric_column
    if column is None:
        env.fail('select_metric has no column to select: the binding names no metric')
    if column not in df.columns:
        env.fail(f"Column '{column}' not found in dataset '{env.source_id}'. Available columns: {', '.join(df.columns)}")
    exprs = [pl.col(column).alias(VALUE_COLUMN)]
    value_qual = qualifiers.qualifier_column(VALUE_COLUMN)
    source = env.dataset.qualifier_source if env.dataset is not None else None
    if source is None:
        source = QualifierSource(catalog=env.context.qualifiers)
    exprs.append(source.qualifier_expr(df, column).alias(value_qual))
    df = df.with_columns(exprs)
    fills_empties = env.dataset is not None and EMPTY_TO_ZERO_TAG in env.dataset.tags
    if not fills_empties:
        df = df.filter(pl.col(VALUE_COLUMN).is_not_null())
    cols = [YEAR_COLUMN, VALUE_COLUMN, *df.dim_ids]
    if FORECAST_COLUMN in df.columns:
        cols.append(FORECAST_COLUMN)
    if value_qual in df.columns:
        cols.append(value_qual)
    return ppl.to_ppdf(df.lazy().select(cols).collect(), meta=df.get_meta().select(cols))


def _index_temporal(df: ppl.PathsDataFrame) -> ppl.PathsDataFrame:
    if YEAR_COLUMN in df.columns and YEAR_COLUMN not in df.primary_keys:
        return df.add_to_index(YEAR_COLUMN)
    return df


def _remap_legacy_years(df: ppl.PathsDataFrame, env: PipelineEnv) -> ppl.PathsDataFrame:
    """
    Turn placeholder year numbers into real years.

    Legacy DVC datasets encode the reference year as 0 or 1 and the target year
    as 100 or 101. Frames that hold no such year are left untouched, which is
    why the check is on the data rather than on configuration.
    """
    if YEAR_COLUMN not in df.columns:
        return df
    ldf = df.lazy()
    if ldf.filter((pl.col(YEAR_COLUMN) < 200).first()).collect().is_empty():
        return df

    instance = env.context.instance
    baseline_year = instance.reference_year
    adjustment = -1  # DVC and DB use year 1 for reference year; offset by -1 so year 1 → baseline_year.

    # Older datasets used Year=0 for reference year and Year=100 for target year.
    # Remap them to Year=1 and Year=101 so the offset formula below handles both.
    ldf = ldf.with_columns(
        pl
        .when(pl.col(YEAR_COLUMN) == 0)
        .then(pl.lit(1))
        .when(pl.col(YEAR_COLUMN) == 100)
        .then(pl.lit(101))
        .otherwise(pl.col(YEAR_COLUMN))
        .alias(YEAR_COLUMN),
    )
    ldf = ldf.with_columns(
        pl
        .when(pl.col(YEAR_COLUMN) < 90)
        .then(pl.col(YEAR_COLUMN) + pl.lit(baseline_year + adjustment))
        .otherwise(pl.col(YEAR_COLUMN))
        .alias(YEAR_COLUMN),
    )
    target_year = instance.target_year
    ldf = ldf.with_columns(
        pl
        .when((pl.col(YEAR_COLUMN) >= 90) & (pl.col(YEAR_COLUMN) < 200))
        .then(pl.col(YEAR_COLUMN) + pl.lit(target_year + adjustment) - pl.lit(100))
        .otherwise(pl.col(YEAR_COLUMN))
        .alias(YEAR_COLUMN),
    )
    ldf = ldf.with_columns(pl.col(YEAR_COLUMN).cast(int).alias(YEAR_COLUMN))

    meta = df.get_meta()
    # FIXME Duplicates may occur when baseline year overlaps with existing data points.
    ldf = ldf.unique(subset=meta.primary_keys, keep='last', maintain_order=True)
    return ppl.to_ppdf(ldf.collect(), meta=meta)


def _tag_operation(df: ppl.PathsDataFrame, op: TagOperationOp, env: PipelineEnv) -> ppl.PathsDataFrame:
    tag = op.tag
    if tag == 'ignore_content':
        logger.warning("Dataset {} has tag 'ignore_content', which is not supported.", env.source_id)
        return df
    if not df.paths.has_operation(tag):
        return df

    # FIXME Don't let DatasetNodes get double preparation of gpc. Remove when you get rid of DatasetNodes
    if tag == 'prepare_gpc_dataset' and _is_bound_to_dataset_node(env):
        return df
    return df.paths.get_operation(tag)(df, env.context)


def _is_bound_to_dataset_node(env: PipelineEnv) -> bool:
    from nodes.gpc import DatasetNode

    dataset = env.dataset
    if dataset is None:
        return False
    return any(
        isinstance(node, DatasetNode) and any(ds is dataset for ds in node.input_dataset_instances)
        for node in env.context.nodes.values()
    )


# --- Dimension and column transformations ----------------------------------------


def _sum_without_nans(df: ppl.PathsDataFrame, dim: str) -> ppl.PathsDataFrame:
    """
    Sum over ``dim`` after dropping the rows whose value is NaN.

    A sample vector with NaN in some samples only is dropped from those samples alone, which
    can remove a group from one sample and not another, so such a frame is summed sample by
    sample. Without NaN, sample vectors are summed at once.
    """
    if not isinstance(df.schema[VALUE_COLUMN], pl.Array):
        return df.filter(~pl.col(VALUE_COLUMN).is_nan()).paths.sum_over_dims(dim)
    if sample_frames.has_nan(df, VALUE_COLUMN):
        return sample_frames.map_samples(df, lambda sample: _sum_without_nans(sample, dim))
    return df.paths.sum_over_dims(dim)


def _filter_column(df: ppl.PathsDataFrame, op: FilterColumnOp, env: PipelineEnv) -> ppl.PathsDataFrame:
    col = op.column
    mask = _filter_column_mask(op, env)
    if op.exclude and mask is not None:
        # Excluding what an earlier filter already removed is harmless, so matching nothing
        # is no error here; a misspelt exclusion is caught only against the source data.
        df = df.filter(~mask)
    elif mask is not None:
        matched = df.filter(mask)
        if len(matched) == 0 and len(df) > 0 and not op.allow_no_match:
            # A misspelt value would otherwise leave an empty frame and no trace of why.
            available = ', '.join(sorted(str(value) for value in df[col].unique().to_list()))
            env.fail(f"No rows of column '{col}' match {_filter_column_criterion(op, env)}. Available: {available}")
        df = matched

    if op.flatten:
        df = _sum_without_nans(df, col) if VALUE_COLUMN in df.columns else df.paths.sum_over_dims(col)
    elif op.drop_col:
        df = df.drop(col)
    return df


def _filter_column_mask(op: FilterColumnOp, env: PipelineEnv) -> pl.Expr | None:
    col = op.column
    val = op.value
    mask = None
    if op.values:
        mask = pl.col(col).is_in(op.values)
    if val:
        mask = pl.col(col) == val
    if op.ref:
        pval = env.context.get_parameter_value(op.ref, required=True)
        if isinstance(pval, (int, float)) and not isinstance(pval, bool):
            # A number parameter matches the column by value, not by spelling: 2020.0 finds
            # '2020' and 1.7 finds '1.7'. Truncating to int, as this once did, made every
            # fractional choice (a temperature limit) select the wrong row or none. The
            # tolerance absorbs slider arithmetic such as 1.6000000000000001.
            as_number = pl.col(col).cast(pl.String).cast(pl.Float64, strict=False)
            mask = (as_number - float(pval)).abs() < NUMERIC_FILTER_TOLERANCE
        else:
            mask = pl.col(col) == str(pval)
    return mask


def _filter_column_criterion(op: FilterColumnOp, env: PipelineEnv) -> str:
    return filter_column_criterion(op, env.context)


def filter_column_criterion(op: FilterColumnOp, context: Context) -> str:
    """Say what a column filter selects, with the current value of a referenced parameter."""
    if op.ref:
        return f"parameter '{op.ref}' ({context.get_parameter_value(op.ref, required=True)!r})"
    if op.value:
        return repr(op.value)
    return ', '.join(repr(value) for value in op.values)


def _filter_dimension(df: ppl.PathsDataFrame, op: FilterDimensionOp, env: PipelineEnv) -> ppl.PathsDataFrame:
    dim_id = op.dimension
    if dim_id not in df.dim_ids:
        if env.node is not None and dim_id in env.node.output_dimensions:
            # The node declares the dimension, but it was dropped from the frame
            # as all-null (multi-metric nodes mark inapplicable dimensions with
            # null) — filtering and flattening are no-ops.
            return df
        env.fail(f"Dimension '{dim_id}' not found in the frame. Available dimensions: {', '.join(df.dim_ids)}")
    if op.groups:
        dim = env.context.dimensions[dim_id]
        grp_s = dim.ids_to_groups(dim.series_to_ids_pl(df[dim_id]))
        df = df.filter(grp_s.is_in(op.groups))
    elif op.categories:
        expr = pl.col(dim_id).is_in(op.categories)
        if op.exclude:
            expr = pl.col(dim_id).is_null() | ~expr
        df = df.filter(expr)
    if op.flatten:
        # Edge pipelines sum as-is for parity with the legacy edge runtime;
        # dataset pipelines prune NaN values first.
        if env.node is None and VALUE_COLUMN in df.columns:
            df = _sum_without_nans(df, dim_id)
        else:
            df = df.paths.sum_over_dims(dim_id)
    return df


def select_category(df: ppl.PathsDataFrame, dimension: str, category: str, env: PipelineEnv) -> ppl.PathsDataFrame:
    """Keep the rows of one category of ``dimension`` and drop the dimension."""
    if dimension not in df.dim_ids:
        env.fail(f"Dimension '{dimension}' not found in the frame. Available dimensions: {', '.join(df.dim_ids)}")
    selected = df.filter(pl.col(dimension) == category)
    if len(selected) == 0 and len(df) > 0:
        available = ', '.join(sorted(str(cat) for cat in df[dimension].unique().to_list()))
        env.fail(f"Category '{category}' of '{dimension}' has no data. Available: {available}")
    return selected.paths.sum_over_dims(dimension)


def _assign_dimension(df: ppl.PathsDataFrame, op: AssignDimensionOp, env: PipelineEnv) -> ppl.PathsDataFrame:
    dim_id = op.dimension
    cat_id = op.category
    context = env.context
    if dim_id in context.dimensions:
        dim = context.dimensions[dim_id]
        if dim_id in df.dim_ids:
            env.fail(f'Cannot assign dimension {dim_id}: the frame already has it')
        if cat_id not in dim.cat_map:
            env.fail(f'Category {cat_id} not found in dimension {dim_id}')
    lit = pl.lit(cat_id)
    if env.node is not None:
        # Parity with the legacy edge runtime, which created the column as Categorical.
        lit = lit.cast(pl.Categorical)
    return df.with_columns(lit.alias(dim_id)).add_to_index(dim_id)


def _rename_column(df: ppl.PathsDataFrame, op: RenameColumnOp, env: PipelineEnv) -> ppl.PathsDataFrame:
    col = op.column
    new_name = op.new_name
    if col not in df.columns:
        env.fail(f'Column {col} not found. Available columns are {df.columns}')
    if new_name:
        if new_name in df.columns:
            df = df.drop(new_name)
        df = df.rename({col: new_name})
    return df


def _rename_item(df: ppl.PathsDataFrame, op: RenameItemOp, env: PipelineEnv) -> ppl.PathsDataFrame:
    if not op.new_item:
        env.fail('rename_item must have a new item value.')
    # A whole value is renamed, never a part of one: 'Diesel' must not turn 'Biodiesel' into 'Bio<new>'.
    series = pl.col(op.column)
    if df.schema[op.column] != pl.Utf8:
        series = series.cast(pl.Utf8)
    matches = df.filter(series == op.old_item)
    if len(matches) == 0 and len(df) > 0 and not op.allow_missing:
        available = ', '.join(sorted(str(value) for value in df[op.column].unique().to_list()))
        env.fail(f"No value of column '{op.column}' is {op.old_item!r}. Available: {available}")
    return df.with_columns(pl.when(series == op.old_item).then(pl.lit(op.new_item)).otherwise(series).alias(op.column))


# --- Output shaping ---------------------------------------------------------


def _set_forecast_from(df: ppl.PathsDataFrame, op: SetForecastFromOp) -> ppl.PathsDataFrame:
    """
    Mark values from the given year onwards as forecast.

    A frame that already states its forecast status keeps it: the dataset knows
    better than the binding does. With ``hold_last_value`` the values from that
    year onwards are left out. A series with nothing earlier keeps its first
    year, as history: it is the one value the series has, and an extension
    back over the historical years copies its forecast status along.
    """
    if FORECAST_COLUMN in df.columns:
        return df
    meta = df.get_meta()
    is_forecast = pl.col(YEAR_COLUMN) >= op.year
    if op.hold_last_value:
        first_year = pl.col(YEAR_COLUMN).min().over(df.dim_ids) if df.dim_ids else pl.col(YEAR_COLUMN).min()
        df = df.filter(~is_forecast | (pl.col(YEAR_COLUMN) == first_year))
        is_forecast = pl.lit(value=False)
    df = df.with_columns(is_forecast.alias(FORECAST_COLUMN))
    return ppl.to_ppdf(df, meta=meta)


def _filter_temporal(df: ppl.PathsDataFrame, op: FilterTemporalOp) -> ppl.PathsDataFrame:
    if op.max_year:
        df = df.filter(pl.col(YEAR_COLUMN) <= op.max_year)
    if op.min_year:
        df = df.filter(pl.col(YEAR_COLUMN) >= op.min_year)
    return df


def _ensure_unit(df: ppl.PathsDataFrame, op: EnsureUnitOp) -> ppl.PathsDataFrame:
    for col in df.columns:
        if col in [FORECAST_COLUMN, YEAR_COLUMN, *df.dim_ids, *df.qualifier_cols.values()]:
            continue
        if col in df.metric_cols:
            df = df.ensure_unit(col, op.unit)
        else:
            df = df.set_unit(col, op.unit)
    return df
