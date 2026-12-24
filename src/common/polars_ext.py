from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, ClassVar, Literal, cast

import numpy as np
import polars as pl
from loguru import logger

from kausal_common.deployment import env_bool

import common.polars as ppl
from common import qualifiers
from nodes.constants import FORECAST_COLUMN, UNCERTAINTY_COLUMN, VALUE_COLUMN, YEAR_COLUMN
from nodes.uncertainty import sample_frames
from nodes.uncertainty.sample_frames import sum_sample_groups
from nodes.units import unit_registry

if TYPE_CHECKING:
    from collections.abc import Callable, Collection

    import pandas as pd
    from polars import type_aliases as pl_types

    from nodes.context import Context
    from nodes.dimensions import Dimension
    from nodes.node import Node, NodeMetric
    from nodes.units import Unit


type Dimensions = dict[str, 'Dimension']
type Metrics = dict[str, 'NodeMetric']

type DF = ppl.PathsDataFrame | pl.DataFrame

ENABLE_DF_HOTPATH_VALIDATION = env_bool('ENABLE_DF_HOTPATH_VALIDATION', default=False)


def _with_shared_qualifiers(left: ppl.PathsDataFrame, right: ppl.PathsDataFrame) -> tuple[ppl.PathsDataFrame, ppl.PathsDataFrame]:
    """Give each side the other's qualifier columns, unassessed, so rows of an unqualified frame stack as asserting nothing."""
    catalog = qualifiers.catalog_for_frames(left, right)
    if not catalog.definitions:
        return left, right

    def complete(frame: ppl.PathsDataFrame, other: ppl.PathsDataFrame) -> ppl.PathsDataFrame:
        missing = [qual for metric, qual in other.qualifier_cols.items() if metric in frame.columns and qual not in frame.columns]
        if missing:
            frame = frame.with_columns([qualifiers.make(catalog=catalog).alias(qual) for qual in missing])
        return qualifiers.align_frame(frame, catalog)

    return complete(left, right), complete(right, left)


@pl.api.register_dataframe_namespace('paths')
class PathsExt:
    _df: ppl.PathsDataFrame
    _OPERATION_METHODS: ClassVar[dict[str, str]] = {
        'abs': '_absolute',
        'absolute': '_absolute',
        'add_missing_years': '_add_missing_years',
        'arithmetic_inverse': '_arithmetic_inverse',
        'bring_to_maximum_historical_year': '_bring_to_maximum_historical_year',
        'bring_to_reference_year': '_bring_to_reference_year',
        'complement': '_complement',
        'complement_cumulative_product': '_complement_cumulative_product',
        'cumulative': '_cumulative',
        'cumulative_product': '_cumulative_product',
        'difference': '_difference',
        'drop_infs': '_drop_infs',
        'drop_nans': '_drop_nans',
        'drop_unnecessary_levels': '_drop_unnecessary_levels',
        'drop_zeros': '_drop_zeros',
        'empty_to_zero': '_empty_to_zero',
        'exp': '_exponential',
        'expectation': '_expectation',
        'extend_all': '_extend_all',
        'extend_both_ways': '_extend_both_ways',
        'extend_forecast_values': '_extend_forecast_values',
        'extend_to_history': '_extend_to_history',
        'extend_values': '_extend_values',
        'extrapolate': '_extrapolate',
        'fill_metrics_nan_null_zero': '_fill_metrics_nan_null_zero',
        'forecast_only': '_forecast_only',
        'geometric_inverse': '_geometric_inverse',
        'hold_into_forecast': '_hold_into_forecast',
        'ignore_content': '_ignore_content',
        'indifferent_history_ratio': '_indifferent_history_ratio',
        'inventory_only': '_inventory_only',
        'linear_interpolate': '_linear_interpolate',
        'log': '_logarithmic',
        'make_nonnegative': '_make_nonnegative',
        'make_nonpositive': '_make_nonpositive',
        'minus': '_arithmetic_inverse',
        'observed_only_extend_all': '_observed_only_extend_all',
        'prepare_gpc_dataset': '_prepare_gpc_dataset',
        'ratio_to_last_historical_value': '_ratio_to_last_historical_value',
        'ratio_to_max_hist_year': '_ratio_to_max_hist_year',
        'round_to_five': '_round_to_five_significant_digits',
        'scale_by_reference_year': '_scale_by_reference_year',
        'truncate_before_start': '_truncate_before_start',
        'truncate_beyond_end': '_truncate_beyond_end',
        'use_observations': '_observed_only_extend_all',
        'year': '_year_to_value',
    }

    def __init__(self, df: DF) -> None:
        if not isinstance(df, ppl.PathsDataFrame):
            df = ppl.to_ppdf(df)
        self._df = df

    def has_operation(self, op_name: str) -> bool:
        return self.has_operation_name(op_name)

    @classmethod
    def has_operation_name(cls, op_name: str) -> bool:
        """Whether ``op_name`` names a data frame operation (`get_operation`); needs no frame."""
        return op_name in cls._OPERATION_METHODS

    _FILL_OPERATIONS: ClassVar[frozenset[str]] = frozenset({
        'add_missing_years',
        'extend_all',
        'extend_both_ways',
        'extend_forecast_values',
        'extend_to_history',
        'extend_values',
        'extrapolate',
        'fill_metrics_nan_null_zero',
        'linear_interpolate',
        'observed_only_extend_all',
    })
    """Operations that make values up; their results mark what they made up (``qualifiers.carry_over``)."""

    _VECTOR_OPERATIONS: ClassVar[frozenset[str]] = frozenset({
        'arithmetic_inverse',
        'complement',
        'add_missing_years',
        'drop_unnecessary_levels',
        'extend_values',
        'forecast_only',
        'geometric_inverse',
        'inventory_only',
        'minus',
        'truncate_before_start',
        'truncate_beyond_end',
    })
    """
    Operations shown to give the right result on sample vectors (`nodes.uncertainty.sample_frames`).

    Any other operation is applied to each sample on its own when its input holds sample vectors.
    """

    def get_operation(self, op_name: str) -> Callable[..., ppl.PathsDataFrame]:
        operation = self._get_operation(op_name)
        if op_name in self._VECTOR_OPERATIONS:
            return operation
        return lambda df, *args: sample_frames.map_samples(df, lambda sample: operation(sample, *args))

    def _get_operation(self, op_name: str) -> Callable[..., ppl.PathsDataFrame]:
        method = cast('Callable[..., ppl.PathsDataFrame]', getattr(self, self._OPERATION_METHODS[op_name]))
        if op_name == 'empty_to_zero':
            return lambda df, *args: qualifiers.carry_over(df, method(df, *args), start=True)
        if op_name in self._FILL_OPERATIONS:
            policies = {
                'linear_interpolate': 'interpolate',
                'add_missing_years': 'interpolate_backfill',
                'extend_to_history': 'backfill',
                'extend_forecast_values': 'extend',
                'extend_values': 'extend',
                'extend_both_ways': 'both',
                'extend_all': 'all',
                'observed_only_extend_all': 'all',
            }
            fill = policies.get(op_name, 'zero')
            return lambda df, *args: qualifiers.carry_over(df, method(df, *args), fill=fill)
        return method

    def to_pandas(self, meta: ppl.DataFrameMeta | None = None) -> pd.DataFrame:
        return self._df.to_pandas(meta=meta)

    def _wide_col_expr(
        self,
        dim_ids: list[str],
        *,
        metric_expr: pl.Expr | None = None,
        only_category_names: bool = False,
    ) -> pl.Expr:
        if only_category_names:
            return pl.col(dim_ids[0])

        dim_expr = pl.concat_list([pl.format('{}:{}', pl.lit(dim_id), pl.col(dim_id)) for dim_id in dim_ids]).list.join('/')
        if metric_expr is None:
            return dim_expr
        return pl.concat_str([metric_expr, pl.lit('@'), dim_expr])

    def _parse_wide_column(
        self,
        col: str,
        *,
        assign_dimension: str | None = None,
        assign_metric: str | None = None,
    ) -> tuple[str, list[tuple[str, str]]] | None:
        target_col = col
        if assign_dimension:
            target_col = '%s:%s' % (assign_dimension, target_col)
        if assign_metric:
            target_col = '%s@%s' % (assign_metric, target_col)
        if '@' not in target_col:
            return None

        metric, dims_spec = target_col.split('@', 1)
        dims: list[tuple[str, str]] = []
        for dim_part in dims_spec.split('/'):
            dim_id, cat_id = dim_part.split(':', 1)
            dims.append((dim_id, cat_id))
        return metric, dims

    @staticmethod
    def _metric_col_for_wide_col(metric_cols: list[str], wide_col: str) -> str:
        for metric_col in sorted(metric_cols, key=len, reverse=True):
            if wide_col == metric_col or wide_col.startswith(f'{metric_col}@'):
                return metric_col
        raise KeyError(wide_col)

    def to_wide(  # noqa: C901, PLR0912, PLR0915
        self, meta: ppl.DataFrameMeta | None = None, only_category_names: bool = False, sort: bool = False
    ) -> ppl.PathsDataFrame:
        """Project the DataFrame wide (dimension categories become columns) and group by year."""

        df = self._df

        if meta is None:
            meta = df.get_meta()
        dim_ids = sorted(meta.dim_ids)
        metric_cols = list(meta.units.keys())
        if not metric_cols:
            raise Exception('No metric columns in DF')

        if only_category_names and len(metric_cols) > 1:
            raise Exception('When only_category_names=True, only one metric supported')

        if only_category_names and len(dim_ids) != 1:
            raise Exception('When only_category_names=True, must have exactly one dimension')

        dim_casts = []
        for col in dim_ids + metric_cols:
            if col not in df.columns:
                raise Exception('Column %s from metadata is not present in DF' % col)
            if col in dim_ids and df.schema[col] == pl.Categorical:
                dim_casts.append(pl.col(col).cast(pl.Utf8))

        if not dim_ids:
            return df

        index_cols = [YEAR_COLUMN]
        if FORECAST_COLUMN in df.columns:
            index_cols.append(FORECAST_COLUMN)

        if ENABLE_DF_HOTPATH_VALIDATION:
            dim_cols = [*dim_ids, YEAR_COLUMN] if YEAR_COLUMN in df.columns else dim_ids
            dup = df.select(dim_cols).is_duplicated()
            if any(dup):
                dups = df.filter(dup)
                print(dups.sort(dups.primary_keys))
                print(dups.select(dim_ids).unique())
                raise ValueError('Dataframe has duplicate rows.')

        ldf = df.lazy()
        if dim_casts:
            ldf = ldf.with_columns(dim_casts)
        if len(metric_cols) == 1:
            metric_col = metric_cols[0]
            # `pivot` is the available API on our pinned Polars version.
            ldf = ldf.with_columns([
                self._wide_col_expr(
                    dim_ids,
                    metric_expr=None if only_category_names else pl.lit(metric_col),
                    only_category_names=only_category_names,
                ).alias('_wide_col'),
            ])
            metric_vals = ldf.select('_wide_col').unique().collect()['_wide_col']
            wide_df = ldf.pivot('_wide_col', on_columns=metric_vals, index=index_cols, values=metric_col)  # noqa: PD010
        else:
            # `pivot` is the available API on our pinned Polars version.
            ldf = ldf.unpivot(
                index=[*index_cols, *dim_ids], on=metric_cols, variable_name='_metric', value_name='_value'
            ).with_columns([
                self._wide_col_expr(
                    dim_ids,
                    metric_expr=pl.col('_metric'),
                    only_category_names=only_category_names,
                ).alias('_wide_col'),
            ])
            metric_vals = ldf.select('_wide_col').unique().collect()['_wide_col']
            wide_df = ldf.pivot('_wide_col', on_columns=metric_vals, index=index_cols, values='_value')  # noqa: PD010

        wide_cols = [col for col in wide_df.collect_schema().keys() if col not in index_cols]
        if only_category_names:
            units = dict.fromkeys(wide_cols, meta.units[metric_cols[0]])
        else:
            units = {col: meta.units[self._metric_col_for_wide_col(metric_cols, col)] for col in wide_cols}

        wide_df = wide_df.select([*index_cols, *wide_cols])
        mdf = ppl.to_ppdf(
            df=wide_df.collect(),
            meta=ppl.DataFrameMeta(primary_keys=[YEAR_COLUMN], units=units),
        )
        if mdf[YEAR_COLUMN].n_unique() != len(mdf):
            mdf = mdf.paths.sum_over_dims()
        if True:
            mdf = mdf.sort(YEAR_COLUMN)

        return ppl.PathsDataFrame._from_pydf(
            mdf._df,
            meta=ppl.DataFrameMeta(units=units, primary_keys=[YEAR_COLUMN]),
        )

    def to_narrow(self, assign_dimension: str | None = None, assign_metric: str | None = None) -> ppl.PathsDataFrame:  # noqa: C901, PLR0912
        df: ppl.PathsDataFrame | pl.DataFrame = self._df
        assert isinstance(df, ppl.PathsDataFrame)
        id_cols = [YEAR_COLUMN]
        if FORECAST_COLUMN in df.columns:
            id_cols.append(FORECAST_COLUMN)

        parsed_cols: list[tuple[str, str, list[tuple[str, str]]]] = []
        for col in df.columns:
            if col in id_cols:
                continue
            parsed = self._parse_wide_column(col, assign_dimension=assign_dimension, assign_metric=assign_metric)
            if parsed is None:
                continue
            metric, dims = parsed
            parsed_cols.append((col, metric, dims))

        if not parsed_cols:
            return df

        meta = df.get_meta().copy()
        units: dict[str, Unit] = {}
        primary_keys = [YEAR_COLUMN]
        dim_ids: list[str] = []
        for source_col, metric, dims in parsed_cols:
            unit = meta.units[source_col]
            if metric in units:
                if units[metric] != unit:
                    raise Exception('Unit mismatch in metric %s' % metric)
            else:
                units[metric] = unit
            for dim_id, _cat_id in dims:
                if dim_id not in primary_keys:
                    primary_keys.append(dim_id)
                    dim_ids.append(dim_id)

        meta.units = units
        meta.primary_keys = primary_keys

        mapping_rows: list[dict[str, str | None]] = []
        metric_order: list[str] = []
        for source_col, metric, dims in parsed_cols:
            row: dict[str, str | None] = {'_wide_col': source_col, '_metric': metric}
            if metric not in metric_order:
                metric_order.append(metric)
            dim_map = dict(dims)
            for dim_id in dim_ids:
                row[dim_id] = dim_map.get(dim_id)
            mapping_rows.append(row)

        mapping_df = pl.DataFrame(mapping_rows)
        narrow_df = (
            df
            .unpivot(
                index=id_cols,
                on=[source_col for source_col, _metric, _dims in parsed_cols],
                variable_name='_wide_col',
                value_name='_value',
            )
            .join(mapping_df, on='_wide_col', how='left')
            .drop('_wide_col')
        )

        if len(metric_order) == 1:
            narrow_df = narrow_df.drop('_metric').rename({'_value': metric_order[0]})
        else:
            narrow_df = narrow_df.pivot(on='_metric', values='_value', index=[*id_cols, *dim_ids])  # noqa: PD010

        if dim_ids:
            narrow_df = narrow_df.with_columns([pl.col(dim).cast(pl.Categorical) for dim in dim_ids])
        return ppl.to_ppdf(narrow_df, meta=meta)

    def make_forecast_rows(self, end_year: int) -> ppl.PathsDataFrame:
        pdf = self._df
        if isinstance(pdf, ppl.PathsDataFrame):
            meta = pdf.get_meta()
            df = pl.DataFrame._from_pydf(pdf._df)
        else:
            meta = None
            df = pdf
        y = df[YEAR_COLUMN]
        if y.n_unique() != len(y):
            raise Exception('DataFrame has duplicated years')
        if y.is_empty():  # No year to make forecast rows after
            return ppl.to_ppdf(df, meta=meta)

        if FORECAST_COLUMN not in df.columns:
            last_hist_year = y.max()
        else:
            last_hist_year = df.filter(~pl.col(FORECAST_COLUMN))[YEAR_COLUMN].max()
            if last_hist_year is None:
                last_hist_year = df[YEAR_COLUMN].max()
        assert isinstance(last_hist_year, int)
        if last_hist_year >= end_year:
            return ppl.to_ppdf(df, meta=meta)
        years = pl.DataFrame(data=range(last_hist_year + 1, end_year + 1), schema=[YEAR_COLUMN])
        if len(years):
            df = df.join(years, on=YEAR_COLUMN, how='outer', coalesce=True).sort(YEAR_COLUMN)
            df = df.with_columns([
                pl
                .when(pl.col(YEAR_COLUMN) > last_hist_year)
                .then(pl.lit(value=True))
                .otherwise(pl.col(FORECAST_COLUMN))
                .alias(FORECAST_COLUMN),
            ])
        return ppl.to_ppdf(df, meta=meta)

    def nafill_pad(self) -> ppl.PathsDataFrame:
        """
        Fill N/A values by propagating the last valid observation forward.

        Requires a DF in wide format (indexed by year).
        """

        df = self._df
        y = df[YEAR_COLUMN]
        if y.n_unique() != len(y):
            raise Exception('DataFrame has duplicated years')

        meta = df.get_meta()
        zdf = df.fill_null(strategy='forward')
        return ppl.to_ppdf(zdf, meta=meta)

    def sum_over_dims(self, dims: str | list[str] | None = None) -> ppl.PathsDataFrame:
        df = self._df
        meta = df.get_meta()
        if FORECAST_COLUMN in df.columns:
            fc = [pl.any(FORECAST_COLUMN)]
        else:
            fc = []

        if dims is None:
            dims = meta.dim_ids
        elif isinstance(dims, str):
            dims = [dims]
        remaining_keys = list(meta.primary_keys)
        for dim in dims:
            remaining_keys.remove(dim)

        known_cols = set(meta.primary_keys) | set(meta.metric_cols) | {FORECAST_COLUMN, YEAR_COLUMN}
        sum_cols = list(meta.metric_cols)
        for col, dt in df.schema.items():
            if col in known_cols:
                continue
            if dt.is_numeric():
                sum_cols.append(col)
        # Polars cannot sum sample vectors over rows; they are summed with numpy and joined back.
        vector_cols = [col for col in sum_cols if isinstance(df.schema[col], pl.Array)]
        sum_cols = [col for col in sum_cols if col not in vector_cols]

        zdf = (
            df
            .lazy()
            .group_by(remaining_keys)
            .agg([
                *[pl.sum(col).alias(col) for col in sum_cols],
                *[
                    qualifiers.reduce_sum(metric, qual, qualifiers.QualifierCatalog.from_dtype(df.schema[qual]))
                    for metric, qual in df.qualifier_cols.items()
                ],
                *fc,
            ])
            .sort(remaining_keys)
            .collect()
        )
        if vector_cols:
            sums = sum_sample_groups(df, remaining_keys, vector_cols)
            zdf = zdf.join(sums, on=remaining_keys, how='left', nulls_equal=True).select([
                col for col in df.columns if col in zdf.columns or col in vector_cols
            ])
        return ppl.to_ppdf(zdf, meta=meta)

    def sum_into_cat(
        self,
        dim: str,
        source_categories: list[str],
        target: str,
    ) -> ppl.PathsDataFrame:
        """
        Sum selected categories of one dimension into a single target category.

        Rows where ``dim`` is in ``source_categories`` or already equals ``target`` are aggregated
        (same numeric columns and forecast rule as :meth:`sum_over_dims`), and the result is
        written with ``dim`` set to ``target``. All other categories are left unchanged. If the
        target category already had rows, their values are included in the same sum as the sources.
        """
        df = self._df
        meta = df.get_meta()
        if dim not in meta.dim_ids:
            raise ValueError('sum_into_cat: dim %r is not a dimension column (dim_ids=%s)' % (dim, meta.dim_ids))

        fold_categories = list(frozenset(source_categories) | {target})

        if FORECAST_COLUMN in df.columns:
            fc = [pl.any(FORECAST_COLUMN)]
        else:
            fc = []

        known_cols = set(meta.primary_keys) | set(meta.metric_cols) | {FORECAST_COLUMN, YEAR_COLUMN}
        sum_cols = list(meta.metric_cols)
        for col, dt in df.schema.items():
            if col in known_cols:
                continue
            if dt.is_numeric():
                sum_cols.append(col)

        group_keys = [k for k in meta.primary_keys if k != dim]
        dim_dtype = df.schema[dim]
        target_dim = pl.lit(target).cast(dim_dtype)

        df_keep = df.filter(~pl.col(dim).is_in(fold_categories))
        df_fold = df.filter(pl.col(dim).is_in(fold_categories))

        z_fold = df_fold.group_by(group_keys).agg([
            *[pl.sum(col).alias(col) for col in sum_cols],
            *fc,
            target_dim.alias(dim),
        ])

        missing_cols = [c for c in df.columns if c not in z_fold.columns]
        if missing_cols:
            z_fold = z_fold.with_columns([pl.lit(None).cast(df.schema[c]).alias(c) for c in missing_cols])
        z_fold = z_fold.select(df.columns)

        if len(df_keep) == 0:
            zdf = z_fold
        elif len(z_fold) == 0:
            zdf = df_keep
        else:
            zdf = pl.concat([df_keep, z_fold], how='vertical')

        zdf = zdf.sort(meta.primary_keys)
        return ppl.to_ppdf(zdf, meta=meta)

    @staticmethod
    def _product_units(
        df: ppl.PathsDataFrame, meta: ppl.DataFrameMeta, group_keys: list[str], dims: list[str]
    ) -> tuple[ppl.PathsDataFrame, ppl.DataFrameMeta]:
        """
        Give the product of each metric column the unit pint would: the unit to the power of the factor count.

        10 % x 10 % is 100 %**2, i.e. 0.01, and 1 m x 2 m x 3 m is 6 m**3; the consuming node's
        declared unit then converts the result or rejects a mismatch. Where groups have different
        numbers of factors there is no single unit for the column, so a dimensionless-compatible
        unit (%) is converted to dimensionless first, which makes every power the same, and any
        other unit is refused.
        """
        counts = df.group_by(group_keys).agg(pl.len().alias('_n'))['_n'].unique().to_list()
        units = dict(meta.units)
        plain = unit_registry.parse_units('dimensionless')
        for col in meta.metric_cols:
            unit = units[col]
            # Not `unit.dimensionless`: pint says that of % too, which is exactly the unit whose
            # scale the product must not lose.
            if unit == plain or not counts:
                continue
            if len(counts) == 1:
                units[col] = unit ** counts[0]
            elif unit.is_compatible_with('dimensionless'):
                df = df.ensure_unit(col, plain)
                units[col] = plain
            else:
                raise ValueError(
                    f'prod_dim over {dims}: groups have different numbers of factors ({sorted(counts)}), '
                    f'so the product of {col} in {unit} has no single unit'
                )
        return df, ppl.DataFrameMeta(units=units, primary_keys=meta.primary_keys)

    # TODO Maybe merge with sum_over_dims into a generic function?
    def prod_over_dims(self, dims: str | list[str] | None = None) -> ppl.PathsDataFrame:
        df = self._df
        meta = df.get_meta()
        if FORECAST_COLUMN in df.columns:
            fc = [pl.any(FORECAST_COLUMN)]
        else:
            fc = []

        if dims is None:
            dims = meta.dim_ids
        elif isinstance(dims, str):
            dims = [dims]
        remaining_keys = list(meta.primary_keys)
        for dim in dims:
            remaining_keys.remove(dim)

        known_cols = set(meta.primary_keys) | set(meta.metric_cols) | {FORECAST_COLUMN, YEAR_COLUMN}
        prod_cols = list(meta.metric_cols)
        for col, dt in df.schema.items():
            if col in known_cols:
                continue
            if dt.is_numeric():
                prod_cols.append(col)

        df, meta = self._product_units(df, meta, remaining_keys, dims)

        zdf = (
            pl
            .DataFrame(df)
            .group_by(remaining_keys)
            .agg([
                *[pl.col(col).product().alias(col) for col in prod_cols],
                *fc,
            ])
            .sort(remaining_keys)
        )
        return ppl.to_ppdf(zdf, meta=meta)

    def mean_over_dims(self, dims: str | list[str] | None = None) -> ppl.PathsDataFrame:
        df = self._df
        meta = df.get_meta()
        if FORECAST_COLUMN in df.columns:
            fc = [pl.any(FORECAST_COLUMN)]
        else:
            fc = []

        if dims is None:
            dims = meta.dim_ids
        elif isinstance(dims, str):
            dims = [dims]
        remaining_keys = list(meta.primary_keys)
        for dim in dims:
            remaining_keys.remove(dim)

        known_cols = set(meta.primary_keys) | set(meta.metric_cols) | {FORECAST_COLUMN, YEAR_COLUMN}
        agg_cols = list(meta.metric_cols)
        for col, dt in df.schema.items():
            if col in known_cols:
                continue
            if dt.is_numeric():
                agg_cols.append(col)

        zdf = (
            df
            .lazy()
            .group_by(remaining_keys)
            .agg([
                *[pl.mean(col).alias(col) for col in agg_cols],
                # A mean is a sum scaled by a constant, and the weights of a sum do not change
                # when every term is scaled by the same constant.
                *[
                    qualifiers.reduce_sum(metric, qual, qualifiers.QualifierCatalog.from_dtype(df.schema[qual]))
                    for metric, qual in df.qualifier_cols.items()
                ],
                *fc,
            ])
            .sort(remaining_keys)
            .collect()
        )
        return ppl.to_ppdf(zdf, meta=meta)

    def min_over_dims(self, dims: str | list[str] | None = None) -> ppl.PathsDataFrame:
        df = self._df
        meta = df.get_meta()
        if FORECAST_COLUMN in df.columns:
            fc = [pl.any(FORECAST_COLUMN)]
        else:
            fc = []

        if dims is None:
            dims = meta.dim_ids
        elif isinstance(dims, str):
            dims = [dims]
        remaining_keys = list(meta.primary_keys)
        for dim in dims:
            remaining_keys.remove(dim)

        known_cols = set(meta.primary_keys) | set(meta.metric_cols) | {FORECAST_COLUMN, YEAR_COLUMN}
        agg_cols = list(meta.metric_cols)
        for col, dt in df.schema.items():
            if col in known_cols:
                continue
            if dt.is_numeric():
                agg_cols.append(col)

        zdf = (
            df
            .lazy()
            .group_by(remaining_keys)
            .agg([
                *[pl.min(col).alias(col) for col in agg_cols],
                *fc,
            ])
            .sort(remaining_keys)
            .collect()
        )
        return ppl.to_ppdf(zdf, meta=meta)

    def max_over_dims(self, dims: str | list[str] | None = None) -> ppl.PathsDataFrame:
        df = self._df
        meta = df.get_meta()
        if FORECAST_COLUMN in df.columns:
            fc = [pl.any(FORECAST_COLUMN)]
        else:
            fc = []

        if dims is None:
            dims = meta.dim_ids
        elif isinstance(dims, str):
            dims = [dims]
        remaining_keys = list(meta.primary_keys)
        for dim in dims:
            remaining_keys.remove(dim)

        known_cols = set(meta.primary_keys) | set(meta.metric_cols) | {FORECAST_COLUMN, YEAR_COLUMN}
        agg_cols = list(meta.metric_cols)
        for col, dt in df.schema.items():
            if col in known_cols:
                continue
            if dt.is_numeric():
                agg_cols.append(col)

        zdf = (
            df
            .lazy()
            .group_by(remaining_keys)
            .agg([
                *[pl.max(col).alias(col) for col in agg_cols],
                *fc,
            ])
            .sort(remaining_keys)
            .collect()
        )
        return ppl.to_ppdf(zdf, meta=meta)

    def get_category_mismatch(  # noqa: C901, PLR0912
        self,
        other: ppl.PathsDataFrame,
        output: ppl.PathsDataFrame,
    ) -> str:  # dict[str, dict[str, list[str]]]:
        """
        Get categories that were dropped or added during a join operation.

        Args:
            other: The right DataFrame that was joined with self
            output: The resulting DataFrame from the join

        Returns:
            A dictionary mapping dimension IDs to a dict with keys:
            - 'units': [unit_left, unit_right] for the (first) metric column
            - 'dropped_left': categories in self but not in output
            - 'dropped_right': categories in other but not in output
            - 'added_from_right': categories in output and other but not in self
            - 'added_from_left': categories in output and self but not in other

        """
        sdf = self._df
        mismatch: dict[str, dict[str, list[str]]] = {}

        # Get all dimension columns from all three DataFrames
        all_dim_ids = set(sdf.dim_ids) | set(other.dim_ids) | set(output.dim_ids)

        for dim_id in all_dim_ids:
            if dim_id not in sdf.dim_ids or dim_id not in other.dim_ids:
                continue
            # Get categories from input DataFrames
            self_cats: set[str] = set()
            other_cats: set[str] = set()

            if dim_id in sdf.columns:
                # Note: unique().to_list() is necessary - cannot do set(sdf[dim_id]) directly
                # FIXME There are Nones in data, but can we allow that?
                self_cats = set(sdf[dim_id].unique().drop_nulls().to_list())
            if dim_id in other.columns:
                other_cats = set(other[dim_id].unique().drop_nulls().to_list())

            # Get categories from output DataFrame
            output_cats: set[str] = set()
            if dim_id in output.columns:
                output_cats = set(output[dim_id].unique().drop_nulls().to_list())

            # Categories dropped from or added to left or right specifically
            dropped_left = sorted(self_cats - output_cats)
            dropped_right = sorted(other_cats - output_cats)
            added_from_right = sorted((output_cats & other_cats) - self_cats)
            added_from_left = sorted((output_cats & self_cats) - other_cats)

            mism = {}
            if dropped_left:
                mism['dropped_left'] = dropped_left
            if dropped_right:
                mism['dropped_right'] = dropped_right
            if added_from_right:
                mism['added_from_right'] = added_from_right
            if added_from_left:
                mism['added_from_left'] = added_from_left
            if mism:  # Only include dimension if there are any mismatches
                mismatch[dim_id] = mism

        if mismatch:
            import json
            # TODO Serialize dict to string for now, since _explanation expects str
            # ensure_ascii=False preserves Unicode characters like · (middle dot)

            unit_left = unit_right = '-'
            metrics_left = sdf.metric_cols
            if metrics_left:
                unit_left = str(sdf.get_unit(metrics_left[0]))
            metrics_right = other.metric_cols
            if metrics_right:
                unit_right = str(other.get_unit(metrics_right[0]))
            mismatch['units'] = {'left': [unit_left], 'right': [unit_right]}
            mismatch_str = json.dumps(mismatch, ensure_ascii=False)
        else:
            mismatch_str = ''
        return mismatch_str

    def join_over_index(  # noqa: C901, PLR0912, PLR0915
        self,
        other: ppl.PathsDataFrame,
        how: Literal['left', 'outer', 'inner'] = 'left',
        index_from: Literal['left', 'right', 'union'] = 'left',
        nulls_equal: bool = False,
    ) -> ppl.PathsDataFrame:
        catalog = qualifiers.catalog_for_frames(self._df, other)
        sdf = qualifiers.align_frame(self._df, catalog)
        other = qualifiers.align_frame(other, catalog)
        sm = sdf.get_meta()
        om = other.get_meta()
        # Suffix the metric before its qualifier suffix, so renaming, projection
        # and dropping still treat the joined columns as a pair. This also applies
        # when only the right metric has a qualifier.
        right_qualifiers = {
            qual: qualifiers.qualifier_column(f'{metric}_right')
            for metric, qual in other.qualifier_cols.items()
            if metric in sdf.columns
        }
        if right_qualifiers:
            other = other.rename(right_qualifiers)
        # Join on subset of keys; preserve left key order for deterministic joins and metadata.
        join_on = [col for col in sm.primary_keys if col in om.primary_keys]
        if not len(join_on):  # noqa: PLC1802
            if len(other) == 1:  # A single value copied to all rows
                # df = sdf.with_columns(other).paths._df
                raise Exception('invalid access')
            raise ValueError('No shared primary keys between joined DFs')

        other_schema = other.schema
        sdf_lazy = sdf.lazy()
        oldf = other.lazy()

        def is_string_like(dtype: pl.DataType) -> bool:
            return dtype in (pl.Utf8, pl.String, pl.Utf8(), pl.String())

        cast_exprs: list[pl.Expr] = []
        left_cast_exprs: list[pl.Expr] = []
        for col in join_on:
            sdt = sdf[col].dtype
            odt = other_schema[col]
            target_dtype = sdt
            if sdt != odt:
                if (sdt == pl.Categorical and is_string_like(odt)) or (odt == pl.Categorical and is_string_like(sdt)):
                    target_dtype = pl.Categorical
                    if sdt != target_dtype:
                        left_cast_exprs.append(pl.col(col).cast(target_dtype))
                cast_exprs.append(pl.col(col).cast(target_dtype))
        if left_cast_exprs:
            sdf_lazy = sdf_lazy.with_columns(left_cast_exprs)
        if cast_exprs:
            oldf = oldf.with_columns(cast_exprs)
        pl_how: pl_types.JoinStrategy = how
        if how == 'outer':
            pl_how = 'outer_coalesce'
        ldf = sdf_lazy.join(oldf, on=join_on, how=pl_how, nulls_equal=nulls_equal)
        fc_right = '%s_right' % FORECAST_COLUMN
        meta = sm.copy()
        ldf_cols = set(ldf.collect_schema().keys())
        if FORECAST_COLUMN in ldf_cols and fc_right in ldf_cols:
            # A *combining* rule: a result built from a forecast is a forecast. It is wrong for a
            # combiner that instead *chooses* one side's value (`coalesce_df`, `prefer_by_year`) --
            # there the discarded side contributes nothing and must not label the result. Those
            # callers rename their right-hand flag before joining so it never reaches this OR, and
            # resolve it themselves to follow the value.
            ldf = ldf.with_columns([
                pl.col(FORECAST_COLUMN).fill_null(value=False) | pl.col(fc_right).fill_null(value=False),
            ])
            ldf = ldf.drop(fc_right)
        for col in om.metric_cols:
            col_right = '%s_right' % col
            if col_right in ldf_cols:
                meta.units[col_right] = om.units[col]
            elif col in ldf_cols:
                meta.units[col] = om.units[col]

        if index_from == 'left':
            pass
        elif index_from == 'right':
            meta.primary_keys = om.primary_keys
        elif index_from == 'union':
            meta.primary_keys = list(set(sm.primary_keys) | set(om.primary_keys))
        else:
            raise ValueError("Invalid value for 'index_from'")

        out = ppl.to_ppdf(ldf.collect(), meta=meta)

        if ENABLE_DF_HOTPATH_VALIDATION:
            cat_mismatch = self.get_category_mismatch(other, out)
            if cat_mismatch:
                out._explanation.append(cat_mismatch)
        if ENABLE_DF_HOTPATH_VALIDATION and out.paths.index_has_duplicates():
            print(out)
            raise ValueError('Resulting DF has duplicated rows')
        return out

    def duplicated_index_rows(self) -> pl.DataFrame:
        df = self._df
        assert df._primary_keys
        ldf = df.lazy()
        dupes = ldf.group_by(df._primary_keys).agg(pl.count()).filter(pl.col('count') > 1).collect()
        return dupes

    def index_has_duplicates(self) -> bool:
        df = self._df
        if not df._primary_keys:
            return False
        ldf = df.lazy()
        dupes = ldf.group_by(df._primary_keys).agg(pl.count()).filter(pl.col('count') > 1).limit(1).collect()
        return len(dupes) > 0

    def cast_index_to_str(self) -> ppl.PathsDataFrame:
        df = self._df
        cast_exprs: list[pl.Expr] = []
        for col in df.dim_ids:
            if df.schema[col] != pl.Utf8:
                cast_exprs.append(pl.col(col).cast(pl.Utf8))  # noqa: PERF401
        if cast_exprs:
            df = df.with_columns(cast_exprs)
        return df

    def add_with_dims(self, odf: ppl.PathsDataFrame, how: Literal['left', 'inner', 'outer'] = 'outer') -> ppl.PathsDataFrame:
        """Add two PathsDataFrames with dimension awareness."""
        df = self._df
        if len(df.metric_cols) != 1 or len(odf.metric_cols) != 1:
            raise Exception('Currently adding only one metric column is supported.')
        val_col = df.metric_cols[0]

        if set(df.dim_ids) != set(odf.dim_ids):
            raise ValueError(f'Dimensions must match for addition: {df.dim_ids} vs {odf.dim_ids}.')

        # Ensure same unit for addition
        output_unit = df.get_unit(val_col)
        odf = odf.ensure_unit(val_col, output_unit)

        # For addition: how='outer', index_from='left' because we want all rows but not new dimensions
        jdf = df.paths.join_over_index(odf, how=how, index_from='left')

        right_col = f'{val_col}_right'
        qual_exprs = self._sum_qualifier_exprs(df, odf, val_col, val_col, right_col)
        jdf = jdf.with_columns([
            (sample_frames.fill_null(jdf, val_col, 0.0) + sample_frames.fill_null(jdf, right_col, 0.0)).alias(val_col),
            *qual_exprs,
        ])

        cols = [YEAR_COLUMN, FORECAST_COLUMN, val_col] + df.dim_ids
        jdf = jdf.select(jdf.qualified([col for col in cols if col in jdf.columns]))
        return jdf

    @staticmethod
    def _joined_qualifiers(
        left: ppl.PathsDataFrame, right: ppl.PathsDataFrame, metric: str, right_metric: str
    ) -> tuple[str | None, str | None]:
        """
        Name the two sides' qualifiers as they appear once ``left`` and ``right`` are joined.

        Decided from the frames before the join. A right-hand qualifier follows its
        metric's joined name, even when the left metric has no qualifier.
        """
        left_qual = qualifiers.qualifier_column(metric) if qualifiers.qualifier_column(metric) in left.columns else None
        right_qual = qualifiers.qualifier_column(right_metric)
        if right_qual not in right.columns:
            return left_qual, None
        if right_metric in left.columns:
            right_qual = qualifiers.qualifier_column(f'{right_metric}_right')
        return left_qual, right_qual

    def _sum_qualifier_exprs(
        self, left: ppl.PathsDataFrame, right: ppl.PathsDataFrame, val_col: str, right_metric: str, right_col: str
    ) -> list[pl.Expr]:
        """Qualifier of ``left + right``, computed before the values are replaced, if either side has one."""
        left_qual, right_qual = self._joined_qualifiers(left, right, val_col, right_metric)
        if left_qual is None and right_qual is None:
            return []
        return [
            qualifiers.combine_sum(
                qualifiers.qualifier_column(val_col),
                val_col,
                left_qual,
                right_col,
                right_qual,
                qualifiers.catalog_for_frames(left, right),
            )
        ]

    def _product_qualifier_exprs(self, left: ppl.PathsDataFrame, right: ppl.PathsDataFrame, val_col: str) -> list[pl.Expr]:
        left_qual, right_qual = self._joined_qualifiers(left, right, val_col, val_col)
        if left_qual is None and right_qual is None:
            return []
        return [
            qualifiers.combine_product(
                qualifiers.qualifier_column(val_col), left_qual, right_qual, qualifiers.catalog_for_frames(left, right)
            )
        ]

    def _choice_qualifier_exprs(
        self, left: ppl.PathsDataFrame, right: ppl.PathsDataFrame, out_col: str, right_metric: str, take_left: pl.Expr
    ) -> list[pl.Expr]:
        left_qual, right_qual = self._joined_qualifiers(left, right, out_col, right_metric)
        if left_qual is None and right_qual is None:
            return []
        return [
            qualifiers.choose(
                qualifiers.qualifier_column(out_col), take_left, left_qual, right_qual, qualifiers.catalog_for_frames(left, right)
            )
        ]

    def subtract_with_dims(self, odf: ppl.PathsDataFrame, how: Literal['left', 'inner', 'outer'] = 'outer') -> ppl.PathsDataFrame:
        """Subtract two PathsDataFrames with dimension awareness."""
        odf_neg = odf.multiply_quantity(VALUE_COLUMN, unit_registry.parse_expression('-1 * dimensionless'))
        return self._df.paths.add_with_dims(odf_neg, how=how)

    def remove_subset(self, subset: ppl.PathsDataFrame) -> ppl.PathsDataFrame:
        """Remove a declared included quantity, preserving the parent's source grade."""
        total = self._df
        if len(total.metric_cols) != 1 or len(subset.metric_cols) != 1:
            raise ValueError('remove_subset requires one metric on each side')
        metric = total.metric_cols[0]
        if subset.metric_cols[0] != metric or set(total.dim_ids) != set(subset.dim_ids):
            raise ValueError('remove_subset requires matching metric columns and dimensions')
        subset = subset.ensure_unit(metric, total.get_unit(metric))
        joined = total.paths.join_over_index(subset, how='outer', index_from='left')
        right = f'{metric}_right'
        left_value, right_value = pl.col(metric), pl.col(right).fill_null(0.0)
        if joined.filter(
            (left_value < 0)
            | (right_value < 0)
            | (right_value > left_value)
            | (left_value.is_null() & (right_value != 0))
            | left_value.is_nan()
            | right_value.is_nan()
        ).height:
            raise ValueError('remove_subset requires nonnegative quantities and a subset no larger than its parent')
        left_qual, right_qual = self._joined_qualifiers(total, subset, metric, metric)
        expressions = []
        if left_qual is not None or right_qual is not None:
            expressions.append(
                qualifiers.remove_subset(
                    qualifiers.qualifier_column(metric),
                    metric,
                    left_qual,
                    right,
                    right_qual,
                    qualifiers.catalog_for_frames(total, subset),
                )
            )
        joined = joined.with_columns((left_value - right_value).alias(metric), *expressions)
        cols = [YEAR_COLUMN, FORECAST_COLUMN, metric, *total.dim_ids]
        return joined.select(joined.qualified([col for col in cols if col in joined.columns]))

    def multiply_with_dims(
        self,
        odf: ppl.PathsDataFrame,
        how: Literal['left', 'inner', 'outer'] = 'inner',
        keep_dims: Collection[str] | None = None,
    ) -> ppl.PathsDataFrame:
        """
        Multiply two PathsDataFrames, handling dimensions and units properly.

        With ``keep_dims``, the product is summed over every dimension not in it, and the
        result equals ``multiply_with_dims(odf, how).paths.sum_over_dims(<the rest>)``. The
        sum is planned rather than done last, so the full product over all dimensions is
        never built:

        - A dimension only one operand has, and ``keep_dims`` lacks, is summed out of that
          operand before the join (Σᵤ a(u)·b = b·Σᵤ a(u)).
        - A dimension both operands have, and ``keep_dims`` lacks, can only be summed after
          the multiplication, since Σ a(x)·b(x) is not Σ a(x) · Σ b(x).

        A unique dimension takes no part in the join, so summing it first drops the same
        rows as summing it last, whatever ``how`` is. Frames with qualifier columns take the
        literal route, because a qualifier summed early is not the qualifier of the sum of
        products. See ``docs/plans/monte-carlo-uncertainty.md`` §4.
        """
        if keep_dims is None:
            return self._multiply_with_dims(odf, how)
        return self._multiply_and_sum(odf, how, set(keep_dims))

    def _multiply_and_sum(
        self, odf: ppl.PathsDataFrame, how: Literal['left', 'inner', 'outer'], keep: set[str]
    ) -> ppl.PathsDataFrame:
        df = self._df
        left_dims, right_dims = set(df.dim_ids), set(odf.dim_ids)
        dropped = (left_dims | right_dims) - keep
        if not dropped:
            return self._multiply_with_dims(odf, how)
        if df.qualifier_cols or odf.qualifier_cols:
            product = self._multiply_with_dims(odf, how)
            return product.paths.sum_over_dims([dim for dim in product.dim_ids if dim in dropped])

        left_only = sorted((left_dims - right_dims) & dropped)
        right_only = sorted((right_dims - left_dims) & dropped)
        if left_only:
            df = df.paths.sum_over_dims(left_only)
        if right_only:
            odf = odf.paths.sum_over_dims(right_only)
        product = df.paths._multiply_with_dims(odf, how)

        contracted = [dim for dim in product.dim_ids if dim in dropped]
        if contracted:
            product = product.paths.sum_over_dims(contracted)
        # A sum skips nulls and gives 0 for a group with no values, so the literal route
        # never returns a null once anything was summed. A product computed after an early
        # sum can still be null, where its other factor is.
        val_col = product.metric_cols[0]
        meta = product.get_meta()
        out = product.with_columns(sample_frames.fill_null(product, val_col, 0.0)).sort(meta.primary_keys)
        return ppl.to_ppdf(out, meta=meta)

    def _multiply_with_dims(self, odf: ppl.PathsDataFrame, how: Literal['left', 'inner', 'outer']) -> ppl.PathsDataFrame:
        df = self._df
        if len(df.metric_cols) != 1 or len(odf.metric_cols) != 1:
            raise Exception('Currently multiplying only one metric column is supported.')
        val_col = df.metric_cols[0]

        left_unit = df.get_unit(val_col)
        right_unit = odf.get_unit(val_col)
        output_unit = left_unit * right_unit
        meta = df.get_meta()
        all_dims = list(set(df.dim_ids) | set(odf.dim_ids)) + [YEAR_COLUMN]

        # For multiplication: how='inner', index_from='union' to ensure both factors and include all dimensions
        jdf = df.paths.join_over_index(odf, how=how, index_from='union')

        jdf = jdf.with_columns([
            ppl.keep_null_rows_of(jdf, pl.col(val_col) * pl.col(f'{val_col}_right'), [val_col, f'{val_col}_right']).alias(
                val_col
            ),  # null factor must give null
            *self._product_qualifier_exprs(df, odf, val_col),
        ])

        new_units = meta.units.copy()
        new_units[val_col] = output_unit

        cols = [FORECAST_COLUMN, val_col, qualifiers.qualifier_column(val_col)] + all_dims
        jdf = jdf.select([col for col in cols if col in jdf.columns])

        new_meta = ppl.DataFrameMeta(primary_keys=all_dims, units=new_units)
        out = ppl.to_ppdf(jdf, meta=new_meta)

        return out

    def divide_with_dims(self, odf: ppl.PathsDataFrame, how: Literal['left', 'inner', 'outer'] = 'inner') -> ppl.PathsDataFrame:
        """Divide two PathsDataFrames, handling dimensions and units properly."""
        df = self._df
        if len(df.metric_cols) != 1 or len(odf.metric_cols) != 1:
            raise Exception('Currently dividing only one metric column is supported.')
        val_col = df.metric_cols[0]

        left_unit = df.get_unit(val_col)
        right_unit = odf.get_unit(val_col)
        output_unit = cast('Unit', left_unit / right_unit)
        meta = df.get_meta()
        all_dims = list(set(df.dim_ids) | set(odf.dim_ids)) + [YEAR_COLUMN]

        jdf = df.paths.join_over_index(odf, how=how, index_from='union')

        jdf = jdf.with_columns([
            ppl.keep_null_rows_of(jdf, pl.col(val_col) / pl.col(f'{val_col}_right'), [val_col, f'{val_col}_right']).alias(
                val_col
            ),
            *self._product_qualifier_exprs(df, odf, val_col),
        ])

        new_units = meta.units.copy()
        new_units[val_col] = output_unit

        cols = [FORECAST_COLUMN, val_col, qualifiers.qualifier_column(val_col)] + all_dims
        jdf = jdf.select([col for col in cols if col in jdf.columns])

        new_meta = ppl.DataFrameMeta(primary_keys=all_dims, units=new_units)
        out = ppl.to_ppdf(jdf, meta=new_meta)

        return out

    def complement_index_from(self, odf: ppl.PathsDataFrame, fill_value: float = 1.0) -> ppl.PathsDataFrame:
        """
        Add rows for index combinations ``odf`` has and this frame lacks, valued ``fill_value``.

        This is what makes a *partial* factor safe to multiply with. ``multiply_with_dims``
        joins inner, so a factor that names only some of the target's categories deletes the
        rest; complementing it with unity first turns "category not named" from *deleted* into
        *untouched*, which is what a factor covering part of a table means.

        Only whole rows are added. A row that exists here with a null value is left alone: a
        null factor is an unknown value, which is not the same as a category the factor does
        not speak about, and only the second is filled.

        The complement runs over the index columns the two frames share. Index columns unique
        to this frame are carried onto the new rows by cross product, so a factor keyed by
        (carrier, scenario) complemented from a target keyed by carrier gains the missing
        carriers under every scenario it already has.
        """
        df = self._df
        shared = [col for col in df.primary_keys if col in odf.primary_keys]
        if not shared:
            raise Exception('Cannot complement over a shared index: %s vs %s' % (df.primary_keys, odf.primary_keys))

        val_col = df.metric_cols[0]
        missing = odf.select(shared).unique().join(df.select(shared).unique(), on=shared, how='anti')
        if missing.height == 0:
            return df

        extra = [col for col in df.primary_keys if col not in shared]
        if extra:
            missing = missing.join(df.select(extra).unique(), how='cross')

        if FORECAST_COLUMN in odf.columns:
            flags = odf.group_by(shared).agg(pl.col(FORECAST_COLUMN).max())
            missing = missing.join(flags, on=shared, how='left')
        if FORECAST_COLUMN in df.columns and FORECAST_COLUMN not in missing.columns:
            missing = missing.with_columns(pl.lit(value=False).alias(FORECAST_COLUMN))
        if FORECAST_COLUMN in missing.columns:
            missing = missing.with_columns(pl.col(FORECAST_COLUMN).fill_null(value=False))

        missing = missing.with_columns(sample_frames.constant(fill_value, df.schema[val_col]).alias(val_col))
        # A category the factor does not speak about has no qualifier: nobody said anything about it.
        missing = missing.with_columns([pl.lit(None, dtype=df.schema[qual]).alias(qual) for qual in df.qualifier_cols.values()])
        out = pl.concat([pl.DataFrame(df), missing.select(df.columns)], how='vertical')
        return ppl.to_ppdf(out, meta=df.get_meta())

    def add_df(self, odf: ppl.PathsDataFrame, how: Literal['left', 'outer'] = 'left') -> ppl.PathsDataFrame:
        df = self._df
        if len(self._df.metric_cols) != 1 or len(odf.metric_cols) != 1:
            raise Exception('Currently adding only one metric column is supported')
        out_col = df.metric_cols[0]
        input_col = odf.metric_cols[0]
        odf = odf.ensure_unit(input_col, df.get_unit(out_col)).rename({input_col: '_Right'})
        qual_exprs = self._sum_qualifier_exprs(df, odf, out_col, '_Right', '_Right')
        df = df.paths.join_over_index(odf, how=how)
        expr = (sample_frames.fill_null(df, out_col, 0.0) + sample_frames.fill_null(df, '_Right', 0.0)).alias(out_col)
        df = df.with_columns(expr, *qual_exprs).drop('_Right')
        return df

    # TODO Streamline add_with_dims, multiply_with_dims, add_df, and coalesce_df
    def coalesce_df(
        self, odf: ppl.PathsDataFrame, how: Literal['left', 'outer'] = 'outer', debug: bool = False, id: str = ''
    ) -> ppl.PathsDataFrame:
        df = self._df
        if len(self._df.metric_cols) != 1 or len(odf.metric_cols) != 1:
            raise Exception('Currently coalescing only one metric column is supported')
        out_col = df.metric_cols[0]
        input_col = odf.metric_cols[0]
        odf = odf.ensure_unit(input_col, df.get_unit(out_col)).rename({input_col: '_Right'})
        # Take the flag out of `join_over_index`'s reach: its OR is a *combining* rule, right for
        # a sum and wrong here, where the losing side contributes nothing to the value but would
        # still contaminate its label. Resolved below, per row, to follow the value.
        both_have_forecast = FORECAST_COLUMN in df.columns and FORECAST_COLUMN in odf.columns
        if both_have_forecast:
            odf = odf.rename({FORECAST_COLUMN: '_RightForecast'})
        qual_exprs = self._choice_qualifier_exprs(df, odf, out_col, '_Right', pl.col(out_col).is_not_null())
        df = df.paths.join_over_index(odf, how=how)
        if debug:
            print(f"In node {id}, column '{out_col}' is prioritised over '_Right' if available.")
            print(df)
        if any(isinstance(df.schema[col], pl.Array) for col in (out_col, '_Right')):
            exprs = [pl.lit(sample_frames.coalesce_samples(df, out_col, '_Right')).alias(out_col)]
        else:
            exprs = [pl.coalesce([pl.col(out_col), pl.col('_Right')]).alias(out_col)]
        exprs.extend(qual_exprs)
        if both_have_forecast:
            # One `with_columns`, so both expressions read the pre-join values of `out_col`:
            # the flag is chosen by which side *supplied* the value, before the value is replaced.
            exprs.append(
                pl
                .when(pl.col(out_col).is_not_null())
                .then(pl.col(FORECAST_COLUMN))
                .otherwise(pl.col('_RightForecast'))
                .fill_null(value=False)
                .alias(FORECAST_COLUMN),
            )
        df = df.with_columns(exprs).drop('_Right')
        if both_have_forecast:
            df = df.drop('_RightForecast')
        return df

    def _reported_flags(self, metric_col: str) -> pl.Expr | None:
        """Return the reporting flag, if the frame has one that says anything."""
        qual = self._df.qualifier_cols.get(metric_col)
        if qual is None:
            return None
        reported = pl.col(qual).struct.field(qualifiers.REPORTED).struct.field(qualifiers.ANY)
        if self._df.select(reported.is_not_null().any()).item() is not True:
            return None
        return reported

    def prefer_by_year(self, odf: ppl.PathsDataFrame, coverage: ppl.PathsDataFrame | None = None) -> ppl.PathsDataFrame:
        """
        Take this frame's values for every year it covers, and ``odf``'s values for the years it does not.

        The choice is made per year and for the frame as a whole: a year this frame covers is
        served entirely from this frame, a year it does not cover entirely from ``odf``. One
        year therefore never mixes the two sources.

        That granularity is the point. A city moves from national default statistics to its
        own data collection one reporting year at a time, so the source has to be chosen per
        year rather than once for the whole series. Within a year the city's own data stands
        alone: a combination it left empty is a gap in the city's data, to be reported as
        missing, not something to backfill from the default -- filling it would produce a
        balance that is partly one source and partly the other with no way to tell which.

        Where each field is a separate entry that may come from either source, use
        :meth:`prefer_by_cell` instead.

        Which years this frame covers is read, in order of preference:

        - from ``coverage``, a frame of flags -- a year is covered when any of its values is
          non-null and non-zero;
        - from this frame's qualifier, when it says which values were ``reported``: a year is
          covered when any of its values was. Zero-filling, interpolation and extension mark the
          values they make up (see ``common.qualifiers``), so an empty template zero-filled to
          make the node compute still covers no year at all;
        - from this frame's own non-null values, which is correct only for a frame whose gaps
          are still genuine nulls.

        Without the qualifier a filled frame no longer says which years the city actually
        supplied, and would claim to cover every year and silence the default entirely. That is
        what ``coverage`` was for: a ``DataAvailabilityNode`` reading the same dataset, before
        any of the filling happens.

        The chosen value's qualifier comes with it, so a year served from the default carries
        the default's grade.

        A frame that covers no years yields ``odf`` unchanged. Rows left null by the choice are
        dropped, so a combination with no value behaves the same way as one that was never in
        the data.
        """
        df = self._df
        if len(df.metric_cols) != 1 or len(odf.metric_cols) != 1:
            raise Exception('prefer_by_year() supports a single metric column')
        out_col = df.metric_cols[0]
        input_col = odf.metric_cols[0]
        odf = odf.ensure_unit(input_col, df.get_unit(out_col)).rename({input_col: '_Fallback'})

        if coverage is not None:
            if len(coverage.metric_cols) != 1:
                raise Exception('prefer_by_year() coverage must have a single metric column')
            flag_col = coverage.metric_cols[0]
            covered = coverage.filter(pl.col(flag_col).is_not_null() & (pl.col(flag_col) != 0))[YEAR_COLUMN].unique()
        elif (reported := self._reported_flags(out_col)) is not None:
            covered = df.filter(reported.fill_null(value=False))[YEAR_COLUMN].unique()
        else:
            covered = df.filter(pl.col(out_col).is_not_null())[YEAR_COLUMN].unique()

        if len(covered) == 0:
            return odf.rename({'_Fallback': out_col})
        if set(df.dim_ids) != set(odf.dim_ids):
            raise ValueError(f'Dimensions must match for prefer_by_year(): {df.dim_ids} vs {odf.dim_ids}.')

        # Keep the flag away from `join_over_index`'s OR, which would mark a covered year as
        # forecast whenever the fallback is one. The year is served entirely from one frame, so
        # its flag comes wholesale from that frame too.
        both_have_forecast = FORECAST_COLUMN in df.columns and FORECAST_COLUMN in odf.columns
        if both_have_forecast:
            odf = odf.rename({FORECAST_COLUMN: '_FallbackForecast'})
        is_covered = pl.col(YEAR_COLUMN).is_in(covered.implode())
        qual_exprs = self._choice_qualifier_exprs(df, odf, out_col, '_Fallback', is_covered)
        df = df.paths.join_over_index(odf, how='outer')
        exprs = [
            pl.when(is_covered).then(pl.col(out_col)).otherwise(pl.col('_Fallback')).alias(out_col),
            *qual_exprs,
        ]
        if both_have_forecast:
            exprs.append(
                pl
                .when(is_covered)
                .then(pl.col(FORECAST_COLUMN))
                .otherwise(pl.col('_FallbackForecast'))
                .fill_null(value=False)
                .alias(FORECAST_COLUMN),
            )
        df = df.with_columns(exprs).drop('_Fallback')
        if both_have_forecast:
            df = df.drop('_FallbackForecast')
        return df.filter(pl.col(out_col).is_not_null())

    def prefer_by_cell(self, odf: ppl.PathsDataFrame, coverage: ppl.PathsDataFrame) -> ppl.PathsDataFrame:
        """
        Take this frame's value in every cell ``coverage`` marks, and ``odf``'s value in every other cell.

        The cell-level counterpart of :meth:`prefer_by_year`, for an input form whose fields come
        pre-filled with a default: a value the city enters overwrites that one field and leaves
        every other field on its default. A cell is a year together with the categories of
        ``coverage``'s dimensions, which must be a subset of this frame's. A coverage frame with
        fewer dimensions marks a whole block: coverage by vehicle class and fuel, applied to a
        frame that is also split by road category, covers that class and fuel on every road
        category.

        ``coverage`` is required rather than read from this frame's values, for the reason
        :meth:`prefer_by_year` gives: by the time an own-data frame reaches a formula it may have
        been zero-filled, and a filled zero cannot be told apart from an entered one. A cell is
        covered when its flag is non-null and non-zero, so a ``DataAvailabilityNode`` reading the
        same dataset is the natural coverage.

        The Forecast flag follows the value, cell by cell. Cells left null by the choice are
        dropped, as in :meth:`prefer_by_year`.
        """
        df = self._df
        if len(df.metric_cols) != 1 or len(odf.metric_cols) != 1:
            raise Exception('prefer_by_cell() supports a single metric column')
        if len(coverage.metric_cols) != 1:
            raise Exception('prefer_by_cell() coverage must have a single metric column')
        if set(df.dim_ids) != set(odf.dim_ids):
            raise ValueError(f'Dimensions must match for prefer_by_cell(): {df.dim_ids} vs {odf.dim_ids}.')
        extra_dims = set(coverage.dim_ids) - set(df.dim_ids)
        if extra_dims:
            raise ValueError(f'prefer_by_cell() coverage has dimensions the data does not: {sorted(extra_dims)}')
        out_col = df.metric_cols[0]
        input_col = odf.metric_cols[0]
        odf = odf.ensure_unit(input_col, df.get_unit(out_col)).rename({input_col: '_Fallback'})

        flag_col = coverage.metric_cols[0]
        cov_keys = [YEAR_COLUMN, *coverage.dim_ids]
        covered_cells = pl.DataFrame(coverage).filter(pl.col(flag_col).is_not_null() & (pl.col(flag_col) != 0))
        covered_cells = covered_cells.select(
            [pl.col(YEAR_COLUMN), *[pl.col(d).cast(pl.Utf8) for d in coverage.dim_ids]],
        ).unique()
        covered_cells = covered_cells.with_columns(pl.lit(value=True).alias('_Covered'))

        # As in prefer_by_year, the flag stays out of `join_over_index`'s OR and is chosen per cell.
        both_have_forecast = FORECAST_COLUMN in df.columns and FORECAST_COLUMN in odf.columns
        if both_have_forecast:
            odf = odf.rename({FORECAST_COLUMN: '_FallbackForecast'})
        df = df.paths.join_over_index(odf, how='outer')
        meta = df.get_meta()
        joined = pl.DataFrame(df)
        dim_types = {d: joined.schema[d] for d in coverage.dim_ids}
        covered_cells = covered_cells.with_columns([pl.col(d).cast(t) for d, t in dim_types.items()])
        joined = joined.join(covered_cells, on=cov_keys, how='left').with_columns(pl.col('_Covered').fill_null(value=False))
        is_covered = pl.col('_Covered')
        qual_exprs = self._choice_qualifier_exprs(self._df, odf, out_col, '_Fallback', is_covered)
        exprs = [
            pl.when(is_covered).then(pl.col(out_col)).otherwise(pl.col('_Fallback')).alias(out_col),
            *qual_exprs,
        ]
        if both_have_forecast:
            exprs.append(
                pl
                .when(is_covered)
                .then(pl.col(FORECAST_COLUMN))
                .otherwise(pl.col('_FallbackForecast'))
                .fill_null(value=False)
                .alias(FORECAST_COLUMN),
            )
        # Drop the temporary metric through PathsDataFrame so its qualifier is
        # removed too; leaving it behind breaks a surrounding source choice.
        out = ppl.to_ppdf(joined.with_columns(exprs), meta=meta).drop(['_Fallback', '_Covered'])
        if both_have_forecast:
            out = out.drop('_FallbackForecast')
        return out.filter(pl.col(out_col).is_not_null())

    def split_categories(self, reference: ppl.PathsDataFrame, dim: str, groups: dict[str, list[str]]) -> ppl.PathsDataFrame:
        """
        Split each aggregate category of ``dim`` into its member categories, in the proportions of ``reference``.

        ``groups`` maps an aggregate category to its members, e.g. ``{'diesel': ['diesel',
        'biodiesel']}`` for a measured diesel figure that includes the biodiesel blend. A row of an
        aggregate category becomes one row per member, each carrying the aggregate's value times
        that member's share of the group total in ``reference`` for the same year and other
        categories. Where the reference has no positive total for the group, the whole value goes
        to the first member, which is meant to be the aggregate's own fossil category. Rows of
        categories that are not an aggregate pass through unchanged, and cells that end up
        appearing twice are summed.

        An aggregate is split only where the data does not give its members itself: where a row of
        another member has a non-zero value for the same year and other categories, the aggregate
        row is taken to be that first member alone and passes through. A city that enters diesel
        and biodiesel separately has entered fossil diesel, and splitting it again would count the
        blend twice.

        ``reference`` must have ``dim`` and may lack other dimensions of this frame; its
        proportions then apply across them. Mileage by vehicle class and road category, say,
        splits energy that is also broken down by fuel.
        """
        df = self._df
        if len(df.metric_cols) != 1 or len(reference.metric_cols) != 1:
            raise Exception('split_categories() supports a single metric column')
        if dim not in df.dim_ids:
            raise ValueError(f'split_categories(): the data has no dimension {dim}')
        if dim not in reference.dim_ids or not set(reference.dim_ids) <= set(df.dim_ids):
            raise ValueError(
                f'split_categories() reference dimensions {reference.dim_ids} must include {dim} '
                f'and be a subset of the data dimensions {df.dim_ids}'
            )
        val_col = df.metric_cols[0]
        ref_col = reference.metric_cols[0]
        meta = df.get_meta()
        other_keys = [YEAR_COLUMN, *[d for d in df.dim_ids if d != dim]]
        ref_keys = [YEAR_COLUMN, *[d for d in reference.dim_ids if d != dim]]

        member_rows = [(agg, member) for agg, members in groups.items() for member in members]
        mapping = pl.DataFrame(
            {'_Agg': [r[0] for r in member_rows], dim: [r[1] for r in member_rows]},
            schema={'_Agg': pl.Utf8, dim: pl.Utf8},
        )
        ref = pl.DataFrame(reference).select([
            *[pl.col(k).cast(pl.Utf8) if k != YEAR_COLUMN else pl.col(k) for k in ref_keys],
            pl.col(dim).cast(pl.Utf8),
            pl.col(ref_col).alias('_Ref'),
        ])
        shares = mapping.join(ref, on=dim, how='inner')
        shares = shares.with_columns(pl.col('_Ref').sum().over([*ref_keys, '_Agg']).alias('_Total'))
        # Only groups with a positive reference total give proportions. Everything else -- a zero
        # total, or no reference row at all -- falls to the first member below, whether or not
        # the reference mentions that member.
        shares = (
            shares
            .filter(pl.col('_Total') > 0)
            .with_columns((pl.col('_Ref') / pl.col('_Total')).alias('_Share'))
            .select([*ref_keys, '_Agg', dim, '_Share'])
        )
        # The first member always keeps a row, with what the split gives it -- 0 where the
        # reference puts nothing there -- so that a consumer selecting it finds the cell rather
        # than an empty frame.
        firsts = pl.DataFrame(
            {'_Agg': list(groups.keys()), dim: [members[0] for members in groups.values()]},
            schema={'_Agg': pl.Utf8, dim: pl.Utf8},
        )
        missing_firsts = (
            shares
            .select([*ref_keys, '_Agg'])
            .unique()
            .join(firsts, on='_Agg', how='inner')
            .join(shares.select([*ref_keys, '_Agg', dim]), on=[*ref_keys, '_Agg', dim], how='anti')
            .with_columns(pl.lit(0.0).alias('_Share'))
            .select([*ref_keys, '_Agg', dim, '_Share'])
        )
        shares = pl.concat([shares, missing_firsts], how='vertical')

        data = pl.DataFrame(df)
        key_types = {k: data.schema[k] for k in [*other_keys, dim] if k != YEAR_COLUMN}
        data = data.with_columns([pl.col(k).cast(pl.Utf8) for k in key_types])
        # (other keys, aggregate) pairs whose data already names another member with a value.
        other_members = pl.DataFrame(
            {
                '_Agg': [agg for agg, members in groups.items() for m in members[1:]],
                dim: [m for members in groups.values() for m in members[1:]],
            },
            schema={'_Agg': pl.Utf8, dim: pl.Utf8},
        )
        given = (
            data
            .filter(pl.col(val_col).is_not_null() & (pl.col(val_col) != 0))
            .join(other_members, on=dim, how='inner')
            .select([*other_keys, '_Agg'])
            .unique()
            .with_columns(pl.lit(value=True).alias('_Given'))
        )
        data = (
            data
            .with_columns(pl.when(pl.col(dim).is_in(list(groups.keys()))).then(pl.col(dim)).alias('_Agg'))
            .join(given, on=[*other_keys, '_Agg'], how='left', nulls_equal=False)
            .with_columns(pl.col('_Given').fill_null(value=False))
        )
        is_agg = pl.col('_Agg').is_not_null() & ~pl.col('_Given')
        passthrough = data.filter(~is_agg).drop(['_Agg', '_Given'])
        to_split = data.filter(is_agg).drop([dim, '_Given'])
        split = to_split.join(shares, on=[*ref_keys, '_Agg'], how='left')
        # A year the reference does not reach still has to keep its value: whole, on the first member.
        first_member = pl.col('_Agg').replace_strict({agg: members[0] for agg, members in groups.items()})
        split = split.with_columns(
            pl.coalesce([pl.col(dim), first_member]).alias(dim),
            pl.col('_Share').fill_null(1.0),
        )
        split = split.with_columns((pl.col(val_col) * pl.col('_Share')).alias(val_col)).drop(['_Agg', '_Share'])
        combined = pl.concat([passthrough, split.select(passthrough.columns)], how='vertical')
        combined = combined.with_columns([pl.col(k).cast(t) for k, t in key_types.items()])
        return ppl.to_ppdf(combined.select(df.columns), meta=meta).paths.sum_over_dims([])

    def compare_df(  # Based on add_with_dims
        self,
        odf: ppl.PathsDataFrame,
        how: Literal['left', 'inner', 'outer'] = 'outer',  # TODO Should this rather be inner?
        op: Literal['eq', 'ne', 'gt', 'ge', 'lt', 'le'] = 'eq',
    ) -> ppl.PathsDataFrame:
        """Add two PathsDataFrames with dimension awareness."""
        df = self._df
        if len(df.metric_cols) != 1 or len(odf.metric_cols) != 1:
            raise Exception('Currently adding only one metric column is supported.')
        val_col = df.metric_cols[0]

        if set(df.dim_ids) != set(odf.dim_ids):
            raise ValueError(f'Dimensions must match for comparison: {df.dim_ids} vs {odf.dim_ids}.')

        # Ensure same unit for comparison
        output_unit = df.get_unit(val_col)
        odf = odf.ensure_unit(val_col, output_unit)

        # For comparison: how='outer', index_from='left' because we want all rows but not new dimensions
        jdf = df.paths.join_over_index(odf, how=how, index_from='left')
        right_col = pl.col(f'{val_col}_right')
        opfunc = {
            'eq': pl.col(val_col).eq(right_col),
            'ne': pl.col(val_col).ne(right_col),
            'gt': pl.col(val_col).gt(right_col),
            'ge': pl.col(val_col).ge(right_col),
            'lt': pl.col(val_col).lt(right_col),
            'le': pl.col(val_col).le(right_col),
        }
        if op not in opfunc:
            raise ValueError(f'Invalid operation: {op}')
        expr = opfunc[op]
        jdf = jdf.with_columns(expr.cast(pl.Float64).alias(val_col))

        cols = [YEAR_COLUMN, FORECAST_COLUMN, val_col] + df.dim_ids
        jdf = jdf.select([col for col in cols if col in jdf.columns])

        # Comparison results are boolean, so set unit to dimensionless
        jdf = jdf.set_unit(val_col, 'dimensionless', force=True)

        return jdf

    def concat_vertical(self, other: ppl.PathsDataFrame) -> ppl.PathsDataFrame:
        df, other = _with_shared_qualifiers(self._df, other)
        df_cols = set(df.columns)
        other_cols = set(other.columns)
        if df_cols != other_cols:
            raise Exception('Mismatching columns: %s vs. %s' % (df_cols, other_cols))
        cast_exprs = []
        for col in df_cols:
            if df.schema[col] != other.schema[col]:
                cast_exprs.append(pl.col(col).cast(df.schema[col], strict=True))
            unit = df._units.get(col)
            if unit:
                other_unit = other._units.get(col)
                if other_unit != unit:
                    raise Exception("Unit mismatch in column '%s': %s vs. %s" % (col, unit, other_unit))

        if cast_exprs:
            other = other.with_columns(cast_exprs)

        meta = df.get_meta()
        zdf = pl.concat([df, other.select(df.columns)], how='vertical')
        df = ppl.to_ppdf(zdf, meta=meta)

        if df._primary_keys:
            dupes = (
                df.lazy().group_by(df._primary_keys).agg(pl.len().alias('count')).filter(pl.col('count') > 1).limit(10).collect()
            )
            if len(dupes) > 0:
                raise Exception('Concatenation resulted in duplicated index rows:\n%s' % dupes)

        return df

    def add_sum_column(self, metric_col: str, output_col: str, over_dims: list[str] | None = None) -> ppl.PathsDataFrame:
        df = self._df
        if over_dims is None:
            over_dims = df.dim_ids
        sdf = df.select_metrics([metric_col]).paths.sum_over_dims(over_dims)
        sdf = sdf.rename({metric_col: output_col})
        df = df.paths.join_over_index(sdf)
        return df

    def calculate_shares(self, metric_col: str, output_col: str, over_dims: list[str] | None = None) -> ppl.PathsDataFrame:
        df = self._df
        df = df.paths.add_sum_column(metric_col, '_Sum', over_dims=over_dims)
        df = df.divide_cols([metric_col, '_Sum'], output_col)
        df = df.drop('_Sum')
        return df

    def print_year(self, year: int | list[int]):
        if not isinstance(year, list | tuple):
            year = [year]
        df = self._df.filter(pl.col(YEAR_COLUMN).is_in(year))
        print(df)

    def get_last_historical_year(self) -> int | None:
        df = self._df
        max_year = df.filter(~pl.col(FORECAST_COLUMN))[YEAR_COLUMN].max()
        if not max_year:
            return None
        assert isinstance(max_year, int)
        return max_year

    # ----------------- Standard PathsDataFrame unary operations with only node parameter

    def _absolute(self, df: ppl.PathsDataFrame, _context: Context) -> ppl.PathsDataFrame:
        return df.with_columns(pl.col(VALUE_COLUMN).abs().alias(VALUE_COLUMN))

    # Copied from gpc.DatasetNode
    def _add_missing_years(self, df: ppl.PathsDataFrame, _context: Context) -> ppl.PathsDataFrame:
        # Add forecast column if needed.
        if FORECAST_COLUMN not in df.columns:
            df = df.with_columns(pl.lit(value=False).alias(FORECAST_COLUMN))

        # Add missing years and interpolate missing values.
        df = df.paths.to_wide()
        yearrange = range(df[YEAR_COLUMN].min(), (df[YEAR_COLUMN].max() + 1))  # type: ignore
        nullcount = df.null_count().sum_horizontal()[0]
        if not nullcount and any(sample_frames.has_null_samples(df, col) for col in df.columns):
            nullcount = 1

        unique_years = df[YEAR_COLUMN].n_unique()
        missing_years = unique_years < len(yearrange)
        # The legacy join can reorder noncanonical input before interpolation.
        # Only elide it for an already sorted, unique year index.
        canonical_years = df[YEAR_COLUMN].is_sorted() and unique_years == len(df)
        if missing_years or (nullcount > 0 and not canonical_years):
            yeardf = ppl.PathsDataFrame({YEAR_COLUMN: yearrange})
            yeardf._units = {}
            yeardf._primary_keys = [YEAR_COLUMN]

            df = df.paths.join_over_index(yeardf, how='outer')
        if missing_years or nullcount > 0:
            # Each series is independent. Evaluate all fills together, and avoid
            # rebuilding the year index when only values are missing.
            value_cols = [col for col in df.columns if col not in (YEAR_COLUMN, FORECAST_COLUMN)]
            df = df.with_columns(
                *[
                    pl.lit(sample_frames.interpolate_then_backfill(df, col)).alias(col)
                    if isinstance(df.schema[col], pl.Array)
                    else pl.col(col).interpolate().fill_null(strategy='backward')
                    for col in value_cols
                ],
                pl.col(FORECAST_COLUMN).fill_null(strategy='backward'),
            )

        df = df.paths.to_narrow()
        return df

    def _arithmetic_inverse(self, df: ppl.PathsDataFrame, _context: Context) -> ppl.PathsDataFrame:
        return df.multiply_quantity(VALUE_COLUMN, unit_registry.parse_expression('-1 * dimensionless'))

    def _bring_to_maximum_historical_year(self, df: ppl.PathsDataFrame, context: Context) -> ppl.PathsDataFrame:
        max_year = context.instance.maximum_historical_year
        if max_year is None:
            return df
        is_forecast = False
        df = df.with_columns(
            pl
            .when(pl.col(YEAR_COLUMN) <= max_year)
            .then(pl.lit(is_forecast))
            .otherwise(pl.col(FORECAST_COLUMN))  # TODO do we want to keep existing forecast years?
            .alias(FORECAST_COLUMN)
        )
        return df

    def _bring_to_reference_year(self, df: ppl.PathsDataFrame, context: Context) -> ppl.PathsDataFrame:
        ref_year = context.instance.reference_year
        return df.with_columns((pl.col(YEAR_COLUMN) > ref_year).alias(FORECAST_COLUMN))

    def _complement(self, df: ppl.PathsDataFrame, _context: Context) -> ppl.PathsDataFrame:
        u = df.get_unit(VALUE_COLUMN)
        if not u.is_compatible_with('dimensionless'):
            raise ValueError(f'The unit is {u} but it must be compatible with dimensionless for taking complement.')
        # if node.quantity not in ['fraction', 'probability']:
        #     logger.warning(
        #         f"The quantity for taking complement should be fraction or probability. Are you operating with node {node.id}?"
        #     )
        df = df.ensure_unit(VALUE_COLUMN, unit='dimensionless')
        return df.with_columns((pl.lit(1.0) - pl.col(VALUE_COLUMN)).alias(VALUE_COLUMN))

    def _complement_cumulative_product(self, df: ppl.PathsDataFrame, _context: Context) -> ppl.PathsDataFrame:
        return df.cumprod(VALUE_COLUMN, complement=True)

    def _cumulative(self, df: ppl.PathsDataFrame, _context: Context) -> ppl.PathsDataFrame:
        return df.cumulate(VALUE_COLUMN)

    def _cumulative_product(self, df: ppl.PathsDataFrame, _context: Context) -> ppl.PathsDataFrame:
        return df.cumprod(VALUE_COLUMN)

    def _difference(self, df: ppl.PathsDataFrame, _context: Context) -> ppl.PathsDataFrame:
        return df.diff(VALUE_COLUMN)

    def _drop_infs(self, df: ppl.PathsDataFrame, _context: Context) -> ppl.PathsDataFrame:
        """Drop Inf cells in long format."""
        assert isinstance(df, ppl.PathsDataFrame)
        return df.filter(pl.col(VALUE_COLUMN).is_finite())

    def _drop_nans(self, df: ppl.PathsDataFrame, _context: Context) -> ppl.PathsDataFrame:
        """Drop NaN cells in long format."""
        assert isinstance(df, ppl.PathsDataFrame)
        return df.filter(pl.col(VALUE_COLUMN).is_not_nan())

    def _drop_unnecessary_levels(self, df: ppl.PathsDataFrame, _context: Context) -> ppl.PathsDataFrame:
        """Drop empty dimensions."""
        metric_cols = list(df.get_meta().units.keys())

        # Only drop rows where all metric columns are null
        if metric_cols:
            null_condition = pl.lit(True)  # noqa: FBT003
            for col in metric_cols:
                null_condition = null_condition & pl.col(col).is_null()
            df = df.filter(~null_condition)

        null_cols = [col for col in df.columns if df[col].null_count() == len(df)]
        df = df.drop(null_cols)
        return df

    def _drop_zeros(self, df: ppl.PathsDataFrame, _context: Context) -> ppl.PathsDataFrame:
        """Drop zero value cells in long format."""
        assert isinstance(df, ppl.PathsDataFrame)
        return df.filter(pl.col(VALUE_COLUMN) != 0.0)

    def _empty_to_zero(self, df: ppl.PathsDataFrame, _context: Context) -> ppl.PathsDataFrame:
        """
        Replace missing values in every metric column with zero (float NaN and null).

        With dimensions, sparse gaps only appear in wide form: round-trip via
        :meth:`to_wide` → fill → :meth:`to_narrow` so implicit wide nulls become explicit
        zeros in long format.
        """
        assert isinstance(df, ppl.PathsDataFrame)
        # Nothing to fill, and the wide round trip would drop the metric columns of a frame
        # without rows: to_wide() names them after the categories present, and there are none.
        if not df.metric_cols or df.is_empty():
            return df
        if df.dim_ids:
            wide = df.paths.to_wide()
            filled = wide.paths._fill_metrics_nan_null_zero()
            return filled.paths.to_narrow()
        return df.paths._fill_metrics_nan_null_zero()

    def _exponential(self, df: ppl.PathsDataFrame, _context: Context) -> ppl.PathsDataFrame:
        df = df.ensure_unit(VALUE_COLUMN, 'dimensionless')
        return df.with_columns(pl.col(VALUE_COLUMN).exp().alias(VALUE_COLUMN))

    def _expectation(self, df: ppl.PathsDataFrame, _context: Context) -> ppl.PathsDataFrame:
        if UNCERTAINTY_COLUMN in df.columns:
            meta = df.get_meta()
            cols = [col for col in df.primary_keys if col != UNCERTAINTY_COLUMN]
            dfp = df.group_by(cols, maintain_order=True).agg([
                pl.col(VALUE_COLUMN).mean().alias(VALUE_COLUMN),
                pl.col(FORECAST_COLUMN).any().alias(FORECAST_COLUMN),
            ])
            dfp = dfp.with_columns(pl.lit('expectation').alias(UNCERTAINTY_COLUMN))
            df = ppl.to_ppdf(dfp, meta)
        return df

    def _extend_all(self, df: ppl.PathsDataFrame, context: Context) -> ppl.PathsDataFrame:
        out = self._linear_interpolate(df, context)
        out = self._extend_to_history(out, context)
        out = self._extend_forecast_values(out, context)
        return self._bring_to_maximum_historical_year(out, context)

    def _extend_both_ways(self, df: ppl.PathsDataFrame, context: Context) -> ppl.PathsDataFrame:
        out = self._extend_to_history(df, context)
        out = self._extend_forecast_values(out, context)
        return self._bring_to_maximum_historical_year(out, context)

    def _extend_forecast_values(self, df: ppl.PathsDataFrame, context: Context) -> ppl.PathsDataFrame:
        from nodes.calc import extend_last_forecast_value_pl

        end_year = context.instance.model_end_year
        return extend_last_forecast_value_pl(df, end_year)

    def _extend_to_history(self, df: ppl.PathsDataFrame, context: Context) -> ppl.PathsDataFrame:
        from nodes.calc import extend_to_history_pl

        start_year = context.instance.minimum_historical_year
        return extend_to_history_pl(df, start_year)

    def _extend_values(self, df: ppl.PathsDataFrame, context: Context) -> ppl.PathsDataFrame:
        from nodes.calc import extend_last_historical_value_pl

        end_year = context.instance.model_end_year
        return extend_last_historical_value_pl(df, end_year)

    def _extrapolate(self, df: ppl.PathsDataFrame, _context: Context) -> ppl.PathsDataFrame:
        """Replace NaNs and Nulls by extrapolating from existing values in wide format."""
        df = df.paths.to_wide()
        df = df.with_columns([
            pl
            .col(col)
            .map_elements(lambda x: None if (x is not None and np.isnan(x)) else x, return_dtype=pl.Float64)
            .interpolate(method='linear')
            .forward_fill()
            .backward_fill()
            .alias(col)
            for col in df.columns
            if col in df.metric_cols
        ])
        df = df.select([col for col in df.columns if df.select(pl.col(col).is_not_null().any()).item()])
        df = df.paths.to_narrow()

        return df

    def _fill_metrics_nan_null_zero(self) -> ppl.PathsDataFrame:
        """Fill NaN/null with 0 on all metric columns (long or wide shape)."""
        df = self._df
        assert isinstance(df, ppl.PathsDataFrame)
        if not df.metric_cols:
            return df
        cols: list[pl.Expr] = []
        for m in df.metric_cols:
            c = pl.col(m)
            if df.schema[m].is_float():
                cols.append(c.fill_nan(0.0).fill_null(0.0).alias(m))
            else:
                cols.append(c.fill_null(0.0).alias(m))
        return df.with_columns(cols)

    def _hold_into_forecast(self, df: ppl.PathsDataFrame, context: Context) -> ppl.PathsDataFrame:
        """
        Hold the latest year's values flat into the forecast years, and fill nothing else.

        Historical years keep exactly the rows they have: no interpolation over a gap, and no year
        is filled while it is still a historical year. The forecast continues the last historical
        year: it is held only when the frame has a row for that year (or a later one), and then the
        years after the last row get that row, marked as forecast. A frame whose latest row is an
        earlier year gets no forecast at all, so the forecast never returns to a value the last
        inventory year did not use. Use it where a filled-in value would change more than a
        number -- for BISKO district heating, which route a year takes.
        """
        if df.height == 0:
            return df
        if FORECAST_COLUMN not in df.columns:
            df = df.with_columns(pl.lit(value=False).alias(FORECAST_COLUMN))
        last = df[YEAR_COLUMN].max()
        assert isinstance(last, int)
        max_hist = context.instance.maximum_historical_year
        if max_hist is not None and last < max_hist:
            return df
        start = last + 1
        last_rows = df.filter(pl.col(YEAR_COLUMN) == last)
        for year in range(start, context.instance.model_end_year + 1):
            df = df.paths.concat_vertical(
                last_rows.with_columns([pl.lit(year).alias(YEAR_COLUMN), pl.lit(value=True).alias(FORECAST_COLUMN)])
            )
        return df

    def _forecast_only(self, df: ppl.PathsDataFrame, _context: Context) -> ppl.PathsDataFrame:
        return df.filter(pl.col(FORECAST_COLUMN))

    def _geometric_inverse(self, df: ppl.PathsDataFrame, _context: Context) -> ppl.PathsDataFrame:
        return df.divide_quantity(VALUE_COLUMN, unit_registry.parse_expression('1 * dimensionless'))

    # FIXME Current version requires output metric of the target node. Use baskets instead.
    def _ignore_content(self, df: ppl.PathsDataFrame, target_node: Node) -> ppl.PathsDataFrame:
        no_effect_value = getattr(self, 'no_effect_value', 0.0)
        df = df.with_columns(pl.lit(no_effect_value).alias(VALUE_COLUMN))
        m = target_node.get_default_output_metric()
        return df.set_unit(VALUE_COLUMN, m.unit, force=True)

    def _indifferent_history_ratio(self, df: ppl.PathsDataFrame, _context: Context) -> ppl.PathsDataFrame:
        return df.with_columns(
            pl.when(pl.col(FORECAST_COLUMN)).then(pl.col(VALUE_COLUMN)).otherwise(pl.lit(1.0)).alias(VALUE_COLUMN)
        )

    def _inventory_only(self, df: ppl.PathsDataFrame, _context: Context) -> ppl.PathsDataFrame:
        df = df.with_columns(
            pl
            .when(pl.col(YEAR_COLUMN) == pl.col(YEAR_COLUMN).min())
            .then(pl.lit(value=False))
            .otherwise(pl.col(FORECAST_COLUMN))
            .alias(FORECAST_COLUMN),
        )
        return df.filter(~pl.col(FORECAST_COLUMN))

    # Copied from datasets/runtime/dvc.py
    def _linear_interpolate(self, df: ppl.PathsDataFrame, context: Context) -> ppl.PathsDataFrame:
        """Alias of the canonical ``interpolate`` operation; deprecated."""
        from nodes.transforms import PipelineEnv, interpolate_years

        return interpolate_years(df, PipelineEnv(context=context))

    def _logarithmic(self, df: ppl.PathsDataFrame, _context: Context) -> ppl.PathsDataFrame:
        df = df.ensure_unit(VALUE_COLUMN, 'dimensionless')
        return df.with_columns(pl.col(VALUE_COLUMN).log().alias(VALUE_COLUMN))

    def _make_nonnegative(self, df: ppl.PathsDataFrame, _context: Context) -> ppl.PathsDataFrame:
        return df.with_columns(pl.max_horizontal(VALUE_COLUMN, 0.0))

    def _make_nonpositive(self, df: ppl.PathsDataFrame, _context: Context) -> ppl.PathsDataFrame:
        return df.with_columns(pl.min_horizontal(VALUE_COLUMN, 0.0))

    def max_with_scalar(self, scalar: float) -> ppl.PathsDataFrame:
        """Element-wise maximum of value column and a scalar. For 0/1 values this is logical OR."""
        return self._df.with_columns(pl.max_horizontal(pl.col(VALUE_COLUMN), pl.lit(scalar)).alias(VALUE_COLUMN))

    def min_with_scalar(self, scalar: float) -> ppl.PathsDataFrame:
        """Element-wise minimum of value column and a scalar. For 0/1 values this is logical AND."""
        return self._df.with_columns(pl.min_horizontal(pl.col(VALUE_COLUMN), pl.lit(scalar)).alias(VALUE_COLUMN))

    def max_with(self, other: ppl.PathsDataFrame) -> ppl.PathsDataFrame:
        """Element-wise maximum of two PathsDataFrames (joined on index). For 0/1 values this is logical OR."""
        return self._element_wise_max_min(other, op='max')

    def min_with(self, other: ppl.PathsDataFrame) -> ppl.PathsDataFrame:
        """Element-wise minimum of two PathsDataFrames (joined on index). For 0/1 values this is logical AND."""
        return self._element_wise_max_min(other, op='min')

    def _element_wise_max_min(self, other: ppl.PathsDataFrame, op: Literal['max', 'min']) -> ppl.PathsDataFrame:
        joined = self._df.paths.join_over_index(other, how='outer')
        v_right = VALUE_COLUMN + '_right'
        if v_right not in joined.columns:
            return joined
        l_unit = joined.get_unit(VALUE_COLUMN)
        r_unit = joined.get_unit(v_right)
        if r_unit != l_unit:
            joined = joined.ensure_unit(v_right, l_unit)
        expr = (
            pl.max_horizontal(pl.col(VALUE_COLUMN), pl.col(v_right))
            if op == 'max'
            else pl.min_horizontal(pl.col(VALUE_COLUMN), pl.col(v_right))
        )
        out = joined.with_columns(expr.alias(VALUE_COLUMN)).drop(v_right)
        return out.ensure_unit(VALUE_COLUMN, l_unit)

    def _observed_only_extend_all(self, df: ppl.PathsDataFrame, context: Context) -> ppl.PathsDataFrame:
        """
        Use a) observations, b) comparable city values or c) model values for each combination of categories.

        Keeps only rows from the chosen source per category, then extends to full time span (no grouping by year).
        """
        if 'ObservedDataPoint' not in df.columns:
            logger.warning('ObservedDataPoint column not found. Are you sure you want to use tag observed_only_extend_all?')
            return df

        is_forecast = False
        model_default = True
        # dim_ids excludes Year (see DataFrameMeta.get_dim_ids); we need "has any obs/measure in this category".
        if df.dim_ids:
            df = df.with_columns([
                pl.col('ObservedDataPoint').any().over(df.dim_ids).alias('_has_obs'),
                pl.col('FromMeasureDataPoint').any().over(df.dim_ids).alias('_has_measure'),
            ])
        else:
            # No category dims (only Year in primary_keys): "has any obs/measure" is table-level
            df = df.with_columns([
                pl.col('ObservedDataPoint').any().alias('_has_obs'),
                pl.col('FromMeasureDataPoint').any().alias('_has_measure'),
            ])
        df = df.filter(
            pl
            .when(pl.col('_has_obs'))
            .then(pl.col('ObservedDataPoint'))
            .otherwise(pl.when(pl.col('_has_measure')).then(pl.col('FromMeasureDataPoint')).otherwise(pl.lit(model_default)))
        ).with_columns(pl.lit(is_forecast).alias(FORECAST_COLUMN))
        drop_cols = ['FromMeasureDataPoint', 'ObservedDataPoint', '_has_obs', '_has_measure']
        drop_cols = [col for col in drop_cols if col in df.columns]
        df = df.drop(drop_cols)
        df = self._extend_all(df, context)
        return df

    def _prepare_gpc_dataset(self, df: ppl.PathsDataFrame, context: Context) -> ppl.PathsDataFrame:
        """
        Prepare datasets for taking in measured observations.

        - instance_loader:
        - Uses FrameworkMeasureDVCDataset if either
            - has fw_config and is DatasetNode or
            - dataset has tag framework_measure_data
        - otherwise uses normal DVCDataset etc.

        - _prepare_gpc_dataset:
        - does many of dataset processes needed for GPC-style datasets
        - only done for non-DatasetNodes
        - if needed, must have tag prepare_gpc_dataset

        - FrameworkMeasureDVCDataset:
        - Checks for alternative data sources in priority of a) the user, b) city-group averages, c) model defaults.
        - Assumes GPC-style dataframe, which makes its use problematic (e.g. assumes separate Unit column rather than
          unit in meta).
        - In the future, this should be updated to use standard PathsDataFrame.
        - In the output, there are two columns (FromMeasureDataPoint, ObservedDataPoint) that tell about the origin of
          each data point. These columns can be used to filter a specific type of data from the dataframe.

        - _observed_only_extend_all:
        - Filters only the data points from ObservedDataPoint, i.e. data from the user.
        - Then interpolates and extends to both directions to have data for full time span.
        - This is used by FormulaNode (or any other node class that receives a dataset with that column).
        - Is clearer approach than the DatasetNode approach (see below) because it explicitly shows the result.

        - DatasetNode:
        - Has a complicated way of replacing modelled values with observed values.
        - Is a mixture of using historical values and forecast values and strange conditions for replacing.
        - We should get rid of this.
        """
        from datasets.runtime import GenericDataset

        drop_cols = [col for col in ['Description', 'Quantity'] if col in df.columns]
        for col in list(set(df.columns) - set(drop_cols)):
            vals = df[col].unique().to_list()
            if vals in [['.'], [None]]:
                drop_cols.append(col)
        if drop_cols:
            df = df.drop(drop_cols)

        exset = {
            YEAR_COLUMN,
            VALUE_COLUMN,
            FORECAST_COLUMN,
            UNCERTAINTY_COLUMN,
            'Unit',
            'UUID',
            'Sector',
        }
        for col in list(set(df.columns) - exset):
            df = df.rename({col: col.lower().translate(GenericDataset.characterlookup)})

        for col in list(set(df.columns) - exset):
            catlookup = {}
            for cat in df[col].unique():
                catlookup[cat] = str(cat).lower().translate(GenericDataset.characterlookup)
            # df = df.with_columns(df[col].replace(catlookup))
            if col in context.dimensions:
                df = df.with_columns(context.dimensions[col].series_to_ids_pl(df[col]))
        return df

    # TODO Depreciated version. May give surprises at node level.
    def _ratio_to_last_historical_value(self, df: ppl.PathsDataFrame, _context: Context) -> ppl.PathsDataFrame:
        year = cast('int', df.filter(~df[FORECAST_COLUMN])[YEAR_COLUMN].max())
        return self._scale_by_reference_year(df, year)

    def _ratio_to_max_hist_year(self, df: ppl.PathsDataFrame, context: Context) -> ppl.PathsDataFrame:
        year = context.instance.maximum_historical_year
        if year is None:
            year = cast('int', df.filter(~df[FORECAST_COLUMN])[YEAR_COLUMN].max())
            logger.warning(f'Maximum historical year is not set. Using last historical year: {year}')
        dfy = df.filter(pl.col(YEAR_COLUMN) == year).drop(YEAR_COLUMN)

        if not dfy.primary_keys and len(dfy) == 1:
            df = df.with_columns(pl.lit(dfy[VALUE_COLUMN][0]).alias(VALUE_COLUMN + '_right'))
        else:
            df = df.paths.join_over_index(dfy, how='inner')
        df = df.with_columns(
            pl
            .when(pl.col(YEAR_COLUMN) <= year)
            .then(pl.lit(1.0))
            .otherwise(pl.col(VALUE_COLUMN) / pl.col(VALUE_COLUMN + '_right'))
            .alias(VALUE_COLUMN)
        ).drop(VALUE_COLUMN + '_right')
        df = df.set_unit(VALUE_COLUMN, 'dimensionless', force=True)
        return df

    def _round_to_five_significant_digits(self, df: ppl.PathsDataFrame, _context: Context) -> ppl.PathsDataFrame:
        """Round values to 5 significant digits rather than 5 decimal places. Zero and NaN have special handling."""
        n_significant = 5
        val_col = pl.col(VALUE_COLUMN)
        order = val_col.abs().log10().floor()
        power = n_significant - 1 - order
        multiplier = pl.lit(10.0) ** power

        rounded = (
            pl.when((val_col == 0.0) | val_col.is_nan()).then(val_col).otherwise((val_col * multiplier).round() / multiplier)
        )

        return df.with_columns(rounded.alias(VALUE_COLUMN))

    # FIXME: This is a duplicate of the method in SimpleNode and is not a standard operation.
    def _scale_by_reference_year(self, df: ppl.PathsDataFrame, year: int | None = None) -> ppl.PathsDataFrame:
        if not year:
            return df
        if len(df.dim_ids) == 0:
            reference = df.filter(pl.col(YEAR_COLUMN).eq(year))[VALUE_COLUMN][0]
            df = df.with_columns((pl.col(VALUE_COLUMN) / pl.lit(reference)).alias(VALUE_COLUMN))
        else:
            reference = df.filter(pl.col(YEAR_COLUMN).eq(year)).drop(YEAR_COLUMN, FORECAST_COLUMN)
            df = df.paths.join_over_index(reference, how='inner')
            df = df.with_columns((pl.col(VALUE_COLUMN) / pl.col(VALUE_COLUMN + '_right')).alias(VALUE_COLUMN))
            df = df.drop(VALUE_COLUMN + '_right')

        df = df.clear_unit(VALUE_COLUMN)
        df = df.set_unit(VALUE_COLUMN, 'dimensionless')
        return df

    def _truncate_before_start(self, df: ppl.PathsDataFrame, context: Context) -> ppl.PathsDataFrame:
        baseline_year = context.instance.reference_year
        return df.filter(pl.col(YEAR_COLUMN).ge(baseline_year))

    def _truncate_beyond_end(self, df: ppl.PathsDataFrame, context: Context) -> ppl.PathsDataFrame:
        end_year = context.instance.model_end_year
        return df.filter(pl.col(YEAR_COLUMN).le(end_year))

    def _year_to_value(self, df: ppl.PathsDataFrame, _context: Context) -> ppl.PathsDataFrame:
        """Replace VALUE_COLUMN with YEAR_COLUMN content (cast to float), unit dimensionless."""
        if YEAR_COLUMN not in df.columns:
            raise ValueError(f"year(df) requires '{YEAR_COLUMN}' in the DataFrame. Columns: {list(df.columns)}.")
        df = df.with_columns(pl.col(YEAR_COLUMN).cast(pl.Float64).alias(VALUE_COLUMN))
        return df.set_unit(VALUE_COLUMN, 'dimensionless', force=True)


if env_bool('ENABLE_DF_PERF_TRACING', default=False):
    import os

    from line_profiler import profile

    os.environ['LINE_PROFILE'] = '1'
    # walk through all methods of `PathsExt` and wrap them with a line profiler decorator
    # profiled_method = profile(method)
    for method_name, method in inspect.getmembers(PathsExt):
        if inspect.isfunction(method):
            setattr(PathsExt, method_name, profile(method))
