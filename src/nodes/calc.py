from __future__ import annotations

from typing import TYPE_CHECKING, cast

import polars as pl

from common import polars as ppl, qualifiers
from nodes.constants import (
    FORECAST_COLUMN,
    IMPACT_COLUMN,
    IMPACT_GROUP,
    REFERENCE_SCENARIO_GROUP,
    SCENARIO_ACTION_GROUP,
    YEAR_COLUMN,
)
from nodes.exceptions import NodeError
from nodes.uncertainty import sample_frames

if TYPE_CHECKING:
    import pandas as pd

    from nodes.node import Node
    from nodes.scenario import Scenario


def nafill_all_forecast_years(df: pd.DataFrame, end_year: int) -> pd.DataFrame:
    pldf = ppl.from_pandas(df)
    meta = pldf.get_meta()
    pldf = pldf.paths.to_wide(meta=meta).paths.make_forecast_rows(end_year).paths.to_narrow()
    df = pldf.paths.to_pandas(meta=meta)
    return df


def extend_last_historical_value_pl(  # noqa: C901, PLR0912
    df: ppl.PathsDataFrame,
    end_year: int,
    *,
    zero_fill_missing: bool = True,
) -> ppl.PathsDataFrame:
    metric_cols = list(df.metric_cols)
    if not metric_cols:
        raise ValueError('No metric columns in DF')

    if FORECAST_COLUMN not in df.columns:
        df = df.with_columns([pl.lit(False).alias(FORECAST_COLUMN)])  # noqa: FBT003
    historical_years = df[YEAR_COLUMN].filter(df[FORECAST_COLUMN].eq(False))  # noqa: FBT003
    if historical_years.is_empty():  # Nothing to extend if there are no historical values
        return df

    meta = df.get_meta().copy()
    dim_ids = list(df.dim_ids)
    all_null_dims = [dim_id for dim_id in dim_ids if df[dim_id].null_count() == len(df)]
    if all_null_dims:
        df = df.drop(all_null_dims)
        meta.primary_keys = [pk for pk in meta.primary_keys if pk not in all_null_dims]
        dim_ids = [dim_id for dim_id in dim_ids if dim_id not in all_null_dims]
    first_forecast_year = cast('int | None', df[YEAR_COLUMN].filter(df[FORECAST_COLUMN].eq(True)).min())  # noqa: FBT003
    if first_forecast_year is not None:
        last_hist_year = first_forecast_year - 1
    else:
        last_hist_year = cast('int | None', historical_years.max())

    # Keep the grid construction and filling in one query rather than materializing
    # a dataframe after each operation. The final sort orders each forward-fill group.
    source = df.lazy()
    years_df = source.select(YEAR_COLUMN).unique().sort(YEAR_COLUMN)
    if last_hist_year is not None and last_hist_year < end_year:
        future_years = pl.DataFrame(data=range(last_hist_year + 1, end_year + 1), schema=[YEAR_COLUMN]).lazy()
        years_df = pl.concat([years_df, future_years], how='vertical').unique().sort(YEAR_COLUMN)

    if dim_ids:
        dim_df = source.select(dim_ids).unique(maintain_order=True)
        base_df = dim_df.join(years_df, how='cross')
        fill_exprs = [sample_frames.forward_fill(df, col, dim_ids).alias(col) for col in metric_cols]
        sort_cols = [*dim_ids, YEAR_COLUMN]
    else:
        base_df = years_df
        fill_exprs = [sample_frames.forward_fill(df, col, []).alias(col) for col in metric_cols]
        sort_cols = [YEAR_COLUMN]

    if len(df) == 1:
        # A single historical observation is constant throughout the extension.
        # Broadcast it over the years instead of joining and forward-filling a grid.
        jdf = source.select([*dim_ids, *metric_cols]).join(years_df, how='cross').select([*dim_ids, YEAR_COLUMN, *metric_cols])
    else:
        value_df = source.select([*dim_ids, YEAR_COLUMN, *metric_cols]).sort(sort_cols)
        jdf = base_df.join(value_df, on=sort_cols, how='left').sort(sort_cols).with_columns(fill_exprs)

    if last_hist_year is not None:
        fc_cond = pl.col(YEAR_COLUMN) > last_hist_year
    else:
        fc_cond = pl.lit(True)  # noqa: FBT003
    fc = pl.when(fc_cond).then(True).otherwise(False)  # noqa: FBT003
    jdf = jdf.with_columns([fc.alias(FORECAST_COLUMN)])
    if zero_fill_missing:
        forecast_fill_exprs = [
            pl.when(pl.col(FORECAST_COLUMN)).then(sample_frames.fill_null(df, col, 0.0)).otherwise(pl.col(col)).alias(col)
            for col in metric_cols
        ]
        jdf = jdf.with_columns(forecast_fill_exprs)
    cast_exprs = [pl.col(dim_id).cast(pl.Categorical) for dim_id in dim_ids if df.schema[dim_id] != pl.Categorical]
    if cast_exprs:
        jdf = jdf.with_columns(cast_exprs)
    return ppl.to_ppdf(jdf.collect(), meta=meta)


def extend_last_historical_value(df: pd.DataFrame, end_year: int) -> pd.DataFrame:
    pdf = ppl.from_pandas(df)
    pdf = extend_last_historical_value_pl(pdf, end_year)
    df = pdf.paths.to_pandas()
    return df


def extend_last_forecast_value_pl(df: ppl.PathsDataFrame, end_year: int) -> ppl.PathsDataFrame:
    if FORECAST_COLUMN not in df.columns:
        raise ValueError('There is no FORECAST_COLUMN.')
    if df.is_empty():  # Nothing to extend if there are no values
        return df
    last_forecast_year = df[YEAR_COLUMN].max()
    df = df.paths.to_wide()
    df = df.paths.make_forecast_rows(end_year)
    df = df.paths.nafill_pad()
    if last_forecast_year is not None:
        df = df.with_columns(
            pl
            .when(pl.col(YEAR_COLUMN) > last_forecast_year)
            .then(pl.lit(value=True))
            .otherwise(pl.col(FORECAST_COLUMN))
            .alias(FORECAST_COLUMN)
        )
    df = df.paths.to_narrow()
    return df


def extend_to_history_pl(df: ppl.PathsDataFrame, start_year: int) -> ppl.PathsDataFrame:
    if FORECAST_COLUMN not in df.columns:
        raise ValueError('There is no FORECAST_COLUMN.')
    if df.is_empty():  # Nothing to extend if there are no values
        return df
    end_year = df[YEAR_COLUMN].max()
    assert isinstance(end_year, int)
    df_year = ppl.PathsDataFrame(pl.int_range(start_year, end_year + 1, eager=True).alias(YEAR_COLUMN)).add_to_index(YEAR_COLUMN)
    df = df.paths.to_wide()
    df = df.paths.join_over_index(df_year, how='outer')
    df = df.with_columns(pl.all().fill_null(strategy='backward'))
    df = df.paths.to_narrow()
    return df


AR5GWP100 = {
    'co2_eq': 1.0,
    'co2': 1.0,
    'ch4': 28.0,
    'n2o': 265.0,
    'hfc': 1300.0,
    'pfc': 6630.0,
    'sf6': 23500.0,
    'nf3': 16100.0,
    'co2_biogen': 0.0,
}


def convert_to_co2e(df: ppl.PathsDataFrame, dim_id: str) -> ppl.PathsDataFrame:
    if len(df.metric_cols) > 1:
        raise Exception('Only one metric column supported')
    if dim_id not in df.primary_keys:
        raise Exception("Greenhouse gas column '%s' not in primary keys (%s)" % (dim_id, df.primary_keys))
    metric_col = df.metric_cols[0]

    gwp_items = list(AR5GWP100.items())
    gwp = pl.DataFrame(gwp_items, schema=[dim_id, 'gwp_factor'], orient='row')
    gdf = ppl.to_ppdf(gwp, meta=ppl.DataFrameMeta(units={}, primary_keys=[dim_id]))
    gdf = gdf.set_unit('gwp_factor', 'dimensionless')

    df = df.paths.join_over_index(gdf, how='left', index_from='left')
    if df['gwp_factor'].null_count():
        print(df)
        raise Exception('Some greenhouse gases failed to convert')
    df = df.multiply_cols([metric_col, 'gwp_factor'], metric_col)
    df = df.drop('gwp_factor')
    df = df.paths.sum_over_dims([dim_id])
    return df


def with_impact_qualifiers(df: ppl.PathsDataFrame, mcols: list[str], other_col_pattern: str) -> ppl.PathsDataFrame:
    """
    Give each ``<metric>:Impact`` column the qualifier of a difference, by the rule for a sum as in `subtract_with_dims`.

    The impact is ``<metric>`` minus the column named by ``other_col_pattern % metric``
    (``'%s:WithoutAction'`` for an action, ``'%s:Reference'`` for a scenario). Without a
    qualifier of its own, the impact rows lack the qualifier column the other two blocks
    carry when the target has qualifiers, and the three blocks cannot be stacked.
    """

    def present(col: str) -> str | None:
        return col if col in df.columns else None

    exprs = []
    for m in mcols:
        other = other_col_pattern % m
        own_qual = present(qualifiers.qualifier_column(m))
        other_qual = present(qualifiers.qualifier_column(other))
        if own_qual is None and other_qual is None:
            continue
        exprs.append(
            qualifiers.combine_sum(
                qualifiers.qualifier_column('%s:Impact' % m),
                m,
                own_qual,
                other,
                other_qual,
                qualifiers.catalog_for_frames(df),
            )
        )
    return df.with_columns(exprs) if exprs else df


IMPACT_TOLERANCE = 1e-6
"""A difference smaller than this share of the other value is no impact, so that rounding does not show as one."""


def with_impact_columns(df: ppl.PathsDataFrame, mcols: list[str], other_col_pattern: str) -> ppl.PathsDataFrame:
    """
    Add ``<metric>:Impact``, each metric minus the column ``other_col_pattern % metric``, with its unit and qualifier.

    A Monte Carlo run can give sample vectors on one side and plain values on the other (an
    uncertain action that is off on the other side), so the plain side is first repeated in
    every sample; the two sides are later stacked as blocks of one frame.
    """
    for m in mcols:
        pair = [m, other_col_pattern % m]
        sizes = [dtype.size for col in pair if isinstance(dtype := df.schema[col], pl.Array)]
        if sizes:
            df = df.with_columns([sample_frames.as_samples(df, col, sizes[0]).alias(col) for col in pair])

    impact_cols = []
    for m in mcols:
        with_col = pl.col(m)
        other = pl.col(other_col_pattern % m)
        if isinstance(df.schema[m], pl.Array):
            # Element by element: |with - other| < tol * |other| exactly when the ratio is below tol,
            # and the ratio is inf or NaN where the other value is zero, which keeps the difference.
            element = pl.element()
            keep = ((with_col - other) / other).arr.eval(pl.when(element.abs() < IMPACT_TOLERANCE).then(0.0).otherwise(1.0))
            impact = (with_col - other) * keep
        else:
            other = pl.when((with_col - other).abs() < (IMPACT_TOLERANCE * other).abs()).then(with_col).otherwise(other)
            impact = with_col - other
        impact_cols.append(impact.alias('%s:Impact' % m))

    units = {'%s:Impact' % m: df.get_unit(m) for m in mcols}
    df = df.with_columns(impact_cols)
    for col, unit in units.items():
        df = df.set_unit(col, unit)
    return with_impact_qualifiers(df, mcols, other_col_pattern)


def compute_scenario_impact(  # Gets inspiration from ActionNode.compute_impact
    target_node: Node,
    ref_scenario: Scenario,
) -> ppl.PathsDataFrame:
    """
    Compute scenario impact: current scenario vs reference scenario for target_node.

    Always "current vs reference" (no baseline/action-style variant). Returns three
    blocks in IMPACT_COLUMN: Scenario, Reference, Impact (same pattern as compute_impact).
    """
    current_df = target_node.get_output_pl()
    with ref_scenario.override():
        reference_df = target_node.get_output_pl()

    if len(current_df) != len(reference_df):
        raise NodeError(
            target_node,
            'Scenario impact: current and reference output row counts differ (%d vs %d)' % (len(current_df), len(reference_df)),
        )

    metrics = target_node.output_metrics.values()
    mcols = [m.column_id for m in metrics]
    renames = {}
    for m in mcols:
        if m not in reference_df.metric_cols:
            raise NodeError(
                target_node,
                'Output of %s did not contain the %s metric column' % (target_node.id, m),
            )
        renames[m] = '%s:Reference' % m
    reference_df = reference_df.rename(renames)
    df = with_impact_columns(current_df.paths.join_over_index(reference_df), mcols, '%s:Reference')
    common_cols = [YEAR_COLUMN, *df.dim_ids, FORECAST_COLUMN]
    # Long format (concat blocks) instead of pivot: IMPACT_COLUMN is a dimension, same
    # metric column names in every block, so downstream can filter e.g. IMPACT_GROUP and
    # get one table with a single schema; pivot would give wide columns (m1_Scenario, ...).
    current_block = df.select([*common_cols, pl.lit(SCENARIO_ACTION_GROUP).alias(IMPACT_COLUMN), *mcols])
    reference_block = df.select(
        [
            *common_cols,
            pl.lit(REFERENCE_SCENARIO_GROUP).alias(IMPACT_COLUMN),
            *[pl.col('%s:Reference' % m).alias(m) for m in mcols],
        ],
    )
    impact_block = df.select(
        [*common_cols, pl.lit(IMPACT_GROUP).alias(IMPACT_COLUMN), *[pl.col('%s:Impact' % m).alias(m) for m in mcols]],
    )

    meta = current_block.get_meta()
    zdf = pl.concat([current_block, reference_block, impact_block], how='vertical')
    result = ppl.to_ppdf(zdf, meta=meta)
    result = result.add_to_index(IMPACT_COLUMN)
    return result
