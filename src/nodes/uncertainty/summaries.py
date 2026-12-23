"""
Summaries of Monte Carlo distributions, as the API serves them: mean, spread and quantiles per year.

A summary is computed on request from every sample at once (`vectorised`), and cached by
what it depends on, so that a repeated view costs nothing. Only saved scenarios have
summaries: a visitor's own parameter values would either fill the cache with scenarios seen
once or be sampled again on every view. The `compute_distributions` command fills the cache
for the saved scenarios ahead of visitors.

The values are processed as `Metric.from_node` processes the deterministic ones: filtered by
the goal, normalised, and summed over the dimensions. A node's distribution also gives, for
each year its goal has a value for, the share of samples at or below the goal.
"""

import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from nodes.constants import FORECAST_COLUMN, IMPACT_COLUMN, IMPACT_GROUP, STACKABLE_QUANTITIES, VALUE_COLUMN, YEAR_COLUMN
from nodes.node_cache import HashingState
from nodes.scenario import ScenarioKind

from .sample_frames import DEFAULT_QUANTILES, samples_with_nulls, summarise, summary_columns
from .vectorised import computing_all_samples

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from common import polars as ppl
    from nodes.actions.action import ActionNode
    from nodes.context import Context
    from nodes.goals import NodeGoalsEntry
    from nodes.node import Node

    from .sampling import SampleDesign

SUMMARY_TTL = 30 * 24 * 60 * 60
"""Seconds a summary stays in the external cache, renewed on each read; its key changes with the model anyway."""

_KEY_VERSION = 3


class DistributionUnavailable(Exception):  # noqa: N818
    """The instance has no Monte Carlo (``sample_size`` is 0), or the active scenario is not a saved one."""


@dataclass(frozen=True)
class YearlyDistribution:
    year: int
    forecast: bool
    mean: float | None
    sd: float | None
    quantiles: tuple[float | None, ...]
    """The values at `DistributionSummary.probabilities`, in the same order."""
    probability_at_or_below_goal: float | None = None
    """
    The share of samples in which the value is at or below the goal, among those that have a value.

    None in a year the goal gives no value for, and in a distribution compared with no goal.
    Whether at or below is the side that meets the goal depends on the goal, which does not say;
    for an emission goal it is.
    """


@dataclass(frozen=True)
class DistributionSummary:
    unit: str
    probabilities: tuple[float, ...]
    values: tuple[YearlyDistribution, ...]
    sample_size: int


def require_design(context: Context) -> SampleDesign:
    """Return the instance's sample design, or say why the active scenario has no distributions."""
    design = context.sample_design
    if design is None:
        raise DistributionUnavailable(f'Monte Carlo is not enabled for instance {context.instance.id}')
    if context.active_scenario.kind == ScenarioKind.CUSTOM:
        raise DistributionUnavailable('Distributions are computed only for saved scenarios, not for a custom one')
    return design


def has_distributions(context: Context) -> bool:
    """Return whether the active scenario of ``context`` can have distributions; see `require_design`."""
    try:
        require_design(context)
    except DistributionUnavailable:
        return False
    return True


def node_distribution(
    node: Node,
    goal: NodeGoalsEntry | None = None,
    probabilities: Sequence[float] = DEFAULT_QUANTILES,
    *,
    refresh: bool = False,
) -> DistributionSummary | None:
    """
    Return the distribution of ``node``'s default metric per year, summed over its dimensions as `Metric.from_node` does.

    None when the metric cannot be summed (a quantity that does not stack).
    """
    context = node.context
    design = require_design(context)
    goal_values = _goal_values(node, goal)
    key = _cache_key(context, design, probabilities, goal, 'node', node, goal_values=goal_values)

    def compute() -> ppl.PathsDataFrame | None:
        return _metric_frame(node, node.get_output_pl(), goal)

    return _cached_summary(context, key, design, probabilities, compute, refresh=refresh, goal_values=goal_values)


def _goal_values(node: Node, goal: NodeGoalsEntry | None) -> dict[int, float]:
    """
    Return the values, by year, of the goal a node's distribution is compared with: ``goal``, or else the node's own.

    The node's own is its goal without dimensions, as the `goals` field of the API chooses. The
    values are those `NodeGoalsEntry.get_values` gives, interpolated and normalised as there,
    and compared with the node's values as `NodeGoalsEntry.get_actual` compares them.
    """
    if goal is None:
        goal = node.goals.get_dimensionless() if node.goals is not None else None
    if goal is None:
        return {}
    return {value.year: value.value for value in goal.get_values()}


def impact_distribution(
    action: ActionNode,
    target: Node,
    goal: NodeGoalsEntry | None = None,
    probabilities: Sequence[float] = DEFAULT_QUANTILES,
    *,
    refresh: bool = False,
) -> DistributionSummary | None:
    """Return the distribution of ``action``'s impact on ``target`` per year, as `get_impact_metric` gives its value."""
    context = action.context
    design = require_design(context)
    key = _cache_key(context, design, probabilities, goal, 'impact', action, target)

    def compute() -> ppl.PathsDataFrame | None:
        df = action.compute_impact(target)
        df = df.filter(pl.col(IMPACT_COLUMN).eq(IMPACT_GROUP)).drop(IMPACT_COLUMN)
        return _metric_frame(target, df, goal)

    return _cached_summary(context, key, design, probabilities, compute, refresh=refresh)


def _metric_frame(node: Node, df: ppl.PathsDataFrame, goal: NodeGoalsEntry | None) -> ppl.PathsDataFrame | None:
    metric = node.get_default_output_metric()
    if goal is not None:
        df = goal.filter_df(df)
    normalization = node.context.active_normalization
    if normalization is not None:
        _, df = normalization.normalize_output(metric, df)
    if metric.column_id != VALUE_COLUMN:
        df = df.rename({metric.column_id: VALUE_COLUMN})
    if df.dim_ids:
        if metric.quantity not in STACKABLE_QUANTITIES:
            return None
        df = df.paths.sum_over_dims()
    return df.select([YEAR_COLUMN, FORECAST_COLUMN, VALUE_COLUMN])


def _cached_summary(
    context: Context,
    key: str,
    design: SampleDesign,
    probabilities: Sequence[float],
    compute: Callable[[], ppl.PathsDataFrame | None],
    *,
    refresh: bool = False,
    goal_values: dict[int, float] | None = None,
) -> DistributionSummary | None:
    """
    Return the summary cached under ``key``, or compute it from every sample at once and cache it; ``refresh`` recomputes.

    ``goal_values`` gives each year's goal, for the share of samples at or below it.
    """
    if not refresh:
        cached = context.cache.get(key, expiry=SUMMARY_TTL)
        if cached.is_hit and isinstance(cached.obj, DistributionSummary):
            return cached.obj
    with computing_all_samples(context, design):
        df = compute()
        summary = _summary_of(df, design, probabilities, goal_values or {}) if df is not None else None
    if summary is not None:
        context.cache.set(key, summary, expiry=SUMMARY_TTL)
    return summary


def _summary_of(
    df: ppl.PathsDataFrame, design: SampleDesign, probabilities: Sequence[float], goal_values: dict[int, float]
) -> DistributionSummary:
    unit = df.get_unit(VALUE_COLUMN)
    shares = goal_shares(df, VALUE_COLUMN, goal_values)
    stats = summarise(df, VALUE_COLUMN, probabilities).sort(YEAR_COLUMN)
    mean, sd, *quantiles = summary_columns(VALUE_COLUMN, probabilities)
    values = tuple(
        YearlyDistribution(
            year=int(row[YEAR_COLUMN]),
            forecast=bool(row[FORECAST_COLUMN]),
            mean=row[mean],
            sd=row[sd],
            quantiles=tuple(row[q] for q in quantiles),
            probability_at_or_below_goal=shares.get(int(row[YEAR_COLUMN])),
        )
        for row in stats.iter_rows(named=True)
    )
    return DistributionSummary(unit=str(unit), probabilities=tuple(probabilities), values=values, sample_size=design.size)


def goal_shares(df: pl.DataFrame, column: str, goal_values: dict[int, float]) -> dict[int, float | None]:
    """
    Return, for each year of ``df`` that ``goal_values`` has, the share of samples of ``column`` at or below the goal.

    A sample with no value is left out, as in `summarise`, and a year with no value in any sample
    has no share. A plain value is the same in every sample, so its share is 0 or 1.
    """
    rows = df.filter(pl.col(YEAR_COLUMN).is_in(list(goal_values)))
    if rows.height == 0:
        return {}
    years = rows[YEAR_COLUMN].to_list()
    goals = np.array([goal_values[year] for year in years], dtype=float)
    if isinstance(rows.schema[column], pl.Array):
        values, nulls = samples_with_nulls(rows, column)
    else:
        plain = rows[column].cast(pl.Float64)
        values = plain.fill_null(0.0).to_numpy().reshape(-1, 1)
        nulls = plain.is_null().to_numpy().reshape(-1, 1)
    present = (~nulls).sum(axis=1)
    below = ((values <= goals[:, None]) & ~nulls).sum(axis=1)
    return {int(year): (float(below[i] / present[i]) if present[i] else None) for i, year in enumerate(years)}


def _cache_key(
    context: Context,
    design: SampleDesign,
    probabilities: Sequence[float],
    goal: NodeGoalsEntry | None,
    kind: str,
    *nodes: Node,
    goal_values: dict[int, float] | None = None,
) -> str:
    """
    Return the cache key of a summary: what it is of, and everything the samples depend on.

    The nodes' deterministic hashes cover the data, the parameters and so the scenario. The
    goal and the normalisation are applied after the node, and the shared uncertain variables
    change the samples without changing a deterministic value, so they are named here. So are
    the values of the goal the samples are compared with (``goal_values``), which an edit to
    the goal changes without changing its id.

    Not covered: an impact measured from the baseline (the global parameter
    ``action_impact_from_baseline``) also depends on the baseline scenario's settings, which
    no hash here sees. The parameter is normally set once, while an instance is set up, so a
    change to it or to the baseline can leave impact summaries stale until they expire
    (`SUMMARY_TTL`). Run ``compute_distributions --refresh`` after such a change.
    """
    if context.active_sample is not None:
        raise RuntimeError('A summary key is made from the deterministic model, not inside a sample run')
    normalization = context.active_normalization
    parts = [
        kind,
        *(node.hasher.calculate_hash(HashingState()).hex() for node in nodes),
        goal.get_id() if goal is not None else '',
        normalization.normalizer_node.id if normalization is not None else '',
        f'{design.size}:{design.seed}',
        context.uncertain_variables_hash,
        ','.join(repr(p) for p in probabilities),
        json.dumps(sorted((goal_values or {}).items())),
    ]
    digest = hashlib.sha256('|'.join(parts).encode()).hexdigest()
    return f'mc-summary:v{_KEY_VERSION}:{context.instance.id}:{digest}'
