"""GraphQL types for Monte Carlo distributions; see `nodes.uncertainty.summaries`."""

from typing import TYPE_CHECKING

import strawberry as sb

from paths.graphql_types import UnitType

from nodes.uncertainty.summaries import DistributionSummary, YearlyDistribution

if TYPE_CHECKING:
    from nodes.context import Context
    from nodes.units import Unit


@sb.type(description='Monte Carlo settings of an instance. Null on the instance when Monte Carlo is off.')
class MonteCarloType:
    sample_size: int = sb.field(description='The number of samples each distribution is computed from.')


@sb.type
class QuantileValueType:
    probability: float = sb.field(description='The share of samples at or below the value, such as 0.05.')
    value: float | None


@sb.type(description="One year of a distribution, over the instance's Monte Carlo samples.")
class YearlyDistributionType:
    _entry: sb.Private[YearlyDistribution]
    _probabilities: sb.Private[tuple[float, ...]]

    @sb.field
    def year(self) -> int:
        return self._entry.year

    @sb.field
    def forecast(self) -> bool:
        return self._entry.forecast

    @sb.field(description='The mean, which is the value the deterministic model gives for a sum of uncertain inputs.')
    def mean(self) -> float | None:
        return self._entry.mean

    @sb.field(description='The standard deviation over the samples.')
    def sd(self) -> float | None:
        return self._entry.sd

    @sb.field(
        description=(
            'The share of samples in which the value is at or below the goal: the goal named by `goalId`, or else '
            "the node's goal without dimensions. Null in a year the goal gives no value for, when there is no goal, "
            'and in an impact distribution. For a goal met by staying below it, such as an emission goal, this is '
            'the probability of meeting it; for one met by staying above it, one minus this is.'
        )
    )
    def probability_at_or_below_goal(self) -> float | None:
        return self._entry.probability_at_or_below_goal

    @sb.field
    def quantiles(self) -> list[QuantileValueType]:
        return [
            QuantileValueType(probability=p, value=v) for p, v in zip(self._probabilities, self._entry.quantiles, strict=True)
        ]


@sb.type(description='A distribution per year, summarised by its mean, standard deviation and quantiles.')
class DistributionType:
    _summary: sb.Private[DistributionSummary]
    _context: sb.Private['Context']

    @sb.field
    def sample_size(self) -> int:
        return self._summary.sample_size

    @sb.field(graphql_type=UnitType)
    def unit(self) -> 'Unit':
        return self._context.unit_registry.parse_units(self._summary.unit)

    @sb.field
    def values(self) -> list[YearlyDistributionType]:
        return [
            YearlyDistributionType(_entry=entry, _probabilities=self._summary.probabilities) for entry in self._summary.values
        ]
