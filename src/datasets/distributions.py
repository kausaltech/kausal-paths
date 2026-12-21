"""
Writing a data point's distribution, and the rules that go with it.

A distribution belongs to a data point of a metric declared uncertain
(`DatasetMetricSpec.uncertain`). The point's value is the distribution's expectation, derived
rather than entered, so the two cannot disagree; see `docs/plans/monte-carlo-uncertainty.md`
§7. This module is the one place that writes `DataPointDistribution` rows for a single point,
so that rule is kept in one place.

It does not do the dataset-level bookkeeping that follows any edit (the dataset's
modification stamp, its materialization): the caller does that, as for an edit of a value.
"""

from decimal import Decimal
from typing import TYPE_CHECKING

from django.db import transaction
from django.utils import timezone

from kausal_common.datasets.models import DataPoint

from datasets.defs import UNCERTAIN_SPEC_KEY
from datasets.models import DataPointDistribution
from nodes.uncertainty.distributions import Distribution, DistributionAdapter

if TYPE_CHECKING:
    from kausal_common.datasets.models import DatasetMetric

    from users.models import User


class UncertaintyNotDeclaredError(ValueError):
    """A distribution was given for a data point of a metric that is not declared uncertain."""


def is_uncertain_metric(metric: DatasetMetric) -> bool:
    return bool((metric.spec or {}).get(UNCERTAIN_SPEC_KEY, False))


def value_of(distribution: Distribution) -> Decimal:
    """Return the value a data point with this distribution holds: its expectation."""
    return Decimal(repr(distribution.expectation))


def set_data_point_distribution(point: DataPoint, distribution: Distribution | None, user: User | None = None) -> None:
    """
    Give ``point`` a distribution and set its value to the expectation, or remove the distribution.

    Removing it leaves the value as it was, which is then an ordinary number the user may
    change. Raise `UncertaintyNotDeclaredError` when the point's metric is not declared
    uncertain.
    """
    with transaction.atomic():
        if distribution is None:
            DataPointDistribution.objects.filter(data_point=point).delete()
            return
        if not is_uncertain_metric(point.metric):
            raise UncertaintyNotDeclaredError(
                f'Metric {point.metric} is not declared uncertain, so its data points cannot have distributions'
            )
        spec = DistributionAdapter.dump_python(distribution, mode='json')
        DataPointDistribution.objects.update_or_create(
            data_point=point,
            defaults={'spec': spec, 'last_modified_by': user},
            create_defaults={'spec': spec, 'created_by': user, 'last_modified_by': user},
        )
        point.value = value_of(distribution)
        point.last_modified_by = user
        point.last_modified_at = timezone.now()
        DataPoint.objects.filter(pk=point.pk).update(
            value=point.value, last_modified_by=user, last_modified_at=point.last_modified_at
        )
