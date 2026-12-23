"""
Writing a data point's distribution, and the rules that go with it.

A distribution belongs to a data point of a metric declared uncertain
(`DatasetMetricSpec.uncertain`). The point's value is the distribution's expectation, derived
rather than entered, so the two cannot disagree; see `docs/plans/monte-carlo-uncertainty.md`
§7. In place of a distribution of its own, a point may refer to a shared uncertain variable
(`nodes.uncertainty.variables.VariableReference`). As a factor, the variable leaves the point's
value as it is, and the value stays an ordinary number the user may change.

This module is the one place that writes `DataPointDistribution` rows for a single point, so
that these rules are kept in one place.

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
from nodes.uncertainty.variables import DataPointUncertainty, DataPointUncertaintyAdapter, VariableReference

if TYPE_CHECKING:
    from kausal_common.datasets.models import DatasetMetric

    from users.models import User


class UncertaintyNotDeclaredError(ValueError):
    """A distribution was given for a data point of a metric that is not declared uncertain."""


def is_uncertain_metric(metric: DatasetMetric) -> bool:
    return bool((metric.spec or {}).get(UNCERTAIN_SPEC_KEY, False))


def value_of(distribution: DataPointUncertainty) -> Decimal | None:
    """Return the value a data point with this distribution holds: its expectation, or None where the value is entered."""
    if isinstance(distribution, VariableReference):
        return None
    return Decimal(repr(distribution.expectation))


def set_data_point_distribution(point: DataPoint, distribution: DataPointUncertainty | None, user: User | None = None) -> None:
    """
    Give ``point`` a distribution and set its value to the expectation, or remove the distribution.

    A reference to a shared variable as a factor leaves the value as it is. Removing a
    distribution leaves the value as it was, which is then an ordinary number the user may
    change. Raise `UncertaintyNotDeclaredError` when the point's metric is not declared
    uncertain.

    A reference is not checked against the instance's variables here, because a dataset may be
    read by several instances (a framework's, a module's); the instance that samples it refuses
    a variable it does not declare.
    """
    with transaction.atomic():
        if distribution is None:
            DataPointDistribution.objects.filter(data_point=point).delete()
            return
        if not is_uncertain_metric(point.metric):
            raise UncertaintyNotDeclaredError(
                f'Metric {point.metric} is not declared uncertain, so its data points cannot have distributions'
            )
        spec = DataPointUncertaintyAdapter.dump_python(distribution, mode='json')
        DataPointDistribution.objects.update_or_create(
            data_point=point,
            defaults={'spec': spec, 'last_modified_by': user},
            create_defaults={'spec': spec, 'created_by': user, 'last_modified_by': user},
        )
        value = value_of(distribution)
        if value is None:
            return
        point.value = value
        point.last_modified_by = user
        point.last_modified_at = timezone.now()
        DataPoint.objects.filter(pk=point.pk).update(
            value=point.value, last_modified_by=user, last_modified_at=point.last_modified_at
        )
