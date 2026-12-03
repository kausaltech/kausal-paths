"""
Who may use an instance's model editor, and how much of it.

An instance's editors (anyone with `change` on the instance) get the whole editor. A
*dataset contributor* has no `change` on the instance but holds a grant on at least one
of its datasets, through a person group or in person; they get the editor's dataset part
only, limited to the datasets granted to them. See
docs/plans/dataset-contributor-access.md.
"""

import enum
from typing import TYPE_CHECKING

from kausal_common.datasets.models import Dataset, DatasetQuerySet

from paths.dataset_permission_policy import dataset_grant_q

from nodes.models import InstanceConfig, InstanceMemberAssignment

if TYPE_CHECKING:
    from users.models import User


class EditorAccess(enum.Enum):
    FULL = 'full'
    """The whole model editor."""

    DATASETS = 'datasets'
    """The datasets granted to the user, and the read-only context their editor needs."""


def granted_datasets(user: User, instance: InstanceConfig) -> DatasetQuerySet:
    """Return the datasets of `instance`, its nodes' included, that a grant lets the user view or change."""
    grant_q = dataset_grant_q(user, 'view')
    if grant_q is None:
        return Dataset.objects.get_queryset().none()
    return Dataset.objects.get_queryset().governed_by_instance(instance).filter(grant_q)


def is_dataset_contributor(user: User, instance: InstanceConfig) -> bool:
    """
    Whether the user holds a dataset grant on the instance that is in force.

    This does not ask whether the user can also edit the whole instance; `editor_access`
    does. A suspended member's grants are not in force, and neither are any on a locked
    instance, which no one but a superuser may change.
    """
    if not user.is_authenticated or instance.is_locked:
        return False
    if InstanceMemberAssignment.objects.filter(instance_config=instance, user=user, suspended_at__isnull=False).exists():
        return False
    return granted_datasets(user, instance).exists()


def editor_access(user: User | None, instance: InstanceConfig) -> EditorAccess | None:
    """How much of the instance's model editor the user may use; None if none of it."""
    if user is None or not user.is_authenticated:
        return None
    if InstanceConfig.permission_policy().user_has_permission_for_instance(user, 'change', instance):
        return EditorAccess.FULL
    if is_dataset_contributor(user, instance):
        return EditorAccess.DATASETS
    return None
