"""
Person groups and the dataset grants they hold, for instance admins.

An admin puts instance members into topic groups and gives a group the viewer or editor
role on datasets; the dataset permission policy then lets the members view or edit those
datasets (`docs/plans/dataset-contributor-access.md`). The mutations are merged into
`instanceAdmin`, so they share its admin check, and each also requires the instance's
`enable_user_management` feature.
"""

import enum
from typing import TYPE_CHECKING, Annotated
from uuid import UUID

import strawberry as sb
import strawberry_django
from django.db import IntegrityError, models, transaction

from kausal_common.datasets.models import Dataset
from kausal_common.people.models import ObjectRole
from kausal_common.strawberry.errors import GraphQLValidationError, NotFoundError

from paths import gql

from nodes.membership import is_active_member, user_is_instance_admin
from nodes.models import InstanceConfig
from people.models import DatasetGroupPermission, Person, PersonGroup
from users.graphql.helpers import require_user_management_enabled, resolve_user_by_id
from users.models import User
from users.signals import user_permissions_changed

if TYPE_CHECKING:
    from users.schema import UserType


_name_field = PersonGroup._meta.get_field('name')
assert isinstance(_name_field, models.CharField)
GROUP_NAME_MAX_LENGTH: int = _name_field.max_length or 200


@sb.enum(
    name='DatasetGrantRole',
    description=(
        "A group's role on a dataset. Viewers may read it, editors may also change its data. "
        'ADMIN, which also allows deleting the dataset, can be read but not granted: deleting '
        'datasets is left to instance admins.'
    ),
)
class DatasetGrantRole(enum.Enum):
    VIEWER = ObjectRole.VIEWER.value
    EDITOR = ObjectRole.EDITOR.value
    ADMIN = ObjectRole.ADMIN.value


@strawberry_django.type(PersonGroup, name='PersonGroup', description='A group of instance members, e.g. one per topic.')
class PersonGroupType:
    name: sb.auto

    @strawberry_django.field
    @staticmethod
    def id(root: sb.Parent[PersonGroup]) -> sb.ID:
        return sb.ID(str(root.uuid))

    @strawberry_django.field(
        graphql_type=list[Annotated['UserType', sb.lazy('users.schema')]],
        description='The members, as user accounts.',
    )
    @staticmethod
    def members(root: sb.Parent[PersonGroup]) -> list[User]:
        return list(User.objects.filter(person__person_groups=root).order_by('last_name', 'first_name', 'email'))


@sb.type(name='DatasetGroupGrant', description='A role that a person group holds on a dataset.')
class DatasetGroupGrantType:
    group: PersonGroup = sb.field(graphql_type=PersonGroupType)
    role: DatasetGrantRole

    @classmethod
    def from_model(cls, grant: DatasetGroupPermission) -> DatasetGroupGrantType:
        return cls(group=grant.group, role=DatasetGrantRole(grant.role))


def instance_person_groups(user: User, instance: InstanceConfig) -> list[PersonGroup]:
    """Return the instance's person groups, or nothing unless the user administers the instance."""
    if not user_is_instance_admin(user, instance):
        return []
    return list(PersonGroup.objects.filter(instance=instance).order_by('name'))


def dataset_group_grants(user: User, dataset: Dataset) -> list[DatasetGroupGrantType]:
    """Return the group grants on a dataset, or nothing unless the user administers its instance."""
    if not user_is_instance_admin(user, dataset.scope_instance):
        return []
    grants = DatasetGroupPermission.objects.filter(object=dataset).select_related('group').order_by('group__name')
    return [DatasetGroupGrantType.from_model(grant) for grant in grants]


def _parse_uuid(info: gql.Info, value: str, what: str) -> UUID:
    try:
        return UUID(str(value))
    except ValueError, AttributeError:
        raise NotFoundError(info, f'{what} not found') from None


def _resolve_group(info: gql.Info, instance: InstanceConfig, group_id: str) -> PersonGroup:
    group = PersonGroup.objects.filter(instance=instance, uuid=_parse_uuid(info, group_id, 'Person group')).first()
    if group is None:
        raise NotFoundError(info, 'Person group not found')
    return group


def _resolve_dataset(info: gql.Info, instance: InstanceConfig, dataset_id: str) -> Dataset:
    dataset_uuid = _parse_uuid(info, dataset_id, 'Dataset')
    dataset = Dataset.objects.get_queryset().governed_by_instance(instance).filter(uuid=dataset_uuid).first()
    if dataset is None:
        raise NotFoundError(info, 'Dataset not found')
    return dataset


def _clean_group_name(info: gql.Info, instance: InstanceConfig, name: str, *, exclude: PersonGroup | None = None) -> str:
    cleaned = name.strip()
    if not cleaned:
        raise GraphQLValidationError(info, 'A group needs a name.', code='invalid_group_name')
    if len(cleaned) > GROUP_NAME_MAX_LENGTH:
        raise GraphQLValidationError(
            info, f'A group name can be at most {GROUP_NAME_MAX_LENGTH} characters.', code='invalid_group_name'
        )
    taken = PersonGroup.objects.filter(instance=instance, name=cleaned)
    if exclude is not None:
        taken = taken.exclude(pk=exclude.pk)
    if taken.exists():
        raise GraphQLValidationError(info, f'This instance already has a group named "{cleaned}".', code='group_name_taken')
    return cleaned


def _refresh_access(users: list[User]) -> None:
    """
    Recompute the admin access of users whom a change took out of a group.

    The `people.signals` handlers miss them: on a member's removal they notify only the
    members who remain, and a group's deletion has removed the memberships before the
    deleted grants are handled.
    """
    for user in users:
        user_permissions_changed.send(sender=PersonGroup, user=user)


@sb.type
class PersonGroupMutation:
    instance: sb.Private[InstanceConfig]

    @gql.mutation(description='Create a person group in this instance.', graphql_type=PersonGroupType)
    @staticmethod
    def create_person_group(info: gql.Info, root: sb.Parent['PersonGroupMutation'], name: str) -> PersonGroup:
        ic = root.instance
        require_user_management_enabled(info, ic)
        cleaned = _clean_group_name(info, ic, name)
        try:
            with transaction.atomic():
                return PersonGroup.objects.create(instance=ic, name=cleaned)
        except IntegrityError:
            raise GraphQLValidationError(
                info, f'This instance already has a group named "{cleaned}".', code='group_name_taken'
            ) from None

    @gql.mutation(description='Rename a person group.', graphql_type=PersonGroupType)
    @staticmethod
    def rename_person_group(info: gql.Info, root: sb.Parent['PersonGroupMutation'], group_id: sb.ID, name: str) -> PersonGroup:
        ic = root.instance
        require_user_management_enabled(info, ic)
        group = _resolve_group(info, ic, str(group_id))
        group.name = _clean_group_name(info, ic, name, exclude=group)
        try:
            with transaction.atomic():
                group.save(update_fields=['name'])
        except IntegrityError:
            raise GraphQLValidationError(
                info, f'This instance already has a group named "{group.name}".', code='group_name_taken'
            ) from None
        return group

    @gql.mutation(description="Delete a person group, together with its dataset grants. The members' accounts are kept.")
    @staticmethod
    def delete_person_group(info: gql.Info, root: sb.Parent['PersonGroupMutation'], group_id: sb.ID) -> None:
        ic = root.instance
        require_user_management_enabled(info, ic)
        group = _resolve_group(info, ic, str(group_id))
        with transaction.atomic():
            members = list(User.objects.filter(person__person_groups=group))
            group.delete()
            _refresh_access(members)

    @gql.mutation(
        description=(
            'Add an instance member to a person group. A member who has no person record yet gets one, linked to their account.'
        ),
        graphql_type=PersonGroupType,
    )
    @staticmethod
    def add_person_group_member(
        info: gql.Info, root: sb.Parent['PersonGroupMutation'], group_id: sb.ID, user_id: sb.ID
    ) -> PersonGroup:
        ic = root.instance
        require_user_management_enabled(info, ic)
        group = _resolve_group(info, ic, str(group_id))
        user = resolve_user_by_id(info, str(user_id))
        if not is_active_member(ic, user):
            raise GraphQLValidationError(
                info, 'Only active members of this instance can be added to its groups.', code='not_a_member'
            )
        with transaction.atomic():
            person = Person.get_or_create_for_user(user, ic.organization)
            if not group.persons.filter(pk=person.pk).exists():
                group.persons.add(person)
        return group

    @gql.mutation(description='Remove a member from a person group.', graphql_type=PersonGroupType)
    @staticmethod
    def remove_person_group_member(
        info: gql.Info, root: sb.Parent['PersonGroupMutation'], group_id: sb.ID, user_id: sb.ID
    ) -> PersonGroup:
        ic = root.instance
        require_user_management_enabled(info, ic)
        group = _resolve_group(info, ic, str(group_id))
        user = resolve_user_by_id(info, str(user_id))
        person = group.persons.filter(user=user).first()
        if person is None:
            raise NotFoundError(info, 'The user is not a member of this group')
        with transaction.atomic():
            group.persons.remove(person)
            _refresh_access([user])
        return group

    @gql.mutation(
        description="Give a person group a role on a dataset of this instance, replacing the group's previous role on it.",
        graphql_type=DatasetGroupGrantType,
    )
    @staticmethod
    def set_dataset_group_role(
        info: gql.Info,
        root: sb.Parent['PersonGroupMutation'],
        dataset_id: sb.ID,
        group_id: sb.ID,
        role: DatasetGrantRole,
    ) -> DatasetGroupGrantType:
        ic = root.instance
        require_user_management_enabled(info, ic)
        if role == DatasetGrantRole.ADMIN:
            raise GraphQLValidationError(
                info,
                'Groups can be given the viewer or editor role; deleting datasets is left to instance admins.',
                code='invalid_role',
            )
        dataset = _resolve_dataset(info, ic, str(dataset_id))
        group = _resolve_group(info, ic, str(group_id))
        with transaction.atomic():
            grant, _ = DatasetGroupPermission.objects.update_or_create(
                group=group, object=dataset, defaults={'role': ObjectRole(role.value)}
            )
        return DatasetGroupGrantType.from_model(grant)

    @gql.mutation(description="Remove a person group's role on a dataset.")
    @staticmethod
    def remove_dataset_group_role(
        info: gql.Info, root: sb.Parent['PersonGroupMutation'], dataset_id: sb.ID, group_id: sb.ID
    ) -> None:
        ic = root.instance
        require_user_management_enabled(info, ic)
        dataset = _resolve_dataset(info, ic, str(dataset_id))
        group = _resolve_group(info, ic, str(group_id))
        grant = DatasetGroupPermission.objects.filter(group=group, object=dataset).first()
        if grant is None:
            raise NotFoundError(info, 'The group has no role on this dataset')
        grant.delete()
