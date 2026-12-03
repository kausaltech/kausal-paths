"""Tests for the person-group and dataset-grant API of instance admins."""

from typing import TYPE_CHECKING, Any

from django.contrib.contenttypes.models import ContentType

import pytest

from kausal_common.datasets.models import Dataset, DatasetSchema, DatasetSchemaScope
from kausal_common.people.models import ObjectRole

from nodes.models import InstanceConfig
from nodes.roles import SubsectorAdminRole
from nodes.tests.factories import InstanceConfigFactory
from people.graphql import DatasetGrantRole, dataset_group_grants
from people.models import DatasetGroupPermission, Person, PersonGroup
from people.tests.factories import PersonFactory
from users.models import User

if TYPE_CHECKING:
    from django.test import Client

    from paths.tests.graphql import PathsTestClient


pytestmark = pytest.mark.django_db


@pytest.fixture
def gql_client(client: Client) -> PathsTestClient:
    from paths.tests.graphql import PathsTestClient

    return PathsTestClient(client)


def _enable_user_management(ic: InstanceConfig) -> InstanceConfig:
    ic.create_or_update_instance_groups()
    spec = ic.spec
    assert spec is not None
    spec.features.enable_user_management = True
    ic.spec = spec
    ic.save(update_fields=['spec'])
    ic.refresh_from_db()
    return ic


@pytest.fixture
def managed_instance(instance_config: InstanceConfig) -> InstanceConfig:
    return _enable_user_management(instance_config)


@pytest.fixture
def admin_user(managed_instance: InstanceConfig) -> User:
    user = User.objects.create_user(username='admin', email='admin@example.com', password='Sufficient1!', is_staff=False)
    managed_instance.permission_policy().admin_role.assign_user(managed_instance, user)
    return user


@pytest.fixture
def member_user(managed_instance: InstanceConfig) -> User:
    """Return an instance viewer who registered through the model editor: not staff, and without a Person."""
    user = User.objects.create_user(
        username='member', email='member@example.com', password='Sufficient1!', is_staff=False, first_name='Mia'
    )
    managed_instance.permission_policy().viewer_role.assign_user(managed_instance, user)
    return user


@pytest.fixture
def outsider_user() -> User:
    return User.objects.create_user(username='outsider', email='outsider@example.com', password='Sufficient1!')


def _make_dataset(ic: InstanceConfig, name: str = 'Schema') -> Dataset:
    content_type = ContentType.objects.get_for_model(InstanceConfig)
    schema = DatasetSchema.objects.create(name=name)
    DatasetSchemaScope.objects.create(schema=schema, scope_content_type=content_type, scope_id=ic.pk)
    return Dataset.objects.create(schema=schema, scope_content_type=content_type, scope_id=ic.pk)


@pytest.fixture
def dataset(managed_instance: InstanceConfig) -> Dataset:
    return _make_dataset(managed_instance)


def _admin_mutation(gql_client: PathsTestClient, ic: InstanceConfig, body: str, variables: dict[str, Any]) -> dict[str, Any]:
    params = ''.join(f', ${name}: {kind}' for name, kind in _VARIABLE_TYPES.items() if name in variables)
    query = f'mutation M($instanceId: ID!{params}) {{ instanceAdmin(instanceId: $instanceId) {{ {body} }} }}'
    return gql_client.query_data(query, variables={'instanceId': ic.identifier, **variables})['instanceAdmin']


def _admin_mutation_errors(
    gql_client: PathsTestClient, ic: InstanceConfig, body: str, variables: dict[str, Any]
) -> list[dict[str, Any]]:
    params = ''.join(f', ${name}: {kind}' for name, kind in _VARIABLE_TYPES.items() if name in variables)
    query = f'mutation M($instanceId: ID!{params}) {{ instanceAdmin(instanceId: $instanceId) {{ {body} }} }}'
    return [dict(error) for error in gql_client.query_errors(query, variables={'instanceId': ic.identifier, **variables})]


_VARIABLE_TYPES = {
    'name': 'String!',
    'groupId': 'ID!',
    'userId': 'ID!',
    'datasetId': 'ID!',
    'role': 'DatasetGrantRole!',
}

CREATE = 'createPersonGroup(name: $name) { ... on PersonGroup { id name members { id } } }'
RENAME = 'renamePersonGroup(groupId: $groupId, name: $name) { ... on PersonGroup { id name } }'
DELETE = 'deletePersonGroup(groupId: $groupId) { __typename }'
ADD_MEMBER = 'addPersonGroupMember(groupId: $groupId, userId: $userId) { ... on PersonGroup { id members { id email } } }'
REMOVE_MEMBER = 'removePersonGroupMember(groupId: $groupId, userId: $userId) { ... on PersonGroup { id members { id } } }'
SET_ROLE = (
    'setDatasetGroupRole(datasetId: $datasetId, groupId: $groupId, role: $role) '
    '{ ... on DatasetGroupGrant { group { id name } role } }'
)
REMOVE_ROLE = 'removeDatasetGroupRole(datasetId: $datasetId, groupId: $groupId) { __typename }'


def _error_codes(errors: list[dict[str, Any]]) -> list[str | None]:
    return [(error.get('extensions') or {}).get('code') for error in errors]


def _has_subsector_role(user: User) -> bool:
    return user.groups.filter(pk=SubsectorAdminRole().get_group().pk).exists()


# ----------------------------------------------------------------------
# Who counts as an admin
# ----------------------------------------------------------------------


VIEWER_IS_ADMIN = '{ instance { viewerIsAdmin users { user { id } } } }'


def test_superuser_administers_an_instance_without_owner_or_members(
    client: Client, gql_client: PathsTestClient, managed_instance: InstanceConfig
) -> None:
    """The UI must not infer admin rights from the member list, which can be empty."""
    assert managed_instance.owned_by_id is None
    superuser = User.objects.create_superuser(username='root', email='root@example.com', password='Sufficient1!')
    client.force_login(superuser)
    gql_client.set_instance(managed_instance)
    instance = gql_client.query_data(VIEWER_IS_ADMIN)['instance']
    assert instance == {'viewerIsAdmin': True, 'users': []}


@pytest.mark.parametrize(('user_fixture', 'expected'), [('admin_user', True), ('member_user', False)])
def test_viewer_is_admin_follows_the_role(
    request: pytest.FixtureRequest,
    client: Client,
    gql_client: PathsTestClient,
    managed_instance: InstanceConfig,
    user_fixture: str,
    expected: bool,
) -> None:
    user: User = request.getfixturevalue(user_fixture)
    client.force_login(user)
    gql_client.set_instance(managed_instance)
    assert gql_client.query_data(VIEWER_IS_ADMIN)['instance']['viewerIsAdmin'] is expected


# ----------------------------------------------------------------------
# Groups
# ----------------------------------------------------------------------


def test_admin_creates_renames_and_deletes_a_group(
    gql_client: PathsTestClient, client: Client, managed_instance: InstanceConfig, admin_user: User
) -> None:
    client.force_login(admin_user)
    created = _admin_mutation(gql_client, managed_instance, CREATE, {'name': '  Buildings  '})['createPersonGroup']
    assert created['name'] == 'Buildings'
    assert created['members'] == []
    group = PersonGroup.objects.get(instance=managed_instance, name='Buildings')
    assert created['id'] == str(group.uuid)

    renamed = _admin_mutation(gql_client, managed_instance, RENAME, {'groupId': created['id'], 'name': 'Mobility'})
    assert renamed['renamePersonGroup']['name'] == 'Mobility'

    deleted = _admin_mutation(gql_client, managed_instance, DELETE, {'groupId': created['id']})
    # A mutation without a result answers null on success; the UI relies on this.
    assert deleted['deletePersonGroup'] is None
    assert not PersonGroup.objects.filter(pk=group.pk).exists()


def test_group_names_are_unique_per_instance_and_not_empty(
    gql_client: PathsTestClient, client: Client, managed_instance: InstanceConfig, admin_user: User
) -> None:
    client.force_login(admin_user)
    PersonGroup.objects.create(instance=managed_instance, name='Buildings')
    other = PersonGroup.objects.create(instance=managed_instance, name='Waste')

    errors = _admin_mutation_errors(gql_client, managed_instance, CREATE, {'name': 'Buildings'})
    assert _error_codes(errors) == ['group_name_taken']
    errors = _admin_mutation_errors(gql_client, managed_instance, RENAME, {'groupId': str(other.uuid), 'name': 'Buildings'})
    assert _error_codes(errors) == ['group_name_taken']
    errors = _admin_mutation_errors(gql_client, managed_instance, CREATE, {'name': '   '})
    assert _error_codes(errors) == ['invalid_group_name']


def test_same_group_name_is_allowed_in_another_instance(
    gql_client: PathsTestClient, client: Client, managed_instance: InstanceConfig, admin_user: User
) -> None:
    other_instance = InstanceConfigFactory.create(identifier='other-instance', name='Other instance')
    PersonGroup.objects.create(instance=other_instance, name='Buildings')
    client.force_login(admin_user)
    created = _admin_mutation(gql_client, managed_instance, CREATE, {'name': 'Buildings'})['createPersonGroup']
    assert created['name'] == 'Buildings'


def test_non_admin_cannot_manage_groups(
    gql_client: PathsTestClient, client: Client, managed_instance: InstanceConfig, member_user: User
) -> None:
    client.force_login(member_user)
    errors = _admin_mutation_errors(gql_client, managed_instance, CREATE, {'name': 'Buildings'})
    assert errors
    assert not PersonGroup.objects.filter(instance=managed_instance).exists()


def test_group_mutations_require_user_management(
    gql_client: PathsTestClient, client: Client, instance_config: InstanceConfig
) -> None:
    instance_config.create_or_update_instance_groups()
    admin = User.objects.create_user(username='admin2', email='admin2@example.com', password='Sufficient1!')
    instance_config.permission_policy().admin_role.assign_user(instance_config, admin)
    client.force_login(admin)
    errors = _admin_mutation_errors(gql_client, instance_config, CREATE, {'name': 'Buildings'})
    assert _error_codes(errors) == ['user_management_disabled']


def test_a_group_of_another_instance_is_not_found(
    gql_client: PathsTestClient, client: Client, managed_instance: InstanceConfig, admin_user: User
) -> None:
    other_instance = InstanceConfigFactory.create(identifier='other-instance', name='Other instance')
    foreign = PersonGroup.objects.create(instance=other_instance, name='Theirs')
    client.force_login(admin_user)
    errors = _admin_mutation_errors(gql_client, managed_instance, RENAME, {'groupId': str(foreign.uuid), 'name': 'Ours'})
    assert errors
    foreign.refresh_from_db()
    assert foreign.name == 'Theirs'


# ----------------------------------------------------------------------
# Members
# ----------------------------------------------------------------------


def test_adding_a_member_creates_a_person_without_changing_the_user(
    gql_client: PathsTestClient, client: Client, managed_instance: InstanceConfig, admin_user: User, member_user: User
) -> None:
    group = PersonGroup.objects.create(instance=managed_instance, name='Buildings')
    assert not Person.objects.filter(user=member_user).exists()
    client.force_login(admin_user)

    data = _admin_mutation(
        gql_client, managed_instance, ADD_MEMBER, {'groupId': str(group.uuid), 'userId': str(member_user.uuid)}
    )
    assert data['addPersonGroupMember']['members'] == [{'id': str(member_user.uuid), 'email': member_user.email}]

    person = Person.objects.get(user=member_user)
    assert person.organization == managed_instance.organization
    assert group.persons.filter(pk=person.pk).exists()
    member_user.refresh_from_db()
    # Person.save() would have made the user staff, admitting them to the Wagtail admin.
    assert member_user.is_staff is False
    assert member_user.first_name == 'Mia'


def test_adding_a_member_reuses_their_person_and_is_idempotent(
    gql_client: PathsTestClient, client: Client, managed_instance: InstanceConfig, admin_user: User
) -> None:
    person = PersonFactory.create(email='existing@example.com')
    user = person.user
    assert user is not None
    managed_instance.permission_policy().viewer_role.assign_user(managed_instance, user)
    group = PersonGroup.objects.create(instance=managed_instance, name='Buildings')
    client.force_login(admin_user)

    variables = {'groupId': str(group.uuid), 'userId': str(user.uuid)}
    _admin_mutation(gql_client, managed_instance, ADD_MEMBER, variables)
    _admin_mutation(gql_client, managed_instance, ADD_MEMBER, variables)
    assert Person.objects.filter(user=user).count() == 1
    assert list(group.persons.all()) == [person]


def test_only_instance_members_can_join_a_group(
    gql_client: PathsTestClient, client: Client, managed_instance: InstanceConfig, admin_user: User, outsider_user: User
) -> None:
    group = PersonGroup.objects.create(instance=managed_instance, name='Buildings')
    client.force_login(admin_user)
    errors = _admin_mutation_errors(
        gql_client, managed_instance, ADD_MEMBER, {'groupId': str(group.uuid), 'userId': str(outsider_user.uuid)}
    )
    assert _error_codes(errors) == ['not_a_member']
    assert not group.persons.exists()


# ----------------------------------------------------------------------
# Dataset grants
# ----------------------------------------------------------------------


def _group_with_member(ic: InstanceConfig, user: User, name: str = 'Buildings') -> PersonGroup:
    group = PersonGroup.objects.create(instance=ic, name=name)
    group.persons.add(Person.get_or_create_for_user(user, ic.organization))
    return group


def test_editor_grant_lets_members_view_and_change_the_dataset(
    gql_client: PathsTestClient,
    client: Client,
    managed_instance: InstanceConfig,
    admin_user: User,
    member_user: User,
    dataset: Dataset,
) -> None:
    other_dataset = _make_dataset(managed_instance, 'Other')
    group = _group_with_member(managed_instance, member_user)
    assert not Dataset.objects.get_queryset().modifiable_by(member_user).filter(pk=dataset.pk).exists()
    client.force_login(admin_user)

    data = _admin_mutation(
        gql_client,
        managed_instance,
        SET_ROLE,
        {'datasetId': str(dataset.uuid), 'groupId': str(group.uuid), 'role': 'EDITOR'},
    )
    assert data['setDatasetGroupRole'] == {'group': {'id': str(group.uuid), 'name': 'Buildings'}, 'role': 'EDITOR'}

    # The member is an instance viewer, so the role already shows them every dataset; the grant adds change.
    qs = Dataset.objects.get_queryset()
    assert set(qs.modifiable_by(member_user).values_list('pk', flat=True)) == {dataset.pk}
    assert other_dataset.pk in qs.viewable_by(member_user).values_list('pk', flat=True)
    assert _has_subsector_role(member_user)


def test_setting_a_role_again_replaces_it(
    gql_client: PathsTestClient,
    client: Client,
    managed_instance: InstanceConfig,
    admin_user: User,
    member_user: User,
    dataset: Dataset,
) -> None:
    group = _group_with_member(managed_instance, member_user)
    client.force_login(admin_user)
    base = {'datasetId': str(dataset.uuid), 'groupId': str(group.uuid)}
    _admin_mutation(gql_client, managed_instance, SET_ROLE, {**base, 'role': 'EDITOR'})
    _admin_mutation(gql_client, managed_instance, SET_ROLE, {**base, 'role': 'VIEWER'})

    grants = DatasetGroupPermission.objects.filter(group=group, object=dataset)
    assert [grant.role for grant in grants] == [ObjectRole.VIEWER]
    assert not Dataset.objects.get_queryset().modifiable_by(member_user).filter(pk=dataset.pk).exists()


def test_admin_role_cannot_be_granted(
    gql_client: PathsTestClient, client: Client, managed_instance: InstanceConfig, admin_user: User, dataset: Dataset
) -> None:
    group = PersonGroup.objects.create(instance=managed_instance, name='Buildings')
    client.force_login(admin_user)
    errors = _admin_mutation_errors(
        gql_client,
        managed_instance,
        SET_ROLE,
        {'datasetId': str(dataset.uuid), 'groupId': str(group.uuid), 'role': 'ADMIN'},
    )
    assert _error_codes(errors) == ['invalid_role']
    assert not DatasetGroupPermission.objects.exists()


def test_a_dataset_of_another_instance_cannot_be_granted(
    gql_client: PathsTestClient, client: Client, managed_instance: InstanceConfig, admin_user: User
) -> None:
    foreign_dataset = _make_dataset(InstanceConfigFactory.create(identifier='other-instance', name='Other instance'))
    group = PersonGroup.objects.create(instance=managed_instance, name='Buildings')
    client.force_login(admin_user)
    errors = _admin_mutation_errors(
        gql_client,
        managed_instance,
        SET_ROLE,
        {'datasetId': str(foreign_dataset.uuid), 'groupId': str(group.uuid), 'role': 'EDITOR'},
    )
    assert errors
    assert not DatasetGroupPermission.objects.exists()


def test_removing_the_role_takes_the_access_away(
    gql_client: PathsTestClient,
    client: Client,
    managed_instance: InstanceConfig,
    admin_user: User,
    member_user: User,
    dataset: Dataset,
) -> None:
    group = _group_with_member(managed_instance, member_user)
    DatasetGroupPermission.objects.create(group=group, object=dataset, role=ObjectRole.EDITOR)
    client.force_login(admin_user)
    _admin_mutation(gql_client, managed_instance, REMOVE_ROLE, {'datasetId': str(dataset.uuid), 'groupId': str(group.uuid)})

    assert not DatasetGroupPermission.objects.exists()
    assert not Dataset.objects.get_queryset().modifiable_by(member_user).filter(pk=dataset.pk).exists()
    assert not _has_subsector_role(member_user)


def test_removing_a_member_takes_their_access_away(
    gql_client: PathsTestClient,
    client: Client,
    managed_instance: InstanceConfig,
    admin_user: User,
    member_user: User,
    dataset: Dataset,
) -> None:
    group = _group_with_member(managed_instance, member_user)
    DatasetGroupPermission.objects.create(group=group, object=dataset, role=ObjectRole.EDITOR)
    assert _has_subsector_role(member_user)
    client.force_login(admin_user)

    data = _admin_mutation(
        gql_client, managed_instance, REMOVE_MEMBER, {'groupId': str(group.uuid), 'userId': str(member_user.uuid)}
    )
    assert data['removePersonGroupMember']['members'] == []
    assert not Dataset.objects.get_queryset().modifiable_by(member_user).filter(pk=dataset.pk).exists()
    assert not _has_subsector_role(member_user)


def test_deleting_a_group_takes_its_members_access_away(
    gql_client: PathsTestClient,
    client: Client,
    managed_instance: InstanceConfig,
    admin_user: User,
    member_user: User,
    dataset: Dataset,
) -> None:
    group = _group_with_member(managed_instance, member_user)
    DatasetGroupPermission.objects.create(group=group, object=dataset, role=ObjectRole.EDITOR)
    assert _has_subsector_role(member_user)
    client.force_login(admin_user)

    _admin_mutation(gql_client, managed_instance, DELETE, {'groupId': str(group.uuid)})
    assert not DatasetGroupPermission.objects.exists()
    assert not Dataset.objects.get_queryset().modifiable_by(member_user).filter(pk=dataset.pk).exists()
    assert not _has_subsector_role(member_user)


# ----------------------------------------------------------------------
# Queries
# ----------------------------------------------------------------------


PERSON_GROUPS_QUERY = '{ instance { personGroups { id name members { id } } } }'


def test_person_groups_are_listed_for_admins_only(
    gql_client: PathsTestClient, client: Client, managed_instance: InstanceConfig, admin_user: User, member_user: User
) -> None:
    group = _group_with_member(managed_instance, member_user)
    gql_client.set_instance(managed_instance)

    client.force_login(admin_user)
    groups = gql_client.query_data(PERSON_GROUPS_QUERY)['instance']['personGroups']
    assert groups == [{'id': str(group.uuid), 'name': 'Buildings', 'members': [{'id': str(member_user.uuid)}]}]

    client.force_login(member_user)
    assert gql_client.query_data(PERSON_GROUPS_QUERY)['instance']['personGroups'] == []


def test_dataset_group_grants_are_visible_to_admins_only(
    managed_instance: InstanceConfig, admin_user: User, member_user: User, dataset: Dataset
) -> None:
    group = _group_with_member(managed_instance, member_user)
    DatasetGroupPermission.objects.create(group=group, object=dataset, role=ObjectRole.EDITOR)

    grants = dataset_group_grants(admin_user, dataset)
    assert [(grant.group, grant.role) for grant in grants] == [(group, DatasetGrantRole.EDITOR)]
    assert dataset_group_grants(member_user, dataset) == []


def test_viewer_grant_gives_view_to_a_user_without_an_instance_role(
    managed_instance: InstanceConfig, outsider_user: User, dataset: Dataset
) -> None:
    """A grant is the only way in for a user with no instance role, and gives no more than its role."""
    other_dataset = _make_dataset(managed_instance, 'Other')
    group = _group_with_member(managed_instance, outsider_user)
    qs = Dataset.objects.get_queryset()
    assert not qs.viewable_by(outsider_user).filter(pk__in=[dataset.pk, other_dataset.pk]).exists()

    DatasetGroupPermission.objects.create(group=group, object=dataset, role=ObjectRole.VIEWER)
    assert set(qs.viewable_by(outsider_user).values_list('pk', flat=True)) == {dataset.pk}
    assert not qs.modifiable_by(outsider_user).exists()
