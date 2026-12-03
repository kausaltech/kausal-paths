"""
Tests for dataset contributors' access to the model editor.

A contributor holds a dataset grant on an instance without being able to change the
instance. They get `EditorAccess.DATASETS`: the editor's dataset part, limited to their
datasets, and nothing else. See docs/plans/dataset-contributor-access.md, step 3.
"""

from typing import TYPE_CHECKING, Any

from django.contrib.contenttypes.models import ContentType
from strawberry.types.base import get_object_definition

import pytest

from kausal_common.datasets.models import Dataset, DatasetMetric, DatasetSchemaScope
from kausal_common.datasets.tests.factories import DatasetFactory, DatasetMetricFactory, DatasetSchemaFactory
from kausal_common.people.models import ObjectRole

from nodes.defs.instance_defs import InstanceModelSpec, YearsSpec
from nodes.editor_access import EditorAccess, editor_access, is_dataset_contributor
from nodes.graphql.editor import InstanceEditorMutation
from nodes.graphql.editor_guard import OPEN_FIELDS_ATTR, FullEditorAccessOnly
from nodes.graphql.types.instance import InstanceEditorFields
from nodes.membership import set_member_role, suspend_member
from nodes.models import InstanceConfig, InstanceMemberRole
from nodes.tests.factories import InstanceConfigFactory, InstanceFactory
from people.models import DatasetGroupPermission, Person, PersonGroup
from users.models import User

if TYPE_CHECKING:
    from django.test import Client

    from paths.tests.graphql import PathsTestClient


pytestmark = pytest.mark.django_db


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------


@pytest.fixture
def ic() -> InstanceConfig:
    instance = InstanceFactory.create()
    spec = InstanceModelSpec(years=YearsSpec(reference=2020, min_historical=2010, max_historical=2022, target=2030))
    ic = InstanceConfigFactory.create(
        identifier=instance.id, instance=instance, config_source='database', owner='Test Owner', spec=spec
    )
    ic.create_or_update_instance_groups()
    return ic


def _make_dataset(ic: InstanceConfig, name: str) -> tuple[Dataset, DatasetMetric]:
    schema = DatasetSchemaFactory.create(name=name)
    DatasetSchemaScope.objects.create(schema=schema, scope_content_type=ContentType.objects.get_for_model(ic), scope_id=ic.pk)
    metric = DatasetMetricFactory.create(schema=schema, name='emissions', label=name, unit='t/a')
    return DatasetFactory.create(schema=schema, scope=ic), metric


@pytest.fixture
def granted(ic: InstanceConfig) -> tuple[Dataset, DatasetMetric]:
    return _make_dataset(ic, 'Buildings')


@pytest.fixture
def other(ic: InstanceConfig) -> Dataset:
    return _make_dataset(ic, 'Waste')[0]


def _user(name: str) -> User:
    return User.objects.create_user(username=name, email=f'{name}@example.com', password='Sufficient1!', is_staff=False)


def _member(ic: InstanceConfig, name: str, role: InstanceMemberRole) -> User:
    """
    Return a user with an instance role, fetched again.

    `set_member_role` reads the user's roles before it changes them, and the user object
    caches what it read; a request always starts from a fresh user.
    """
    user = _user(name)
    set_member_role(ic, user, role, actor=None)
    return User.objects.get(pk=user.pk)


def _grant(ic: InstanceConfig, user: User, dataset: Dataset, role: ObjectRole = ObjectRole.EDITOR) -> None:
    group = PersonGroup.objects.create(instance=ic, name=f'Team of {user.username}')
    person = Person.get_or_create_for_user(user, ic.organization)
    group.persons.add(person)
    DatasetGroupPermission.objects.create(group=group, object=dataset, role=role)


@pytest.fixture
def contributor(ic: InstanceConfig, granted: tuple[Dataset, DatasetMetric]) -> User:
    """Return an instance viewer whose group may edit the Buildings dataset."""
    user = _member(ic, 'contributor', InstanceMemberRole.VIEWER)
    _grant(ic, user, granted[0])
    return user


@pytest.fixture
def gql_client(client: Client, ic: InstanceConfig) -> PathsTestClient:
    from paths.tests.graphql import PathsTestClient

    tc = PathsTestClient(client)
    tc.set_instance(ic)
    return tc


# ----------------------------------------------------------------------
# Default-deny
# ----------------------------------------------------------------------

OPEN_EDITOR_FIELDS = {
    'access',
    'config_source',
    'is_locked',
    'live',
    'has_unpublished_changes',
    'draft_head_token',
    'first_published_at',
    'last_published_at',
    'datasets',
    'dataset',
    'data_sources',
    'dimensions',
    'quantity_kinds',
}
OPEN_MUTATION_FIELDS = {'dataset_editor'}


@pytest.mark.parametrize(
    ('cls', 'expected_open'),
    [(InstanceEditorFields, OPEN_EDITOR_FIELDS), (InstanceEditorMutation, OPEN_MUTATION_FIELDS)],
)
def test_every_editor_field_is_open_or_guarded(cls: type, expected_open: set[str]) -> None:
    """
    Opening a field to contributors is a decision: it must be made here as well.

    Every other field must carry the guard, which a field added later gets from the
    class decorator without anyone remembering to add it.
    """
    assert getattr(cls, OPEN_FIELDS_ATTR) == expected_open
    definition = get_object_definition(cls, strict=True)
    for field in definition.fields:
        guarded = any(isinstance(extension, FullEditorAccessOnly) for extension in field.extensions)
        assert guarded != (field.python_name in expected_open), field.python_name


# ----------------------------------------------------------------------
# Who gets which access
# ----------------------------------------------------------------------


def test_editors_get_the_whole_editor(ic: InstanceConfig) -> None:
    editor = _member(ic, 'editor', InstanceMemberRole.EDITOR)
    superuser = User.objects.create_superuser(username='root', email='root@example.com', password='Sufficient1!')
    assert editor_access(editor, ic) is EditorAccess.FULL
    assert editor_access(superuser, ic) is EditorAccess.FULL


def test_a_grant_makes_a_contributor(ic: InstanceConfig, contributor: User, granted: tuple[Dataset, Any]) -> None:
    assert editor_access(contributor, ic) is EditorAccess.DATASETS
    # The instance role is not what admits them: a grant alone does.
    grant_only = _user('grant_only')
    _grant(ic, grant_only, granted[0], ObjectRole.VIEWER)
    assert editor_access(grant_only, ic) is EditorAccess.DATASETS


def test_no_grant_no_editor(ic: InstanceConfig) -> None:
    viewer = _member(ic, 'viewer', InstanceMemberRole.VIEWER)
    assert editor_access(viewer, ic) is None
    assert editor_access(_user('outsider'), ic) is None
    assert editor_access(None, ic) is None


def test_a_grant_on_another_instance_does_not_count(ic: InstanceConfig) -> None:
    elsewhere = InstanceConfigFactory.create(name='Other instance')
    foreign, _ = _make_dataset(elsewhere, 'Elsewhere')
    user = _user('elsewhere')
    _grant(elsewhere, user, foreign)
    assert editor_access(user, elsewhere) is EditorAccess.DATASETS
    assert editor_access(user, ic) is None


def test_suspension_ends_the_grants(ic: InstanceConfig, contributor: User, granted: tuple[Dataset, Any]) -> None:
    dataset = granted[0]
    assert Dataset.objects.get_queryset().modifiable_by(contributor).filter(pk=dataset.pk).exists()
    suspend_member(ic, contributor, actor=None)
    assert editor_access(contributor, ic) is None
    assert not Dataset.objects.get_queryset().viewable_by(contributor).filter(pk=dataset.pk).exists()
    assert not Dataset.objects.get_queryset().modifiable_by(contributor).filter(pk=dataset.pk).exists()


def test_a_locked_instance_admits_no_contributors(ic: InstanceConfig, contributor: User) -> None:
    ic.is_locked = True
    ic.save(update_fields=['is_locked'])
    assert editor_access(contributor, ic) is None


def test_contributors_may_preview_the_draft(ic: InstanceConfig, contributor: User) -> None:
    viewer = _member(ic, 'viewer', InstanceMemberRole.VIEWER)
    policy = ic.permission_policy()
    assert policy.user_can_preview_draft(contributor, ic)
    assert not policy.user_can_preview_draft(viewer, ic)
    assert is_dataset_contributor(contributor, ic)


# ----------------------------------------------------------------------
# The editor as a contributor sees it
# ----------------------------------------------------------------------

EDITOR_DATASETS = """
query Q($datasetId: ID!) {
    instance {
        editor {
            access
            datasets { id }
            dataset(id: $datasetId) { id }
        }
    }
}
"""


def test_contributor_sees_only_their_datasets(
    client: Client, gql_client: PathsTestClient, contributor: User, granted: tuple[Dataset, Any], other: Dataset
) -> None:
    client.force_login(contributor)
    editor = gql_client.query_data(EDITOR_DATASETS, variables={'datasetId': str(granted[0].uuid)})['instance']['editor']
    assert editor['access'] == 'DATASETS'
    assert [d['id'] for d in editor['datasets']] == [str(granted[0].uuid)]
    assert editor['dataset'] == {'id': str(granted[0].uuid)}

    editor = gql_client.query_data(EDITOR_DATASETS, variables={'datasetId': str(other.uuid)})['instance']['editor']
    assert editor['dataset'] is None


EDITABLE = """
query Q {
    instance { editor { datasets { id isEditable } } }
}
"""


def test_a_granted_dataset_is_not_shown_as_protected(
    client: Client, gql_client: PathsTestClient, ic: InstanceConfig, contributor: User, granted: tuple[Dataset, Any]
) -> None:
    """`isEditable` asks about the dataset, not the instance, which a contributor cannot change."""
    reader = _user('reader')
    _grant(ic, reader, granted[0], ObjectRole.VIEWER)
    client.force_login(contributor)
    assert gql_client.query_data(EDITABLE)['instance']['editor']['datasets'] == [{'id': str(granted[0].uuid), 'isEditable': True}]
    client.force_login(reader)
    assert gql_client.query_data(EDITABLE)['instance']['editor']['datasets'] == [
        {'id': str(granted[0].uuid), 'isEditable': False}
    ]


def test_editor_sees_every_dataset(
    client: Client, gql_client: PathsTestClient, ic: InstanceConfig, granted: tuple[Dataset, Any], other: Dataset
) -> None:
    editor_user = _member(ic, 'editor', InstanceMemberRole.EDITOR)
    client.force_login(editor_user)
    editor = gql_client.query_data(EDITOR_DATASETS, variables={'datasetId': str(other.uuid)})['instance']['editor']
    assert editor['access'] == 'FULL'
    assert {d['id'] for d in editor['datasets']} == {str(granted[0].uuid), str(other.uuid)}
    assert editor['dataset'] == {'id': str(other.uuid)}


def test_closed_editor_fields_refuse_contributors(client: Client, gql_client: PathsTestClient, contributor: User) -> None:
    client.force_login(contributor)
    errors = gql_client.query_errors('{ instance { editor { access edges { id } } } }')
    assert [error.get('path') for error in errors] == [['instance', 'editor', 'edges']]
    assert (errors[0].get('extensions') or {}).get('code') == 'permission_denied'


def test_a_user_without_access_gets_no_editor(client: Client, gql_client: PathsTestClient, ic: InstanceConfig) -> None:
    viewer = _member(ic, 'viewer', InstanceMemberRole.VIEWER)
    client.force_login(viewer)
    assert gql_client.query_data('{ instance { editor { access } } }')['instance']['editor'] is None


# ----------------------------------------------------------------------
# Mutations
# ----------------------------------------------------------------------

CREATE_DATA_POINTS = """
mutation M($instanceId: ID!, $datasetId: ID!, $input: [CreateDataPointInput!]!) {
    instanceEditor(instanceId: $instanceId) {
        datasetEditor(datasetId: $datasetId) {
            createDataPoints(input: $input) {
                __typename
                ... on DataPointsMutationResult { dataPoints { id } }
            }
        }
    }
}
"""


def _create_point_variables(ic: InstanceConfig, dataset: Dataset, metric: DatasetMetric | None) -> dict[str, Any]:
    metric_id = str(metric.uuid) if metric is not None else str(DatasetMetric.objects.get(schema=dataset.schema).uuid)
    return {
        'instanceId': ic.identifier,
        'datasetId': str(dataset.uuid),
        'input': [{'date': '2020-01-01', 'value': 5.0, 'metricId': metric_id, 'dimensionCategoryIds': []}],
    }


def test_contributor_edits_their_dataset(
    client: Client, gql_client: PathsTestClient, ic: InstanceConfig, contributor: User, granted: tuple[Dataset, DatasetMetric]
) -> None:
    client.force_login(contributor)
    dataset, metric = granted
    data = gql_client.query_data(CREATE_DATA_POINTS, variables=_create_point_variables(ic, dataset, metric))
    result = data['instanceEditor']['datasetEditor']['createDataPoints']
    assert result['__typename'] == 'DataPointsMutationResult'
    assert dataset.data_points.count() == 1


def test_contributor_cannot_edit_another_dataset(
    client: Client, gql_client: PathsTestClient, ic: InstanceConfig, contributor: User, other: Dataset
) -> None:
    client.force_login(contributor)
    gql_client.query_errors(CREATE_DATA_POINTS, variables=_create_point_variables(ic, other, None))
    assert other.data_points.count() == 0


def test_a_viewer_grant_does_not_allow_editing(
    client: Client, gql_client: PathsTestClient, ic: InstanceConfig, granted: tuple[Dataset, DatasetMetric]
) -> None:
    reader = _user('reader')
    _grant(ic, reader, granted[0], ObjectRole.VIEWER)
    client.force_login(reader)
    gql_client.query_errors(CREATE_DATA_POINTS, variables=_create_point_variables(ic, *granted))
    assert granted[0].data_points.count() == 0


def test_closed_mutations_refuse_contributors(
    client: Client, gql_client: PathsTestClient, ic: InstanceConfig, contributor: User
) -> None:
    client.force_login(contributor)
    errors = gql_client.query_errors(
        'mutation M($instanceId: ID!) { instanceEditor(instanceId: $instanceId) { clearNodeLayouts { __typename } } }',
        variables={'instanceId': ic.identifier},
    )
    assert (errors[0].get('extensions') or {}).get('code') == 'permission_denied'
    assert errors[0].get('path') == ['instanceEditor', 'clearNodeLayouts']


SET_RULES = """
mutation M($instanceId: ID!, $datasetId: ID!, $metricId: UUID!) {
    instanceEditor(instanceId: $instanceId) {
        datasetEditor(datasetId: $datasetId) {
            setMetricValidationRules(metricId: $metricId, rules: []) { __typename }
        }
    }
}
"""


def test_contributor_cannot_change_validation_rules(
    client: Client, gql_client: PathsTestClient, ic: InstanceConfig, contributor: User, granted: tuple[Dataset, DatasetMetric]
) -> None:
    """Rules belong to the schema, which a grant lets its holder read but not change."""
    client.force_login(contributor)
    dataset, metric = granted
    errors = gql_client.query_errors(
        SET_RULES, variables={'instanceId': ic.identifier, 'datasetId': str(dataset.uuid), 'metricId': str(metric.uuid)}
    )
    assert errors[0].get('path') == ['instanceEditor', 'datasetEditor', 'setMetricValidationRules']
    assert errors[0].get('message') == "Permission denied for action 'change'"


def test_no_access_no_mutation_root(client: Client, gql_client: PathsTestClient, ic: InstanceConfig) -> None:
    client.force_login(_user('outsider'))
    errors = gql_client.query_errors(
        'mutation M($instanceId: ID!) { instanceEditor(instanceId: $instanceId) { clearNodeLayouts { __typename } } }',
        variables={'instanceId': ic.identifier},
    )
    assert errors[0].get('path') == ['instanceEditor']
    assert errors[0].get('message') == "Permission denied for action 'change'"
