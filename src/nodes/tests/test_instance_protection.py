"""A protected instance is visible only to signed-in users, whether the column or the spec says so."""

from typing import TYPE_CHECKING

import pytest

from paths.tests.graphql import PathsTestClient

from nodes.defs.instance_defs import InstanceFeatures
from nodes.models import InstanceConfig, InstanceHostname, InstanceInvitation
from nodes.tests.factories import InstanceConfigFactory
from users.tests.factories import UserFactory

if TYPE_CHECKING:
    from pathlib import Path

    from django.test import Client

    from pytest_django.fixtures import Settings

pytestmark = pytest.mark.django_db

QUERY = '{ instance { id } }'


def _protect_by_feature(ic: InstanceConfig) -> None:
    assert ic.spec is not None
    ic.spec.features = InstanceFeatures(is_protected=True)
    ic.save(update_fields=['spec'])


def test_unprotected_instance_is_public(client: Client, instance_config: InstanceConfig) -> None:
    gql = PathsTestClient(client)
    gql.set_instance(instance_config)

    assert gql.query_data(QUERY)['instance']['id'] == instance_config.identifier


@pytest.mark.parametrize('how', ['column', 'feature'])
def test_protected_instance_refuses_anonymous(client: Client, instance_config: InstanceConfig, how: str) -> None:
    if how == 'column':
        instance_config.is_protected = True
        instance_config.save(update_fields=['is_protected'])
    else:
        _protect_by_feature(instance_config)
    gql = PathsTestClient(client)
    gql.set_instance(instance_config)

    errors = gql.query_errors(QUERY, assert_error_message='Instance is protected')

    assert errors[0].get('extensions', {}).get('code') == 'instance_protected'


def test_feature_protected_instance_admits_signed_in_user(client: Client, instance_config: InstanceConfig) -> None:
    _protect_by_feature(instance_config)
    client.force_login(UserFactory.create())
    gql = PathsTestClient(client)
    gql.set_instance(instance_config)

    assert gql.query_data(QUERY)['instance']['id'] == instance_config.identifier


def test_yaml_feature_reaches_available_instances(client: Client, settings: Settings, tmp_path: Path) -> None:
    hostname = 'protected.example.test'
    configs_dir = tmp_path / 'configs'
    configs_dir.mkdir()
    settings.BASE_DIR = tmp_path
    (configs_dir / 'protected-instance.yaml').write_text(
        """id: protected-instance
default_language: en
name: Protected Instance
owner: Kausal
target_year: 2035
features:
  is_protected: true
""",
        encoding='utf8',
    )
    ic = InstanceConfigFactory.create(identifier='protected-instance', name='Protected Instance', config_source='yaml', spec=None)
    InstanceHostname.objects.create(instance=ic, hostname=hostname, base_path='')
    assert ic.is_protected is False

    data = PathsTestClient(client).query_data(
        'query($hostname: String!) { availableInstances(hostname: $hostname) { identifier isProtected } }',
        variables={'hostname': hostname},
    )

    assert data == {'availableInstances': [{'identifier': 'protected-instance', 'isProtected': True}]}


REGISTER = """
mutation($input: RegisterUserInput!) {
  registerUser(input: $input) { __typename ... on RegisterUserResult { email } }
}
"""


def test_anonymous_invitee_can_register_on_protected_instance(client: Client, instance_config: InstanceConfig) -> None:
    _protect_by_feature(instance_config)
    inv = InstanceInvitation.objects.create(instance_config=instance_config, email='guest@example.com')
    gql = PathsTestClient(client)
    gql.set_instance(instance_config)

    data = gql.query_data(
        REGISTER,
        variables={'input': {'email': 'guest@example.com', 'password': 'Sufficient1!', 'invitationToken': inv.token}},
    )

    assert data['registerUser'] == {'__typename': 'RegisterUserResult', 'email': 'guest@example.com'}


def test_sign_in_field_does_not_open_the_rest_of_the_operation(client: Client, instance_config: InstanceConfig) -> None:
    _protect_by_feature(instance_config)
    gql = PathsTestClient(client)
    gql.set_instance(instance_config)

    gql.query_errors('{ framework(identifier: "x") { id } instance { id } }', assert_error_message='Instance is protected')
