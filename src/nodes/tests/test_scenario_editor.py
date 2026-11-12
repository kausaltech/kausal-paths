from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

import pytest

from nodes.defs.instance_defs import InstanceModelSpec, YearsSpec
from nodes.defs.node_defs import ActionConfig, FormulaConfig, NodeSpec
from nodes.defs.port_def import OutputPortDef
from nodes.instance_serialization import export_instance
from nodes.management.commands.copy_instance import _remap_raw
from nodes.models import InstanceChangeOperation, InstanceModelLogEntry
from nodes.scenario import Scenario, ScenarioKind, scenario_uuid
from nodes.scenario_editing import _names_scenario, own_scenarios
from nodes.tests.factories import InstanceConfigFactory, InstanceFactory, NodeConfigFactory
from nodes.units import unit_registry
from nodes.visualizations import NodeVisualizations, VisualizationNodeOutput
from pages.blocks import ActionImpactBlock
from params.param import NumberParameter

if TYPE_CHECKING:
    from django.test import Client

    from paths.tests.graphql import PathsTestClient

    from nodes.models import InstanceConfig


pytestmark = pytest.mark.django_db

ACTION_NODE_CLASS = 'nodes.actions.simple.AdditiveAction'


@pytest.fixture
def db_instance_config() -> InstanceConfig:
    """Return a database-sourced instance that declares no scenarios, as one created in the editor does."""
    instance = InstanceFactory.create()
    spec = InstanceModelSpec(
        years=YearsSpec(reference=2020, min_historical=2010, max_historical=2022, target=2030),
        params=[NumberParameter(local_id='growth', value=2)],
    )
    return InstanceConfigFactory.create(
        identifier=instance.id,
        instance=instance,
        config_source='database',
        owner='Test Owner',
        spec=spec,
    )


@pytest.fixture
def gql_client(client: Client, db_instance_config: InstanceConfig) -> PathsTestClient:
    from paths.tests.graphql import PathsTestClient

    from users.tests.factories import UserFactory

    client.force_login(UserFactory.create(is_superuser=True))
    test_client = PathsTestClient(client)
    test_client.set_instance(db_instance_config)
    return test_client


SCENARIO_FIELDS = """
fragment ScenarioFields on ScenarioType {
    uuid
    id
    identifier
    name
    description
    kind
    isDefault
    isSelectable
    allActionsEnabled
    parameterOverrides { parameterId value }
}
"""

CREATE_SCENARIO = (
    SCENARIO_FIELDS
    + """
mutation CreateScenario($instanceId: ID!, $input: CreateScenarioInput!) {
    instanceEditor(instanceId: $instanceId) {
        createScenario(input: $input) {
            ... on ScenarioType { ...ScenarioFields }
            ... on OperationInfo { messages { kind message } }
        }
    }
}
"""
)

UPDATE_SCENARIO = (
    SCENARIO_FIELDS
    + """
mutation UpdateScenario($instanceId: ID!, $id: UUID!, $input: UpdateScenarioInput!) {
    instanceEditor(instanceId: $instanceId) {
        updateScenario(id: $id, input: $input) {
            ... on ScenarioType { ...ScenarioFields }
            ... on OperationInfo { messages { kind message } }
        }
    }
}
"""
)

DELETE_SCENARIO = """
mutation DeleteScenario($instanceId: ID!, $id: UUID!) {
    instanceEditor(instanceId: $instanceId) {
        deleteScenario(id: $id) { messages { kind message } }
    }
}
"""

SET_PARAMETER = """
mutation SetParameter($instanceId: ID!, $scenario: String!, $value: JSON) {
    instanceEditor(instanceId: $instanceId) {
        setInstanceParameter(parameterId: "growth", value: $value, scenarioId: $scenario) {
            ... on InstanceType { id }
            ... on OperationInfo { messages { kind message } }
        }
    }
}
"""


def _create(gql_client: PathsTestClient, instance: InstanceConfig, **input: Any) -> dict[str, Any]:
    data = gql_client.query_data(CREATE_SCENARIO, variables={'instanceId': instance.identifier, 'input': input})
    return data['instanceEditor']['createScenario']


def _update(gql_client: PathsTestClient, instance: InstanceConfig, uuid: object, **input: Any) -> dict[str, Any]:
    data = gql_client.query_data(UPDATE_SCENARIO, variables={'instanceId': instance.identifier, 'id': str(uuid), 'input': input})
    return data['instanceEditor']['updateScenario']


def _delete(gql_client: PathsTestClient, instance: InstanceConfig, uuid: object) -> dict[str, Any] | None:
    data = gql_client.query_data(DELETE_SCENARIO, variables={'instanceId': instance.identifier, 'id': str(uuid)})
    return data['instanceEditor']['deleteScenario']


def _refusal(payload: dict[str, Any] | None) -> str:
    assert payload is not None
    assert 'messages' in payload, f'expected a refusal, got {payload}'
    return ' '.join(message['message'] for message in payload['messages'])


def _stored(instance: InstanceConfig) -> list[Scenario]:
    instance.refresh_from_db()
    return instance.ensure_spec().scenarios


def test_a_scenario_is_created_from_a_name_alone_then_changed_and_deleted(
    gql_client: PathsTestClient, db_instance_config: InstanceConfig
) -> None:
    created = _create(gql_client, db_instance_config, name='Faster heat pumps')

    # No identifier was asked for or made up: the scenario is known by its UUID.
    assert created['id'] == created['identifier'] == created['uuid']
    assert created['name'] == 'Faster heat pumps'
    assert (created['kind'], created['isDefault'], created['isSelectable'], created['allActionsEnabled']) == (
        None,
        False,
        True,
        False,
    )

    # The default scenario the instance was running on is now written into the spec, under the UUID
    # it had all along.
    default, scenario = _stored(db_instance_config)
    assert (default.kind, default.identifier) == (ScenarioKind.DEFAULT, 'default')
    assert default.uuid == scenario_uuid(db_instance_config.uuid, 'default')
    assert (scenario.uuid, scenario.identifier) == (UUID(created['uuid']), None)

    updated = _update(
        gql_client,
        db_instance_config,
        created['uuid'],
        name='Heat pumps by 2030',
        description='All boilers replaced',
        isSelectable=False,
        allActionsEnabled=True,
    )
    assert (updated['uuid'], updated['id']) == (created['uuid'], created['uuid'])
    assert (updated['name'], updated['description'], updated['isSelectable'], updated['allActionsEnabled']) == (
        'Heat pumps by 2030',
        'All boilers replaced',
        False,
        True,
    )
    assert _update(gql_client, db_instance_config, created['uuid'], description=None)['description'] is None

    assert _delete(gql_client, db_instance_config, created['uuid']) is None
    assert [item.identifier for item in _stored(db_instance_config)] == ['default']

    actions = ['scenario.create', 'scenario.update', 'scenario.update', 'scenario.delete']
    assert list(InstanceChangeOperation.objects.order_by('pk').values_list('action', flat=True)) == actions
    entries = InstanceModelLogEntry.objects.order_by('pk')
    assert [entry.action for entry in entries] == actions
    assert {str(entry.target_uuid) for entry in entries} == {created['uuid']}


def test_parameter_values_are_set_on_a_created_scenario_by_its_uuid(
    gql_client: PathsTestClient, db_instance_config: InstanceConfig
) -> None:
    created = _create(gql_client, db_instance_config, name='High growth')
    variables = {'instanceId': db_instance_config.identifier, 'scenario': created['uuid'], 'value': 5}
    data = gql_client.query_data(SET_PARAMETER, variables=variables)
    assert data['instanceEditor']['setInstanceParameter']['id'] == db_instance_config.identifier
    assert _stored(db_instance_config)[1].param_values == {'growth': 5}

    # A copy starts with those values and does not follow its source afterwards.
    copy = _create(gql_client, db_instance_config, name='Higher growth', copyFrom=created['uuid'])
    assert copy['parameterOverrides'] == [{'parameterId': 'growth', 'value': 5}]
    gql_client.query_data(SET_PARAMETER, variables={**variables, 'value': 7})
    assert [item.param_values for item in _stored(db_instance_config)[1:]] == [{'growth': 7}, {'growth': 5}]


def test_a_copy_of_the_default_scenario_keeps_its_actions_as_they_are(
    gql_client: PathsTestClient, db_instance_config: InstanceConfig
) -> None:
    NodeConfigFactory.create(
        instance=db_instance_config,
        identifier='insulation',
        spec=NodeSpec(
            type_config=ActionConfig(node_class=ACTION_NODE_CLASS),
            output_ports=[OutputPortDef(id=uuid4(), unit=unit_registry.parse_units('kt/a'), quantity='emissions', dimensions=[])],
        ),
    )
    # A scenario that names no action switches them all off...
    assert _create(gql_client, db_instance_config, name='Nothing done')['parameterOverrides'] == [
        {'parameterId': 'insulation.enabled', 'value': False}
    ]
    # ...so a copy of the default scenario, where the action is on by its declared value, names it.
    default = _stored(db_instance_config)[0]
    copy = _create(gql_client, db_instance_config, name='As planned', copyFrom=str(default.uuid))
    assert copy['allActionsEnabled'] is False
    assert copy['parameterOverrides'] == [{'parameterId': 'insulation.enabled', 'value': True}]
    assert _stored(db_instance_config)[2].param_values == {'insulation.enabled': True}
    # Asking for the flag instead gives the same scenario without naming the action.
    flagged = _create(
        gql_client, db_instance_config, name='As planned, flagged', copyFrom=str(default.uuid), allActionsEnabled=True
    )
    assert flagged['allActionsEnabled'] is True
    assert _stored(db_instance_config)[3].param_values == {}


def test_roles_are_taken_once_and_fix_the_identifier(gql_client: PathsTestClient, db_instance_config: InstanceConfig) -> None:
    baseline = _create(gql_client, db_instance_config, name='Business as usual', kind='BASELINE')
    assert (baseline['id'], baseline['kind']) == ('baseline', 'BASELINE')
    assert 'role "baseline"' in _refusal(_create(gql_client, db_instance_config, name='Another', kind='BASELINE'))
    for kind in ('DEFAULT', 'CUSTOM'):
        assert 'cannot be created with the role' in _refusal(_create(gql_client, db_instance_config, name='No', kind=kind))
    taken = _create(gql_client, db_instance_config, name='Twice', id=baseline['uuid'])
    assert 'More than one scenario has the UUID' in _refusal(taken)
    assert [item.identifier for item in _stored(db_instance_config)] == ['default', 'baseline']


def test_the_default_scenario_is_renamed_but_neither_deleted_nor_given_the_action_flag(
    gql_client: PathsTestClient, db_instance_config: InstanceConfig
) -> None:
    default = scenario_uuid(db_instance_config.uuid, 'default')
    # It is not in the spec yet; changing it writes it there.
    assert _update(gql_client, db_instance_config, default, name='Our plan')['name'] == 'Our plan'
    assert [(item.identifier, str(item.name)) for item in _stored(db_instance_config)] == [('default', 'Our plan')]
    assert 'does not use this flag' in _refusal(_update(gql_client, db_instance_config, default, allActionsEnabled=True))
    assert 'cannot be deleted' in _refusal(_delete(gql_client, db_instance_config, default))
    assert 'not found' in _refusal(_delete(gql_client, db_instance_config, uuid4()))
    assert 'must have a name' in _refusal(_update(gql_client, db_instance_config, default, name=''))


def test_a_scenario_that_something_refers_to_is_not_deleted(
    gql_client: PathsTestClient, db_instance_config: InstanceConfig
) -> None:
    baseline = _create(gql_client, db_instance_config, name='Business as usual', kind='BASELINE')
    node = NodeConfigFactory.create(
        instance=db_instance_config,
        identifier='reduction',
        spec=NodeSpec(type_config=FormulaConfig(formula='baseline_values(emissions) - emissions')),
    )
    message = _refusal(_delete(gql_client, db_instance_config, baseline['uuid']))
    assert 'node reduction, which compares against the baseline' in message
    assert [item.identifier for item in _stored(db_instance_config)] == ['default', 'baseline']

    node.delete()
    assert _delete(gql_client, db_instance_config, baseline['uuid']) is None


def test_page_and_visualization_content_names_a_scenario_by_identifier_or_uuid() -> None:
    uuid = str(uuid4())
    refs = {'baseline', uuid}
    assert _names_scenario([{'type': 'card', 'value': {'visualizations': [{'value': {'scenario_id': 'baseline'}}]}}], refs)
    assert _names_scenario([{'kind': 'node', 'node_id': 'net_emissions', 'scenarios': ['default', uuid]}], refs)
    assert not _names_scenario([{'kind': 'node', 'node_id': 'baseline', 'scenarios': ['default'], 'title': uuid}], refs)


def test_a_locked_instance_refuses_scenario_changes(gql_client: PathsTestClient, db_instance_config: InstanceConfig) -> None:
    type(db_instance_config).objects.filter(pk=db_instance_config.pk).update(is_locked=True)
    gql_client.query_errors(
        CREATE_SCENARIO, variables={'instanceId': db_instance_config.identifier, 'input': {'name': 'Too late'}}
    )
    assert _stored(db_instance_config) == []


def test_a_copy_carries_references_to_a_scenario_without_an_identifier(db_instance_config: InstanceConfig) -> None:
    """A copy gives scenarios new UUIDs, and a visualization or a page that names one by UUID has to follow."""
    scenario = Scenario(uuid=uuid4(), name='Faster heat pumps')
    spec = db_instance_config.ensure_spec()
    spec.scenarios = [*own_scenarios(db_instance_config), scenario]
    db_instance_config.save(update_fields=['spec'])
    node = NodeConfigFactory.create(instance=db_instance_config, identifier='net_emissions')
    assert node.spec is not None
    node.spec.visualizations = NodeVisualizations.model_validate([
        {
            'kind': 'node',
            'node_id': 'net_emissions',
            'desired_outcome': 'decreasing',
            'dimensions': [],
            'scenarios': ['default', str(scenario.uuid)],
        }
    ])
    node.save(update_fields=['spec'])

    copy, rekeying = export_instance(db_instance_config).rekeyed()
    new_default, new_scenario = copy.instance.spec.scenarios
    assert new_scenario.uuid == rekeying.mapping[scenario.uuid] != scenario.uuid
    copied_spec = next(n for n in copy.instance.nodes if n.identifier == 'net_emissions').spec
    assert copied_spec is not None
    (visualization,) = copied_spec.visualizations.root
    assert isinstance(visualization, VisualizationNodeOutput)
    # The identifier is the same in the copy; the UUID is the copy's.
    assert visualization.scenarios == ['default', str(new_scenario.uuid)]
    assert new_default.identifier == 'default'

    old, new = str(scenario.uuid), str(new_scenario.uuid)
    block = ActionImpactBlock()
    remapped = _remap_raw(block, {'title': 'Impact', 'scenario_id': old}, {}, {old: new})
    assert remapped == {'title': 'Impact', 'scenario_id': new}
    assert _remap_raw(block, {'title': 'Impact', 'scenario_id': 'baseline'}, {}, {old: new})['scenario_id'] == 'baseline'
