"""
`InstanceModel.verdictDiagnosis`: the conflict diagnosis of the position a runtime holds.

Pinned: the position is the runtime's own settings (so `model(parameters: ...)` changes it), the
search runs on a private runtime that leaves every other field as it was, and a request outside
the bounds is refused.
"""

from typing import TYPE_CHECKING, Any
from uuid import uuid4

import pytest

from nodes.defs.instance_defs import InstanceModelSpec, YearsSpec
from nodes.defs.node_defs import FormulaConfig, NodeSpec
from nodes.defs.port_def import OutputPortDef
from nodes.models import test_instance_registry
from nodes.scenario import Scenario, ScenarioKind
from nodes.tests.factories import InstanceConfigFactory, InstanceFactory, NodeConfigFactory
from nodes.units import unit_registry
from params.param import BoolParameter

if TYPE_CHECKING:
    from paths.tests.graphql import PathsTestClient

    from nodes.models import InstanceConfig

pytestmark = pytest.mark.django_db

gql = str


@pytest.fixture
def diagnosable_config() -> InstanceConfig:
    """Return a database-backed instance with one declared value, whose verdict node rejects."""
    instance = InstanceFactory.create()
    spec = InstanceModelSpec(
        years=YearsSpec(reference=2020, min_historical=2020, max_historical=2021, target=2022),
        params=[
            BoolParameter(local_id='holds_verdict', value=True, is_customizable=True, diagnosis_value_node='verdict'),
        ],
        scenarios=[Scenario(uuid=uuid4(), identifier='default', name='Default', kind=ScenarioKind.DEFAULT)],
    )
    ic = InstanceConfigFactory.create(
        identifier=instance.id,
        instance=instance,
        config_source='database',
        owner='Test Owner',
        spec=spec,
    )
    NodeConfigFactory.create(
        instance=ic,
        identifier='verdict',
        name='Verdict',
        spec=NodeSpec(
            type_config=FormulaConfig(formula="constant_frame(-1, 'kWh/a')"),
            output_ports=[OutputPortDef(id=uuid4(), unit=unit_registry.parse_units('kWh/a'), quantity='energy', dimensions=[])],
        ),
    )
    # Real runtimes from the database, so that the private runtime is one of its own.
    test_instance_registry.pop(ic.identifier, None)
    return ic


@pytest.fixture
def client_for(client, diagnosable_config: InstanceConfig) -> PathsTestClient:
    from paths.tests.graphql import PathsTestClient

    from users.tests.factories import UserFactory

    client.force_login(UserFactory.create(is_superuser=True))
    tc = PathsTestClient(client)
    tc.set_instance(diagnosable_config)
    return tc


DIAGNOSIS = gql("""
    fragment Diagnosis on VerdictDiagnosis {
        accepted
        rejectedBy { id }
        premises { kind parameter { id } valueNode { id } current { boolValue } }
        criticalSets { changes { parameter { id } value { boolValue } } }
        order
        evaluations
    }
""")


def _critical(diagnosis: dict[str, Any]) -> list[list[tuple[str, bool]]]:
    return [[(c['parameter']['id'], c['value']['boolValue']) for c in s['changes']] for s in diagnosis['criticalSets']]


def test_diagnosis_reads_the_runtime_settings_and_changes_nothing(client_for: PathsTestClient):
    data = client_for.query_data(
        DIAGNOSIS
        + gql("""
        query Diagnose {
            instance {
                held: model { verdictDiagnosis { ...Diagnosis } }
                givenUp: model(parameters: [{ id: "holds_verdict", boolValue: false }]) {
                    verdictDiagnosis { ...Diagnosis }
                }
            }
            parameters { id ... on BoolParameterType { value } }
            activeScenario { id }
        }
    """)
    )
    held = data['instance']['held']['verdictDiagnosis']
    assert held['accepted'] is False
    assert held['rejectedBy'] == [{'id': 'verdict'}]
    assert held['premises'] == [
        {'kind': 'VALUE', 'parameter': {'id': 'holds_verdict'}, 'valueNode': {'id': 'verdict'}, 'current': {'boolValue': True}}
    ]
    assert _critical(held) == [[('holds_verdict', False)]]

    # The person who gave up the value: nothing rejects, and holding it again would.
    given_up = data['instance']['givenUp']['verdictDiagnosis']
    assert given_up['accepted'] is True
    assert given_up['rejectedBy'] == []
    assert _critical(given_up) == [[('holds_verdict', True)]]

    # The search tried positions on its own runtime; the operation's plain one is as it was.
    assert data['parameters'] == [{'id': 'holds_verdict', 'value': True}]
    assert data['activeScenario'] == {'id': 'default'}


def test_diagnosis_refuses_a_search_outside_its_bounds(client_for: PathsTestClient):
    client_for.query_errors(
        'query { instance { model { verdictDiagnosis(maxOrder: 4) { accepted } } } }',
        assert_error_message='maxOrder must be between 1 and 3',
    )


def test_a_panel_names_its_own_premises(client_for: PathsTestClient):
    # A parameter without a role, like an action's switch in the same panel, is no premise; a
    # panel that names none of the declared values has nothing to diagnose.
    data = client_for.query_data(
        'query { instance { model { verdictDiagnosis(parameters: ["holds_verdict", "other"]) { accepted } } } }'
    )
    assert data['instance']['model']['verdictDiagnosis'] == {'accepted': False}
    client_for.query_errors(
        'query { instance { model { verdictDiagnosis(parameters: []) { accepted } } } }',
        assert_error_message='The model declares no values to diagnose',
    )
