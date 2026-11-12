from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

from pydantic import ValidationError

import pytest

from nodes.defs.instance_defs import InstanceModelSpec
from nodes.scenario import (
    Scenario,
    ScenarioKind,
    ScenarioOverride,
    has_legacy_scenario_overrides,
    legacy_scenario_uuids,
    scenario_uuid,
    upgrade_scenarios_v20,
)
from nodes.tests.factories import ScenarioFactory

if TYPE_CHECKING:
    from nodes.context import Context

pytestmark = pytest.mark.django_db

INSTANCE = UUID('11111111-1111-1111-1111-111111111111')
TEMPLATE = UUID('22222222-2222-2222-2222-222222222222')


def _legacy(identifier: str, **fields: Any) -> dict[str, Any]:
    return {
        'id': identifier,
        'name': {'en': identifier.title()},
        'kind': None,
        'param_values': {},
        'parameter_types': {},
        'actual_historical_years': None,
        **fields,
    }


def test_a_scenario_without_an_identifier_is_known_by_its_uuid() -> None:
    scenario = Scenario(uuid=uuid4(), name='Faster heat pumps')
    assert scenario.identifier is None
    assert scenario.id == str(scenario.uuid)


def test_a_role_fixes_the_identifier() -> None:
    assert Scenario(uuid=uuid4(), name='Business as usual', kind=ScenarioKind.BASELINE).identifier == 'baseline'
    with pytest.raises(ValidationError, match='must have the identifier "default"'):
        Scenario(uuid=uuid4(), identifier='zielpfad_2045', name='Zielpfad', kind=ScenarioKind.DEFAULT)


def test_a_scenario_must_have_a_name() -> None:
    with pytest.raises(ValidationError, match='must have a name'):
        Scenario(uuid=uuid4(), identifier='nameless', name='')


@pytest.mark.parametrize(
    ('second', 'message'),
    [
        ({'kind': ScenarioKind.BASELINE}, 'identifier "baseline"'),
        ({'identifier': 'other'}, 'identifier "other"'),
    ],
)
def test_a_spec_refuses_two_scenarios_with_one_role_or_identifier(second: dict[str, Any], message: str) -> None:
    first = Scenario(uuid=uuid4(), name='First', **second)
    with pytest.raises(ValidationError, match=message):
        InstanceModelSpec(scenarios=[first, first.model_copy(update={'uuid': uuid4()})])


def test_a_spec_refuses_two_overrides_of_one_template_scenario() -> None:
    target = uuid4()
    with pytest.raises(ValidationError, match='same template scenario'):
        InstanceModelSpec(scenario_overrides=[ScenarioOverride(scenario=target), ScenarioOverride(scenario=target)])


def test_upgrade_gives_uuids_writes_roles_and_renames_the_default() -> None:
    spec = {
        'scenarios': [
            _legacy('baseline', param_values={'a.enabled': False}),
            _legacy('zielpfad_2045', kind='default'),
            _legacy('progress_tracking', actual_historical_years=[2021]),
            _legacy('mp100_kwp'),
        ]
    }
    assigned = upgrade_scenarios_v20(spec, INSTANCE)

    by_identifier = {entry['identifier']: entry for entry in spec['scenarios']}
    assert list(by_identifier) == ['baseline', 'default', 'progress_tracking', 'mp100_kwp']
    assert [entry['kind'] for entry in spec['scenarios']] == ['baseline', 'default', 'progress_tracking', None]
    for identifier, entry in by_identifier.items():
        assert entry['uuid'] == str(scenario_uuid(INSTANCE, identifier))
        assert not {'id', 'parameter_types', 'actual_historical_years'} & entry.keys()
    # The UUID is derived from the identifier the scenario ends up with, as the YAML parser derives it,
    # and the identifier it had is how a dependant's values find it.
    assert assigned['zielpfad_2045'] == scenario_uuid(INSTANCE, 'default')
    assert by_identifier['baseline']['param_values'] == {'a.enabled': False}
    assert 'scenario_overrides' not in spec
    InstanceModelSpec.model_validate(spec)


def test_upgrade_is_idempotent() -> None:
    spec = {'scenarios': [_legacy('baseline'), _legacy('default', kind='default')]}
    upgrade_scenarios_v20(spec, INSTANCE)
    once = [dict(entry) for entry in spec['scenarios']]
    assert upgrade_scenarios_v20(spec, INSTANCE) == {}
    assert spec['scenarios'] == once


def test_upgrade_refuses_a_rename_onto_an_existing_identifier() -> None:
    spec = {'scenarios': [_legacy('default'), _legacy('plan', kind='default')]}
    with pytest.raises(ValueError, match='identifier "default"'):
        upgrade_scenarios_v20(spec, INSTANCE)


def test_upgrade_moves_values_for_template_scenarios_to_overrides() -> None:
    template = {'scenarios': [_legacy('zielpfad', kind='default'), _legacy('baseline')]}
    targets = legacy_scenario_uuids(template, TEMPLATE)
    # Both what the template scenario was called and what it is called now resolve.
    assert targets['zielpfad'] == targets['default'] == scenario_uuid(TEMPLATE, 'default')
    assert template['scenarios'][0]['id'] == 'zielpfad', 'the template spec is not changed'

    spec = {
        'scenarios': [
            _legacy(
                'zielpfad', name={'de': ''}, param_values={'ags_number': '07315000'}, parameter_types={'ags_number': 'string'}
            ),
            _legacy('retired', name='', param_values={'x': 1}),
            _legacy('baseline', name=''),
            _legacy('local', param_values={'weather_correction': True}),
        ]
    }
    assert has_legacy_scenario_overrides(spec)
    upgrade_scenarios_v20(spec, INSTANCE, template_scenarios=targets)

    assert [entry['identifier'] for entry in spec['scenarios']] == ['local']
    # Values for a scenario the template no longer has, and an entry without values, are dropped.
    assert spec['scenario_overrides'] == [
        {
            'scenario': str(scenario_uuid(TEMPLATE, 'default')),
            'param_values': {'ags_number': '07315000'},
            'parameter_types': {'ags_number': 'string'},
        }
    ]
    assert not has_legacy_scenario_overrides(spec)
    InstanceModelSpec.model_validate(spec)


def test_a_template_without_scenarios_gives_its_implied_default() -> None:
    assert legacy_scenario_uuids({}, TEMPLATE) == {'default': scenario_uuid(TEMPLATE, 'default')}


def test_context_finds_a_scenario_by_identifier_or_uuid(context: Context) -> None:
    named = ScenarioFactory.create(identifier='named')
    unnamed = ScenarioFactory.create(identifier=None)
    context.add_scenario(named)
    context.add_scenario(unnamed)

    assert context.find_scenario('named') is named
    assert context.find_scenario(named.uuid) is named
    assert context.find_scenario(str(unnamed.uuid)) is unnamed
    assert context.scenarios[str(unnamed.uuid)] is unnamed
    assert context.find_scenario('missing') is None
    with pytest.raises(KeyError):
        context.get_scenario('missing')


def test_context_finds_special_scenarios_by_role_and_refuses_a_second_holder(context: Context) -> None:
    assert context.baseline_scenario is None
    baseline = ScenarioFactory.create(identifier='baseline', kind=ScenarioKind.BASELINE)
    context.add_scenario(baseline)
    assert context.baseline_scenario is baseline
    assert context.scenario_for(ScenarioKind.DEFAULT) is context.get_default_scenario()

    with pytest.raises(ValueError, match='role is already held'):
        context.add_scenario(ScenarioFactory.create(identifier='baseline', kind=ScenarioKind.BASELINE))
