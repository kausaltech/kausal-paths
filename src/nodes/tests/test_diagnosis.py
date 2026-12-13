"""
`diagnose`, the search for the premises a verdict turns on.

The cases pinned are the ones whose wrong answer would mislead a person: a premise reported
critical when it is not, a pair reported when one premise alone would do, and a robust verdict
reported as fragile.
"""

import pytest

from nodes.diagnosis import (
    Change,
    InstanceVerdict,
    Position,
    Premise,
    PremiseKind,
    Role,
    declared_roles,
    diagnose,
    parameter_override,
    premise_for,
    settings_runtime,
)
from nodes.instance_loader import InstanceLoader

# The search needs no database, but this package's fixtures reach for it on setup.
pytestmark = pytest.mark.django_db


def _value(node_id: str, *, held: bool) -> Premise:
    return Premise(f'holds_{node_id}', held, (not held,), holds=node_id)


def _belief(dim_id: str, current: str, *alternatives: str) -> Premise:
    return Premise(f'believed_{dim_id}', current, alternatives, selects=dim_id)


def _held(position: Position, node_id: str) -> bool:
    return position[f'holds_{node_id}'] is True


def _changes(found: tuple[Change, ...]) -> set[tuple[str, object]]:
    return {(c.premise.key, c.value) for c in found}


def catering(position: Position) -> bool:
    """
    Judge the vegetarian-days package.

    'tonnes' accepts it unless the default has no effect; 'choice' always rejects it, because
    it removes the meat dish.
    """
    if _held(position, 'tonnes') and position['believed_effect'] == 'none':
        return False
    return not _held(position, 'choice')


def test_single_critical_value() -> None:
    premises = [_value('tonnes', held=True), _value('choice', held=True), _belief('effect', 'at_scale', 'field_trials')]
    result = diagnose(premises, catering)
    assert result.verdict is False
    assert result.order == 1
    assert [_changes(c) for c in result.critical] == [{('holds_choice', False)}]


def test_belief_is_critical_only_where_it_matters() -> None:
    premises = [_value('tonnes', held=True), _value('choice', held=False), _belief('effect', 'at_scale', 'field_trials', 'none')]
    result = diagnose(premises, catering)
    assert result.verdict is True
    found = [_changes(c) for c in result.critical]
    # Adopting 'choice' turns it, and so does believing the default has no effect; the other
    # belief does not, and is not reported.
    assert {('holds_choice', True)} in found
    assert {('believed_effect', 'none')} in found
    assert {('believed_effect', 'field_trials')} not in found
    assert len(found) == 2


def test_pairs_only_when_no_single_premise_turns_it() -> None:
    def either(position: Position) -> bool:
        return _held(position, 'a') or _held(position, 'b')

    premises = [_value('a', held=True), _value('b', held=True), _value('c', held=True)]
    result = diagnose(premises, either)
    assert result.verdict is True
    assert result.order == 2
    assert [_changes(c) for c in result.critical] == [{('holds_a', False), ('holds_b', False)}]


def test_robust_verdict_reports_nothing() -> None:
    def always(_position: Position) -> bool:
        return True

    premises = [_value('a', held=True), _belief('x', 'p', 'q', 'r')]
    result = diagnose(premises, always, max_order=2)
    assert result.verdict is True
    assert result.critical == []
    assert result.order == 2
    # 1 base + 3 single changes + 2 pairs
    assert result.evaluations == 6


def test_repeated_premise_is_refused() -> None:
    with pytest.raises(ValueError, match='repeat'):
        diagnose([_value('a', held=True), _value('a', held=False)], bool)


def test_premise_roles() -> None:
    assert _value('a', held=True).kind == PremiseKind.VALUE
    assert _belief('x', 'p', 'q').kind == PremiseKind.BELIEF
    assert Premise('discount_rate', 3.0, (5.0,)).kind == PremiseKind.PARAMETER
    with pytest.raises(ValueError, match='not both'):
        Premise('p', current=True, alternatives=(False,), holds='node', selects='dim')
    with pytest.raises(ValueError, match='yes/no'):
        Premise('p', 'x', ('y',), holds='node')
    with pytest.raises(ValueError, match='choice'):
        Premise('p', 1.0, (2.0,), selects='dim')


def test_parameter_override_types() -> None:
    # A bool is also an int, so it must not end up as a number.
    assert parameter_override('p', value=True).bool_value is True
    assert parameter_override('p', value=True).number_value is None
    assert parameter_override('p', 'cat').string_value == 'cat'
    assert parameter_override('p', 2.5).number_value == 2.5


# A value node that is positive (accepts) only under one hypothesis, with the person's position
# declared on the parameters themselves, as a module declares it.
_DECLARED_ROLES_INSTANCE = """
id: declared-roles
default_language: en
name: Test
owner: Owner
target_year: 2022
model_end_year: 2022
reference_year: 2020
minimum_historical_year: 2020
maximum_historical_year: 2021
dimensions:
- id: case
  label: Case
  categories:
  - id: low
    label: Low
  - id: high
    label: High
params:
- id: holds_positive
  type: bool
  value: true
  diagnosis_value_node: by_case
  is_customizable: true
- id: believed_case
  type: dimension_category
  dimension: case
  value: high
  diagnosis_belief: true
  is_customizable: true
- id: fixed_case
  type: dimension_category
  dimension: case
  value: high
  diagnosis_belief: true
  is_customizable: false
nodes:
- id: base_low
  name: Base low
  type: formula.FormulaNode
  quantity: energy
  unit: kWh/a
  params:
  - id: formula
    value: constant_frame(-1, 'kWh/a')
- id: base_high
  name: Base high
  type: formula.FormulaNode
  quantity: energy
  unit: kWh/a
  params:
  - id: formula
    value: constant_frame(2, 'kWh/a')
- id: by_case
  name: By case
  type: simple.AdditiveNode
  quantity: energy
  unit: kWh/a
  input_dimensions: [case]
  output_dimensions: [case]
  input_nodes:
  - id: base_low
    to_dimensions:
    - id: case
      categories: [low]
  - id: base_high
    to_dimensions:
    - id: case
      categories: [high]
scenarios:
- id: default
  name: Default
  default: true
  all_actions_enabled: true
""".lstrip()


def test_roles_declared_on_parameters_drive_the_diagnosis(tmp_path):
    yaml_path = tmp_path / 'roles.yaml'
    yaml_path.write_text(_DECLARED_ROLES_INSTANCE)
    context = InstanceLoader.from_yaml(yaml_path).instance.context

    roles = declared_roles(context)
    # A parameter a visitor could not change is no premise.
    assert roles == {'holds_positive': Role(holds='by_case'), 'believed_case': Role(selects='case')}

    premises = [premise_for(context.get_parameter(pid), role) for pid, role in roles.items()]
    by_id = {p.parameter_id: p for p in premises}
    assert by_id['holds_positive'].alternatives == (False,)
    assert by_id['believed_case'].alternatives == ('low',)

    evaluate = InstanceVerdict(settings_runtime(context), premises, {}, 2022)
    found = diagnose(premises, evaluate)
    assert found.verdict is True
    # Only believing the other case turns it: giving up the one value leaves nothing that rejects.
    assert [_changes(c) for c in found.critical] == [{('believed_case', 'low')}]
