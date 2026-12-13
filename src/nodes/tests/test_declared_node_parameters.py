"""
Parameters a formula node declares itself, with `declares_parameters: true`.

Pinned: the declaration reaches the stored spec, the formula computes with the parameters and
follows the visitor's settings, and a declaration outside the rules is refused rather than
ignored.
"""

from uuid import uuid4

import pytest

from nodes.defs.node_defs import FormulaConfig, NodeSpec
from nodes.diagnosis import settings_runtime
from nodes.instance_loader import InstanceLoader, InstanceYAMLConfig
from nodes.instance_parser import InstanceParseError, parse_instance_snapshot
from params.param import DimensionCategoryParameter, NumberParameter

pytestmark = pytest.mark.django_db


_DECLARED_PARAMS_INSTANCE = """
id: declared-params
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
nodes:
- id: base_low
  name: Base low
  type: formula.FormulaNode
  quantity: energy
  unit: kWh/a
  params:
  - id: formula
    value: constant_frame(1, 'kWh/a')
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
- id: chosen
  name: Chosen
  type: formula.FormulaNode
  declares_parameters: true
  quantity: energy
  unit: kWh/a
  input_nodes:
  - id: by_case
    tags: [cases]
  params:
  - id: formula
    value: select_category(cases, case=believed_case) * factor
  - id: believed_case
    type: dimension_category
    dimension: case
    value: high
    is_customizable: true
  - id: factor
    type: number
    value: 3
    unit: dimensionless
    is_customizable: true
scenarios:
- id: default
  name: Default
  default: true
  all_actions_enabled: true
""".lstrip()


def _declared_params_yaml(tmp_path, replace: tuple[str, str] | None = None):
    text = _DECLARED_PARAMS_INSTANCE
    if replace is not None:
        assert replace[0] in text
        text = text.replace(*replace)
    yaml_path = tmp_path / 'declared.yaml'
    yaml_path.write_text(text)
    return yaml_path


def test_formula_node_declares_its_own_parameters(tmp_path):
    yaml_config = InstanceYAMLConfig.load_for_entrypoint(_declared_params_yaml(tmp_path))
    assert yaml_config.data is not None
    snapshot = parse_instance_snapshot(yaml_config.data, instance_uuid=uuid4())
    chosen = next(n for n in snapshot.nodes if n.identifier == 'chosen')
    assert chosen.spec is not None
    assert isinstance(chosen.spec.type_config, FormulaConfig)
    assert chosen.spec.type_config.declares_parameters is True
    params = {p.local_id: p for p in chosen.spec.params}
    assert isinstance(params['believed_case'], DimensionCategoryParameter)
    assert params['believed_case'].dimension == 'case'
    assert isinstance(params['factor'], NumberParameter)
    # The flag survives the stored spec, so a database-sourced instance keeps it.
    stored = NodeSpec.model_validate(chosen.spec.model_dump(mode='json'))
    assert isinstance(stored.type_config, FormulaConfig)
    assert stored.type_config.declares_parameters is True


def test_declared_parameters_compute_and_follow_settings(tmp_path):
    context = InstanceLoader.from_yaml(_declared_params_yaml(tmp_path)).instance.context
    node = context.get_node('chosen')
    assert node.get_parameter('believed_case').global_id == 'chosen.believed_case'

    def values(position: dict[str, str | float]) -> list[float]:
        return [row['Value'] for row in settings_runtime(context)(position).get_node('chosen').get_output_pl().to_dicts()]

    # high (2 kWh/a) times the factor 3
    assert set(values({})) == {6.0}
    assert set(values({'chosen.believed_case': 'low'})) == {3.0}
    assert set(values({'chosen.believed_case': 'high', 'chosen.factor': 10.0})) == {20.0}


@pytest.mark.parametrize(
    ('replace', 'match'),
    [
        (('  declares_parameters: true\n', ''), 'not allowed by node class'),
        (('    type: dimension_category\n', ''), 'needs a `type`'),
        (
            ('  type: simple.AdditiveNode\n', '  type: simple.AdditiveNode\n  declares_parameters: true\n'),
            'only a formula node',
        ),
    ],
)
def test_declared_parameters_are_refused_outside_their_rules(tmp_path, replace: tuple[str, str], match: str):
    yaml_config = InstanceYAMLConfig.load_for_entrypoint(_declared_params_yaml(tmp_path, replace))
    assert yaml_config.data is not None
    with pytest.raises(InstanceParseError, match=match):
        parse_instance_snapshot(yaml_config.data, instance_uuid=uuid4())
