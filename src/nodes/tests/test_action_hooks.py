"""Actions acting on other nodes' outputs (`nodes.hooks`)."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import polars as pl
import pytest

from kausal_common.i18n.pydantic import TranslatedString

from common import qualifiers
from nodes.calc import compute_scenario_impact
from nodes.constants import VALUE_COLUMN, YEAR_COLUMN
from nodes.exceptions import NodeError
from nodes.instance_loader import InstanceLoader
from nodes.instance_parser import InstanceParseError, parse_instance_snapshot
from nodes.instance_serialization import InstanceSnapshot
from nodes.tests.test_add_multiply_semantics import _FixedOutputNode, _ppdf, _reported
from nodes.units import unit_registry

pytestmark = pytest.mark.django_db


def _config(*, actions: list[dict[str, Any]], nodes: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        'id': 'hook_test',
        'default_language': 'en',
        'supported_languages': [],
        'name': 'Hook test',
        'owner': 'Owner',
        'target_year': 2030,
        'model_end_year': 2030,
        'minimum_historical_year': 2018,
        'maximum_historical_year': 2020,
        'reference_year': 2018,
        'nodes': nodes
        if nodes is not None
        else [
            _energy_node('demand', historical_values=[[2018, 100], [2019, 100], [2020, 100]], forecast_values=[[2025, 100]]),
            _energy_node('total', input_nodes=['demand']),
        ],
        'actions': actions,
    }


def _energy_node(node_id: str, **extra: Any) -> dict[str, Any]:
    return {'id': node_id, 'type': 'simple.AdditiveNode', 'name': node_id, 'unit': 'kWh/a', 'quantity': 'energy', **extra}


def _saving(**extra: Any) -> dict[str, Any]:
    return {
        'id': 'saving',
        'type': 'simple.AdditiveAction',
        'name': 'Saving',
        'unit': 'kWh/a',
        'quantity': 'energy',
        # Historical values are the realised part of the measure; they must never enter the balance.
        'historical_values': [[2018, -5], [2020, -5]],
        'forecast_values': [[2025, -10]],
        'output_nodes': [{'id': 'demand', 'hook': True}],
        **extra,
    }


def _context(config: dict[str, Any]):
    return InstanceLoader(snapshot=parse_instance_snapshot(config, instance_uuid=uuid4())).context


def _values(df, years: tuple[int, ...] = (2018, 2019, 2020, 2025)) -> dict[int, float]:
    values = dict(zip(df[YEAR_COLUMN].to_list(), df[df.metric_cols[0]].to_list(), strict=True))
    return {year: values[year] for year in years if year in values}


def test_hook_adds_the_action_to_the_target_output_in_forecast_years_only() -> None:
    ctx = _context(_config(actions=[_saving()]))
    with ctx.run():
        saving = ctx.get_action('saving')
        saving.enabled_param.set(True)
        assert _values(ctx.get_node('total').get_output_pl()) == {2018: 100, 2019: 100, 2020: 100, 2025: 90}
        saving.enabled_param.set(False)
        assert _values(ctx.get_node('total').get_output_pl()) == {2018: 100, 2019: 100, 2020: 100, 2025: 100}


def test_hook_is_not_an_input_of_the_target_but_is_upstream_of_it() -> None:
    ctx = _context(_config(actions=[_saving()]))
    demand, total, saving = ctx.get_node('demand'), ctx.get_node('total'), ctx.get_action('saving')
    assert saving not in demand.input_nodes
    assert demand not in saving.output_nodes
    assert [hook.action for hook in demand.hooks] == [saving]
    assert saving.is_connected_to(total)
    assert saving in total.get_upstream_nodes()


def test_action_impact_through_a_hook() -> None:
    ctx = _context(_config(actions=[_saving()]))
    with ctx.run():
        saving = ctx.get_action('saving')
        saving.enabled_param.set(True)
        impact = saving.compute_impact(ctx.get_node('total'))
        values = impact.filter(pl.col('Impact') == 'Impact')
        assert _values(values) == {2018: 0, 2019: 0, 2020: 0, 2025: -10}


def test_hooks_on_one_node_add_up() -> None:
    other = _saving(id='other', forecast_values=[[2025, -1]])
    ctx = _context(_config(actions=[_saving(), other]))
    with ctx.run():
        for action_id in ('saving', 'other'):
            ctx.get_action(action_id).enabled_param.set(True)
        assert _values(ctx.get_node('demand').get_output_pl())[2025] == 89


def test_hook_survives_the_snapshot_round_trip() -> None:
    """The DB stores the spec as JSON; the hook must come back from it."""
    snapshot = parse_instance_snapshot(_config(actions=[_saving()]), instance_uuid=uuid4())
    restored = InstanceSnapshot.model_validate_json(snapshot.model_dump_json())
    ctx = InstanceLoader(snapshot=restored).context
    with ctx.run():
        ctx.get_action('saving').enabled_param.set(True)
        assert _values(ctx.get_node('demand').get_output_pl())[2025] == 90


def test_hook_from_a_downstream_node_is_a_cycle() -> None:
    config = _config(actions=[_saving(input_nodes=['total'], type='simple.AdditiveAction')])
    with pytest.raises(Exception, match='loops'):
        _context(config)


def test_only_actions_can_hook() -> None:
    nodes = [
        _energy_node('demand', historical_values=[[2020, 1]]),
        _energy_node('other', historical_values=[[2020, 1]], output_nodes=[{'id': 'demand', 'hook': True}]),
    ]
    with pytest.raises(InstanceParseError, match='only actions'):
        parse_instance_snapshot(_config(actions=[], nodes=nodes), instance_uuid=uuid4())


def test_hook_with_mismatched_dimensions_fails_at_compute() -> None:
    config = _config(actions=[_saving()])
    config['dimensions'] = [{'id': 'sector', 'label': 'Sector', 'categories': [{'id': 'a', 'label': 'A'}]}]
    config['nodes'][0]['output_dimensions'] = ['sector']
    config['nodes'][0]['input_dimensions'] = ['sector']
    config['nodes'][0].pop('historical_values')
    config['nodes'][0].pop('forecast_values')
    config['nodes'][1]['input_nodes'] = [{'id': 'demand', 'from_dimensions': [{'id': 'sector', 'flatten': True}]}]
    config['nodes'].insert(
        0,
        {
            **_energy_node('source', historical_values=[[2020, 1]], forecast_values=[[2025, 1]]),
            'output_nodes': [{'id': 'demand', 'to_dimensions': [{'id': 'sector', 'categories': ['a']}]}],
        },
    )
    ctx = _context(config)
    with ctx.run():
        ctx.get_action('saving').enabled_param.set(True)
        with pytest.raises(NodeError, match='do not match'):
            ctx.get_node('demand').get_output_pl()


def _factor_node(value: float = 0.8) -> dict[str, Any]:
    return {
        'id': 'factor',
        'type': 'simple.AdditiveNode',
        'name': 'Factor',
        'unit': 'dimensionless',
        'quantity': 'fraction',
        'historical_values': [[2020, 0.5]],
        'forecast_values': [[2025, value]],
    }


def _relative(action_id: str = 'relative', factor: str = 'factor') -> dict[str, Any]:
    """Build an action that makes a relative effect explicit: it states the amount the hook adds."""
    return {
        'id': action_id,
        'type': 'formula.FormulaAction',
        'name': 'Relative',
        'unit': 'kWh/a',
        'quantity': 'energy',
        'input_nodes': [factor],
        'params': [{'id': 'formula', 'value': f'demand * ({factor} - 1)'}],
        'output_nodes': [{'id': 'demand', 'hook': True}],
    }


def _relative_config(*actions: dict[str, Any], factors: tuple[float, ...] = (0.8,)) -> dict[str, Any]:
    config = _config(actions=list(actions))
    for idx, value in enumerate(factors):
        node = _factor_node(value)
        if idx:
            node['id'] = f'factor{idx}'
        config['nodes'].append(node)
    return config


def test_formula_action_reads_the_un_hooked_value_of_the_node_it_acts_on() -> None:
    ctx = _context(_relative_config(_relative()))
    action = ctx.get_action('relative')
    assert [hook.reads_base for hook in action.hook_targets] == [True]
    with ctx.run():
        action.enabled_param.set(True)
        assert _values(ctx.get_node('total').get_output_pl()) == {2018: 100, 2019: 100, 2020: 100, 2025: 80}
        action.enabled_param.set(False)
        assert _values(ctx.get_node('total').get_output_pl())[2025] == 100


def test_relative_actions_share_the_un_hooked_value_and_do_not_compound() -> None:
    """Two -20 % changes remove 40 % of the un-hooked value, not 36 %."""
    ctx = _context(_relative_config(_relative(), _relative('again', 'factor1'), factors=(0.8, 0.8)))
    with ctx.run():
        for action_id in ('relative', 'again'):
            ctx.get_action(action_id).enabled_param.set(True)
        assert _values(ctx.get_node('demand').get_output_pl())[2025] == pytest.approx(60)


def test_changing_the_target_invalidates_the_action_reading_it() -> None:
    from nodes.node_cache import HashingState

    ctx = _context(_relative_config(_relative()))
    demand, action = ctx.get_node('demand'), ctx.get_action('relative')
    demand.hasher.calculate_hash(HashingState())
    assert action.hasher._get_cached_hash() is not None
    demand.hasher.mark_modified()
    assert action.hasher._get_cached_hash() is None
    assert demand.hasher._get_cached_hash() is None


def test_the_formula_as_a_pipeline_computes_the_same_effect() -> None:
    """The formula compiles to a stored pipeline, and the pipeline executor agrees with the formula evaluator."""
    from nodes.formula import FormulaNode
    from nodes.pipeline.executor import execute_pipeline_spec
    from nodes.pipeline.formula import FormulaScope, compile_formula, render_pipeline

    ctx = _context(_relative_config(_relative()))
    action = ctx.get_action('relative')
    scope = FormulaScope.for_node_spec(action.spec, hook_targets=[hook.target.id for hook in action.hook_targets])
    formula = action.formula
    pipeline = compile_formula(formula, scope)
    assert render_pipeline(pipeline, scope) == formula + '\n'
    with ctx.run():
        action.enabled_param.set(True)
        expected = FormulaNode.compute(action)
        actual = execute_pipeline_spec(action, pipeline)
    assert _values(actual, years=(2020, 2025)) == pytest.approx(_values(expected, years=(2020, 2025)))
    assert _values(actual, years=(2025,)) == {2025: pytest.approx(-20)}


def test_interpolate_is_one_operation_in_formulas_and_pipelines() -> None:
    from nodes.pipeline.executor import execute_pipeline_spec
    from nodes.pipeline.formula import FormulaScope, compile_formula

    ctx = _context(_relative_config(_relative()))
    action = ctx.get_action('relative')
    scope = FormulaScope.for_node_spec(action.spec)
    years = (2020, 2021, 2022, 2023, 2024, 2025)
    with ctx.run():
        varss = action._collect_eval_vars()
        by_formula = action.evaluate_formula('interpolate(factor)', varss)
        by_alias = action.evaluate_formula('linear_interpolate(factor)', varss)
        # The action's output is energy, so the pipeline gives the factor a unit.
        pipeline = compile_formula("interpolate(factor) * quantity(1, 'kWh/a')", scope)
        by_pipeline = execute_pipeline_spec(action, pipeline)
    expected = {2020: 0.5, 2021: 0.56, 2022: 0.62, 2023: 0.68, 2024: 0.74, 2025: 0.8}
    for df in (by_formula, by_alias, by_pipeline):
        assert _values(df, years=years) == pytest.approx(expected)


def test_a_hook_names_its_target_by_uuid() -> None:
    from nodes.defs.node_defs import ActionConfig

    snapshot = parse_instance_snapshot(_config(actions=[_saving()]), instance_uuid=uuid4())
    by_identifier = {node.identifier: node for node in snapshot.nodes}
    type_config = by_identifier['saving'].spec.type_config if by_identifier['saving'].spec else None
    assert isinstance(type_config, ActionConfig)
    assert [hook.node for hook in type_config.hooks] == [by_identifier['demand'].uuid]


def test_an_unknown_parent_action_is_a_parse_error() -> None:
    with pytest.raises(InstanceParseError, match="refers to unknown node 'nowhere'"):
        parse_instance_snapshot(_config(actions=[_saving(parent='nowhere')]), instance_uuid=uuid4())


def test_action_impact_on_a_qualified_target() -> None:
    """
    The impact rows get a qualifier too, by the rule for a sum, so all three groups stack.

    A target whose output carries a qualifier column (any node class that combines inputs, since
    qualifiers propagate) used to fail every action's impact with a polars ShapeError.
    """
    ctx = _context(_config(actions=[_saving()]))
    target = _FixedOutputNode(
        id='qualified',
        context=ctx,
        name=TranslatedString('qualified', default_language='en'),
        unit=unit_registry.parse_units('kWh/a'),
        quantity='energy',
        fixed_df=_reported(_ppdf([(2018, 100.0), (2025, 90.0)], unit='kWh/a'), reported=True),
    )
    ctx.add_node(target)
    with ctx.run():
        saving = ctx.get_action('saving')
        saving.enabled_param.set(True)
        impact = saving.compute_impact(target)

    qual = qualifiers.qualifier_column(VALUE_COLUMN)
    assert qual in impact.columns
    assert impact['Impact'].n_unique() == 3
    assert impact.filter(pl.col('Impact') == 'Impact')[qual].null_count() == 0


def test_scenario_impact_on_a_qualified_target() -> None:
    """
    Scenario impact rows get a qualifier too, as an action's do (`test_action_impact_on_a_qualified_target`).

    `compute_scenario_impact` stacks the same three groups of rows and failed with the same polars
    ShapeError on any target carrying a qualifier column.
    """
    config = _config(actions=[_saving()])
    config['scenarios'] = [
        {'id': 'default', 'name': 'Default', 'default': True, 'all_actions_enabled': True},
        {'id': 'baseline', 'name': 'Baseline'},
    ]
    ctx = _context(config)
    target = _FixedOutputNode(
        id='qualified',
        context=ctx,
        name=TranslatedString('qualified', default_language='en'),
        unit=unit_registry.parse_units('kWh/a'),
        quantity='energy',
        fixed_df=_reported(_ppdf([(2018, 100.0), (2025, 90.0)], unit='kWh/a'), reported=True),
    )
    ctx.add_node(target)
    with ctx.run():
        impact = compute_scenario_impact(target, target.require_baseline_scenario())

    qual = qualifiers.qualifier_column(VALUE_COLUMN)
    assert qual in impact.columns
    assert impact['Impact'].n_unique() == 3
    assert impact.filter(pl.col('Impact') == 'Impact')[qual].null_count() == 0


def _share(**extra: Any) -> dict[str, Any]:
    """Return an action whose output is a share of what it acts on."""
    return _saving(**{
        'unit': 'dimensionless',
        'quantity': 'fraction',
        'historical_values': [[2018, -0.5], [2020, -0.5]],
        'forecast_values': [[2025, -0.1]],
        'output_nodes': [{'id': 'demand', 'hook': True, 'hook_mode': 'relative'}],
        **extra,
    })


def test_a_relative_hook_adds_a_share_of_the_un_hooked_value_in_forecast_years_only() -> None:
    ctx = _context(_config(actions=[_share()]))
    with ctx.run():
        ctx.get_action('saving').enabled_param.set(True)
        total = ctx.get_node('total').get_output_pl()
        assert _values(total) == {2018: 100, 2019: 100, 2020: 100, 2025: 90}
        assert str(total.get_unit(VALUE_COLUMN)) == 'kWh/a'


def test_relative_and_absolute_hooks_on_one_node_add_up_without_compounding() -> None:
    actions = [_share(), _share(id='other', forecast_values=[[2025, -0.2]]), _saving(id='absolute', forecast_values=[[2025, -5]])]
    ctx = _context(_config(actions=actions))
    with ctx.run():
        for action_id in ('saving', 'other', 'absolute'):
            ctx.get_action(action_id).enabled_param.set(True)
        # 100 - 10 % - 20 % - 5: both shares are of the same un-hooked 100.
        assert _values(ctx.get_node('demand').get_output_pl())[2025] == pytest.approx(65)


def test_a_relative_hook_refuses_an_amount() -> None:
    ctx = _context(_config(actions=[_saving(output_nodes=[{'id': 'demand', 'hook': True, 'hook_mode': 'relative'}])]))
    with ctx.run():
        ctx.get_action('saving').enabled_param.set(True)
        with pytest.raises(NodeError, match='share without a unit'):
            ctx.get_node('demand').get_output_pl()


def test_the_hook_mode_survives_the_snapshot_round_trip_and_rejects_unknown_values() -> None:
    snapshot = parse_instance_snapshot(_config(actions=[_share()]), instance_uuid=uuid4())
    restored = InstanceSnapshot.model_validate_json(snapshot.model_dump_json())
    ctx = InstanceLoader(snapshot=restored).context
    with ctx.run():
        ctx.get_action('saving').enabled_param.set(True)
        assert _values(ctx.get_node('demand').get_output_pl())[2025] == 90
    bad = _saving(output_nodes=[{'id': 'demand', 'hook': True, 'hook_mode': 'multiply'}])
    with pytest.raises(InstanceParseError, match='hook_mode'):
        parse_instance_snapshot(_config(actions=[bad]), instance_uuid=uuid4())


def test_a_path_of_levels_acts_as_its_ratio_to_the_last_historical_year() -> None:
    """
    A published projection is a path of levels, and what it means for a node is its relative change.

    The share is taken against the path's own value in the instance's last historical year, so
    the same path serves instances whose history ends in different years.
    """
    path = {
        'id': 'path',
        'type': 'simple.AdditiveNode',
        'name': 'Projected factor',
        'unit': 'g/kWh',
        'quantity': 'emission_factor',
        'historical_values': [[2018, 400], [2019, 350], [2020, 300]],
        'forecast_values': [[2025, 150]],
    }
    action = {
        'id': 'cleaner',
        'type': 'formula.FormulaAction',
        'name': 'Cleaner mix',
        'unit': 'dimensionless',
        'quantity': 'fraction',
        'input_nodes': ['path'],
        'params': [{'id': 'formula', 'value': 'ratio_to_max_hist_year(path) - 1'}],
        'output_nodes': [{'id': 'demand', 'hook': True, 'hook_mode': 'relative'}],
    }
    config = _config(actions=[action])
    config['nodes'].append(path)
    ctx = _context(config)
    with ctx.run():
        ctx.get_action('cleaner').enabled_param.set(True)
        # 150 / 300 of the un-hooked 100; the path's own history leaves the node's alone.
        assert _values(ctx.get_node('demand').get_output_pl()) == {2018: 100, 2019: 100, 2020: 100, 2025: 50}
