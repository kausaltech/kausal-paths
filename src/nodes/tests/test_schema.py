from typing import TYPE_CHECKING
from uuid import uuid4

from django.utils import timezone
from django.utils.translation import get_language

import pytest

from nodes.defs.instance_defs import ActionGroup
from nodes.metric import DimensionalMetric, Metric
from nodes.tests.factories import ActionNodeFactory, NodeConfigFactory, NodeFactory
from nodes.units import unit_registry

if TYPE_CHECKING:
    from nodes.actions.simple import AdditiveAction
    from nodes.context import Context
    from nodes.node import Node
    from nodes.scenario import Scenario

pytestmark = pytest.mark.django_db


def test_instance_type(graphql_client_query_data, instance, instance_config):
    years = instance_config.ensure_spec().years
    data = graphql_client_query_data(
        """
        query {
          instance {
            __typename
            id
            name
            targetYear
            modelEndYear
            referenceYear
            minimumHistoricalYear
            maximumHistoricalYear
            leadTitle
            leadParagraph
          }
        }
        """
    )
    expected = {
        'instance': {
            '__typename': 'InstanceType',
            'id': instance.id,
            'name': instance.name,
            'targetYear': years.target,
            'modelEndYear': years.model_end or years.target or timezone.now().year,
            'referenceYear': years.reference,
            'minimumHistoricalYear': years.min_historical or years.reference or timezone.now().year,
            'maximumHistoricalYear': years.max_historical,
            'leadTitle': instance_config.lead_title,
            'leadParagraph': instance_config.lead_paragraph,
        }
    }
    assert data == expected


def test_action_group_membership_uses_stable_group_id(
    graphql_client_query_data,
    action_node,
    instance,
    instance_config,
):
    group_uuid = uuid4()
    runtime_group = ActionGroup(uuid=group_uuid, id='energy', name='Energy')
    action_node.group = runtime_group
    instance.action_groups = [runtime_group]

    spec = instance_config.ensure_spec().model_copy(deep=True)
    spec.action_groups = [ActionGroup(uuid=group_uuid, id='energy', name='Energy')]
    instance_config.spec = spec
    instance_config.save(update_fields=['spec'])

    data = graphql_client_query_data(
        """
        query {
          instance {
            actionGroups {
              id
              actions {
                id
              }
            }
          }
        }
        """
    )

    assert data == {
        'instance': {
            'actionGroups': [
                {
                    'id': 'energy',
                    'actions': [{'id': action_node.id}],
                }
            ]
        }
    }


def test_forecast_metric_type(
    graphql_client_query_data, additive_action: AdditiveAction, context: Context, baseline_scenario: Scenario
):
    context.generate_baseline_values()
    metric = Metric.from_node(additive_action)
    assert metric is not None
    data = graphql_client_query_data(
        """
        query($id: ID!) {
          node(id: $id) {
            metric {
              __typename
              id
              name
              unit {
                __typename
                short
              }
              historicalValues {
                __typename
                year
                value
              }
              forecastValues {
                __typename
                year
                value
              }
              baselineForecastValues {
                __typename
                year
                value
              }
            }
          }
        }
        """,
        variables={'id': additive_action.id},
    )
    expected_historical_values = [
        {
            '__typename': 'YearlyValue',
            'year': yearly_value.year,
            'value': yearly_value.value,
        }
        for yearly_value in metric.get_historical_values()
    ]
    expected_forecast_values = [
        {
            '__typename': 'YearlyValue',
            'year': yearly_value.year,
            'value': yearly_value.value,
        }
        for yearly_value in metric.get_forecast_values()
    ]
    expected_baseline_forecast_values = [
        {
            '__typename': 'YearlyValue',
            'year': yearly_value.year,
            'value': yearly_value.value,
        }
        for yearly_value in metric.get_baseline_forecast_values()
    ]

    assert metric.unit is not None
    unit_pretty_short = unit_registry.pretty_formatter.format_unit(
        metric.unit, locale=get_language(), length='short', use_plural=False
    )

    expected = {
        'node': {
            'metric': {
                '__typename': 'ForecastMetricType',
                'id': metric.id,
                'name': metric.name,
                'unit': {
                    '__typename': 'UnitType',
                    'short': unit_pretty_short,
                },
                'historicalValues': expected_historical_values,
                'forecastValues': expected_forecast_values,
                'baselineForecastValues': expected_baseline_forecast_values,
            }
        }
    }
    assert data == expected


@pytest.fixture
def stub_impact_metric(monkeypatch: pytest.MonkeyPatch) -> None:
    """Name each impact metric by its source and target, without computing either node."""

    def impact(source, target, goal=None):
        return Metric(id=f'{source.id}-{target.id}-impact', name='impact', df=None)  # type: ignore[arg-type]

    monkeypatch.setattr('nodes.graphql.types.node.get_impact_metric', impact)


@pytest.mark.usefixtures('stub_impact_metric')
@pytest.mark.parametrize('impact_first', [True, False])
def test_impact_metric_takes_its_source_from_its_own_downstream_list(
    graphql_client_query_data, additive_action: AdditiveAction, instance_config, impact_first: bool
):
    """
    `impactMetric` under `downstreamNodes` measures the list's node; everywhere else, the node itself.

    The upstream node used to be stored on the request, so any `impactMetric` resolved after a
    `downstreamNodes` list picked it up: the action's own impact came out as its impact on itself,
    depending only on which of the two fields the query asked for first.
    """
    from nodes.models import test_instance_registry

    NodeConfigFactory.create(instance=instance_config, identifier=additive_action.id)
    ctx = test_instance_registry[instance_config.identifier].context
    outcome = NodeFactory.create(context=ctx, is_outcome=True)
    additive_action.add_output_node(outcome)
    ctx.finalize_nodes()
    own = 'impactMetric { id }'
    listed = 'downstreamNodes { id impactMetric { id } }'
    fields = f'{own} {listed}' if impact_first else f'{listed} {own}'
    data = graphql_client_query_data(
        'query($id: ID!) { node(id: $id) { %s } }' % fields,
        variables={'id': additive_action.id},
    )
    node = data['node']
    assert node['impactMetric'] == {'id': f'{additive_action.id}-{outcome.id}-impact'}
    assert node['downstreamNodes'] == [{'id': outcome.id, 'impactMetric': {'id': f'{additive_action.id}-{outcome.id}-impact'}}]


@pytest.mark.usefixtures('stub_impact_metric')
def test_node_type(graphql_client_query_data, additive_action, instance_config):
    from nodes.models import test_instance_registry

    NodeConfigFactory.create(instance=instance_config, identifier=additive_action.id)
    instance = test_instance_registry[instance_config.identifier]
    ctx = instance.context
    assert ctx.instance == instance
    input_node = NodeFactory.create(context=ctx)
    additive_action.add_input_node(input_node)
    output_node = NodeFactory.create(context=ctx, is_outcome=True)
    additive_action.add_output_node(output_node)
    upstream_action = ActionNodeFactory.create(context=ctx)
    input_node.add_input_node(upstream_action)
    data = graphql_client_query_data(
        """
        query($id: ID!) {
          node(id: $id) {
            __typename
            id
            name
            color
            unit {
              __typename
            }
            quantity
            goals {
              __typename
              year
              value
            }
            isAction
            inputNodes {
              __typename
              id
            }
            outputNodes {
              __typename
              id
            }
            downstreamNodes {
              __typename
              id
            }
            upstreamNodes {
              __typename
              id
            }
            ... on Node {
              upstreamActions {
                __typename
                id
              }
            }
            metric {
              __typename
              id
            }
            impactMetric {
              __typename
              id
            }
            parameters {
              __typename
              id
            }
            shortDescription
            description
            ... on ActionNode {
              decisionLevel
            }
          }
        }
    """,
        variables={'id': additive_action.id},
    )

    expected = {
        'node': {
            '__typename': 'ActionNode',
            'id': additive_action.id,
            'name': str(additive_action.name),
            'color': additive_action.color,
            'unit': {'__typename': 'UnitType'},
            'quantity': additive_action.quantity,
            'goals': [
                {
                    '__typename': 'NodeGoal',
                    'year': g.year,
                    'value': g.value,
                }
                for g in additive_action.goals.get_dimensionless().values
            ],
            'isAction': True,
            'decisionLevel': additive_action.decision_level.name,
            'inputNodes': [
                {
                    '__typename': 'Node',
                    'id': input_node.id,
                }
            ],
            'outputNodes': [
                {
                    '__typename': 'Node',
                    'id': output_node.id,
                }
            ],
            'downstreamNodes': [
                {
                    '__typename': 'Node',
                    'id': output_node.id,
                }
            ],
            'upstreamNodes': [
                {
                    '__typename': 'Node',
                    'id': input_node.id,
                },
                {
                    '__typename': 'ActionNode',
                    'id': upstream_action.id,
                },
            ],
            # 'upstreamActions': [{
            #     '__typename': 'NodeType',
            #     'id': upstream_action.id,
            # }],
            'metric': {
                '__typename': 'ForecastMetricType',
                'id': additive_action.id,
            },
            'impactMetric': {
                '__typename': 'ForecastMetricType',
                'id': f'{additive_action.id}-{output_node.id}-impact',
            },
            'parameters': [
                {
                    '__typename': 'BoolParameterType',
                    'id': additive_action.enabled_param.global_id,
                }
            ],
            'shortDescription': '<p>%s</p>\n' % str(additive_action.description),
            'description': None,
        }
    }
    assert data == expected


def test_scenario_type(graphql_client_query_data, context, scenario):
    is_active = scenario == context.active_scenario
    data = graphql_client_query_data(
        """
        query($id: ID!) {
          scenario(id: $id) {
            __typename
            id
            name
            isActive
            isDefault
          }
        }
        """,
        variables={'id': scenario.id},
    )
    expected = {
        'scenario': {
            '__typename': 'ScenarioType',
            'id': scenario.id,
            'name': str(scenario.name),
            'isActive': is_active,
            'isDefault': scenario.default,
        }
    }
    assert data == expected


NODE_TEXTS = """
query($id: ID!) {
  node(id: $id) {
    description
    explanation
  }
}
"""


@pytest.mark.parametrize('show_explanations', [True, False])
def test_explanation_has_its_own_field_and_never_fills_the_description(
    graphql_client_query_data, instance, node, monkeypatch, show_explanations: bool
):
    # The explanation used to stand in for an empty description, so the editor offered
    # it for editing and a save turned it into authored text that no longer followed
    # the model. It now comes only through `explanation`, and only when enabled.
    instance.features.show_explanations = show_explanations
    monkeypatch.setattr(type(node), 'get_explanation', lambda _self: '<p>How it is computed</p>')

    data = graphql_client_query_data(NODE_TEXTS, variables={'id': node.id})

    assert data['node']['description'] is None
    assert data['node']['explanation'] == ('<p>How it is computed</p>' if show_explanations else None)


NODE_METRIC_DIM = """
query($id: ID!) {
  node(id: $id) {
    metricDim {
      id
    }
  }
}
"""


@pytest.mark.parametrize(('quantity', 'has_graph'), [('energy', True), ('argument', False)])
def test_argument_node_has_no_metric_to_graph(graphql_client_query_data, context, monkeypatch, quantity: str, has_graph: bool):
    # An argument node outputs a placeholder zero; served as a metric, the node page drew it as a
    # line at zero with an axis that had no range. Whether the metric is built at all is what
    # differs, so the build itself is recorded rather than run.
    built: list[str] = []

    def from_node(node: Node, *, extra_scenarios: list[Scenario], historical_only: bool) -> None:
        built.append(node.id)

    monkeypatch.setattr(DimensionalMetric, 'from_node', from_node)
    node = NodeFactory.create(context=context, quantity=quantity)

    data = graphql_client_query_data(NODE_METRIC_DIM, variables={'id': node.id})

    assert data['node']['metricDim'] is None
    assert built == ([node.id] if has_graph else [])
