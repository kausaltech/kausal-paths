from typing import TYPE_CHECKING, Annotated, cast

import strawberry as sb

from kausal_common.strawberry.pydantic import pydantic_type

from paths.graphql_helpers import pass_context

from nodes.scenario import CustomScenario, Scenario

from .metric import MetricDimensionCategoryType, MetricDimensionType

if TYPE_CHECKING:
    from nodes.context import Context
    from nodes.graphql.types.node import ActionNodeType


@sb.type
class ScenarioParameterOverrideType:
    parameter_id: str
    value: sb.scalars.JSON


@pydantic_type(model=Scenario)
class ScenarioType:
    uuid: sb.auto
    kind: sb.auto
    all_actions_enabled: bool
    is_selectable: sb.auto

    @sb.field(
        description=(
            'The string the scenario is known by: its identifier, or its UUID when it has none. '
            'This is what `activateScenario` and `model(scenario:)` take.'
        ),
    )
    @staticmethod
    def id(root: Scenario) -> sb.ID:
        return sb.ID(root.id)

    @sb.field(
        description='Years that have observed data in this instance; set on the progress-tracking scenario only.',
        deprecation_reason='This is a property of the instance, not of a scenario, and will move there.',
    )
    @staticmethod
    def actual_historical_years(root: Scenario) -> list[int] | None:
        return root.get_actual_historical_years()

    @sb.field
    @staticmethod
    def name(root: Scenario) -> str:
        return str(root.name)

    @sb.field(description='Same as `id`.')
    @staticmethod
    def identifier(root: Scenario) -> str:
        return root.id

    @sb.field
    @staticmethod
    def description(root: Scenario) -> str | None:
        return str(root.description) if root.description is not None else None

    @sb.field(
        description=(
            'For the custom scenario, the scenario its overrides are applied on top of; null for '
            'every other scenario. The custom scenario is a diff, and this is what it is a diff '
            'against -- it changes when the visitor edits a parameter while a different scenario '
            'is active.'
        ),
    )
    @staticmethod
    def base_scenario(root: Scenario) -> Annotated['ScenarioType', sb.lazy('nodes.graphql.types.scenario')] | None:
        if not isinstance(root, CustomScenario):
            return None
        return cast('ScenarioType', root.resolve_base())

    @sb.field(
        description=(
            'The parameters this scenario sets. Empty for the custom scenario: a visitor'
            "'s own overrides live in the session rather than in the model, so use "
            '`customizedParameters` to learn which parameters differ from the base.'
        ),
    )
    @staticmethod
    def parameter_overrides(root: Scenario) -> list[ScenarioParameterOverrideType]:
        return [
            ScenarioParameterOverrideType(parameter_id=param_id, value=cast('sb.scalars.JSON', value))
            for param_id, value in root.param_values.items()
        ]

    @sb.field(
        description=(
            'Ids of the parameters the custom scenario overrides on top of its base; empty for '
            'every other scenario. Together with `baseScenario` this is enough to show a visitor '
            'how their own scenario differs from the one they branched from.'
        ),
    )
    @staticmethod
    def customized_parameters(root: Scenario) -> list[str]:
        if not isinstance(root, CustomScenario):
            return []
        return list(root.get_customized_param_ids())

    @sb.field
    @pass_context
    @staticmethod
    def is_active(root: Scenario, context: 'Context') -> bool:
        return context.active_scenario == root

    @sb.field
    @staticmethod
    def is_default(root: Scenario) -> bool:
        return root.default


@sb.type
class ScenarioValue:
    scenario: ScenarioType
    value: float | None
    year: int


@sb.type
class MetricDimensionCategoryValue:
    dimension: MetricDimensionType
    category: MetricDimensionCategoryType
    value: float | None
    year: int


@sb.type
class ActionImpactType:
    action: Annotated['ActionNodeType', sb.lazy('nodes.graphql.types.node')]
    value: float
    year: int
    is_enabled: bool = sb.field(
        description=(
            'Whether the action is enabled in the scenario this impact was computed in. Use this '
            'rather than `action.isEnabled`, which reports the scenario the visitor has active.'
        ),
    )


@sb.type
class ScenarioActionImpacts:
    scenario: ScenarioType
    impacts: list[ActionImpactType]
