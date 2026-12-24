import contextlib
import re
from datetime import datetime
from typing import TYPE_CHECKING, Annotated, Any, Optional, cast  # pyright: ignore[reportDeprecated]
from uuid import NAMESPACE_URL, UUID, uuid5

import strawberry as sb
from django.contrib.contenttypes.models import ContentType
from graphql.error import GraphQLError
from wagtail.blocks.stream_block import StreamValue
from wagtail.fields import StreamField
from wagtail.rich_text import RichText as WagtailRichText, expand_db_html

import sentry_sdk
from grapple.types.streamfield import StreamFieldInterface
from markdown_it import MarkdownIt

from kausal_common.datasets.models import Dataset as DatasetModel
from kausal_common.strawberry.grapple import grapple_field
from kausal_common.strawberry.permissions import UserPermissionsMixin
from kausal_common.strawberry.pydantic import StrawberryPydanticType, pydantic_type
from kausal_common.strawberry.registry import register_strawberry_type

from paths import gql
from paths.graphql_helpers import graphql_error_nodes, pass_context
from paths.graphql_types import UnitType

from frameworks.models import Framework
from nodes import visualizations as viz
from nodes.actions.action import ActionNode
from nodes.actions.parent import ParentActionNode
from nodes.constants import DecisionLevel
from nodes.defs.binding_def import DatasetBindingDef, EdgeBindingDef
from nodes.defs.node_defs import ActionConfig, ActionHookDef, FormulaConfig, NodeKind, NodeSpec, PipelineConfig, SimpleConfig
from nodes.exceptions import NodeError
from nodes.graph_layout import NodeGraphLayoutMeta
from nodes.graphql.editability import port_editable, runtime_source
from nodes.graphql.types.change_history import EditableEntity, fetch_entity_history_by_uuid
from nodes.graphql.types.impact import get_impact_metric
from nodes.instance_graph import node_class_for_spec
from nodes.metric import DimensionalFlow, DimensionalMetric, Metric
from nodes.models import InstanceConfig, NodeConfig
from nodes.node import Node, NodeErrorPhase, NodeStatus
from nodes.quantities import get_registry as get_quantity_registry
from nodes.scenario import Scenario, ScenarioKind
from nodes.uncertainty import summaries
from nodes.uncertainty.sample_frames import DEFAULT_QUANTILES
from params import Parameter

from .constraints import ConstraintConflictType, conflicts_for_node
from .graph import ActionGroupType, DatasetPortType, NodeEdgeType, action_group_type
from .layout import NodeLayoutType
from .metric import (
    DimensionalFlowType,
    DimensionalMetricType,
    ForecastMetricType,
    NodeGoal,
    VisualizationEntry,
)
from .spec import InputPortDeclarationType, InputPortType, OutputPortType
from .uncertainty import DistributionType

if TYPE_CHECKING:
    from collections.abc import Callable

    from datasets.graphql.types import DatasetType
    from nodes.context import Context
    from nodes.goals import NodeGoalsEntry
    from nodes.graphql.types.change_history import InstanceModelLogEntryType
    from nodes.quantities import QuantityKind
    from params.schema import ParameterInterface


markdown = MarkdownIt('commonmark', {'html': True})


@sb.type
class QuantityKindType:
    id: sb.ID
    identifier: sb.ID = sb.field(description='Stable identifier of the quantity kind. Currently an alias of `id`.')
    label: str
    icon: str | None
    qudt_iri: str | None
    is_stackable: bool
    is_activity: bool
    is_factor: bool
    is_unit_price: bool

    @classmethod
    def from_kind(cls, kind: QuantityKind) -> QuantityKindType:
        return cls(
            id=sb.ID(kind.id),
            identifier=sb.ID(kind.id),
            label=str(kind.label),
            icon=kind.icon,
            qudt_iri=kind.qudt_iri,
            is_stackable=kind.is_stackable,
            is_activity=kind.is_activity,
            is_factor=kind.is_factor,
            is_unit_price=kind.is_unit_price,
        )


@pydantic_type(
    model=ActionHookDef,
    description="The action acts on another node's output port: its own output port is added to it.",
)
class ActionHookType:
    node: sb.auto = sb.field(description='UUID of the node the action acts on.')
    port: sb.auto = sb.field(description='Output port of that node; null when the node has a single output.')
    from_port: sb.auto = sb.field(description="The action's output port; null when the action has a single output.")
    mode: sb.auto = sb.field(
        description="Whether the action's output is an amount in the target's unit or a share of its un-hooked value."
    )


@pydantic_type(model=ActionConfig)
class ActionConfigType:
    hooks: list[ActionHookType]
    formula: sb.auto
    node_class: sb.auto
    decision_level: sb.auto
    group: sb.auto
    parent: sb.auto
    no_effect_value: sb.auto


@pydantic_type(model=SimpleConfig)
class SimpleConfigType:
    node_class: sb.auto


@pydantic_type(model=FormulaConfig)
class FormulaConfigType:
    formula: str


@pydantic_type(model=PipelineConfig)
class PipelineConfigType:
    output_ref: sb.auto
    description: sb.auto

    @sb.field(graphql_type=sb.scalars.JSON, description='The steps, in their stored form.')
    @staticmethod
    def operations(root: 'PipelineConfigType') -> list[dict[str, Any]]:
        model = cast('PipelineConfig', root._original_model)  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue]
        return model.model_dump(mode='json', by_alias=True, exclude_none=True)['operations']


@pydantic_type(model=NodeSpec)
class NodeSpecType(StrawberryPydanticType[NodeSpec]):
    type_config: Annotated[
        ActionConfigType | SimpleConfigType | FormulaConfigType | PipelineConfigType,
        sb.union('NodeConfigUnion'),
    ]
    action_hooks: sb.auto = sb.field(
        description='Whether an instance inheriting this node from a framework may let its own actions act on it.'
    )

    _node: sb.Private['Node | None'] = None

    @sb.field
    @staticmethod
    def input_ports(root: 'NodeSpecType', info: gql.Info) -> list[InputPortType]:

        node = root._node
        assert node is not None
        node_uuid = get_node_uuid_with_fallback(node)
        config = node.context.instance.config
        assert config is not None
        if node.db_obj is not None and config.template_revision_id is None:
            bindings = [
                *(b for b in node.db_obj.port_edge_bindings if b.port_ref.node_uuid == node_uuid),
                *node.db_obj.port_dataset_bindings,
            ]
        else:
            bindings = info.context.require_instance_graph(config, source=runtime_source(info, node)).bindings_for_node(node_uuid)
        resources = info.context.instance_resources
        assert resources is not None
        editions = resources.require_dataset_editions(config, runtime_source(info, node))
        ports = []
        for port in root._original_model.input_ports:
            members: list[NodeEdgeType | DatasetPortType] = []
            for binding in bindings:
                if binding.port_ref.port_id != port.id:
                    continue
                if isinstance(binding, EdgeBindingDef):
                    members.append(NodeEdgeType.from_binding(binding, node=node))
                elif isinstance(binding, DatasetBindingDef):
                    members.append(
                        DatasetPortType.from_binding(
                            binding,
                            node=node,
                            editions=editions,
                        )
                    )
            ports.append(InputPortType.from_def(port, bindings=members, node_uuid=node_uuid, node=node))
        return ports

    @sb.field
    @staticmethod
    def output_ports(root: 'NodeSpecType', info: gql.Info) -> list[OutputPortType]:

        node = root._node
        assert node is not None
        node_uuid = get_node_uuid_with_fallback(node)
        config = node.context.instance.config
        assert config is not None
        bindings = (
            node.db_obj.port_edge_bindings
            if node.db_obj is not None and config.template_revision_id is None
            else info.context.require_instance_graph(config, source=runtime_source(info, node)).bindings
        )
        return [
            OutputPortType.from_def(
                port,
                node=node,
                node_uuid=node_uuid,
                edges=[
                    NodeEdgeType.from_binding(binding)
                    for binding in bindings
                    if isinstance(binding, EdgeBindingDef)
                    and binding.from_ref.node_uuid == node_uuid
                    and binding.from_ref.port_id == port.id
                ],
            )
            for port in root._original_model.output_ports
        ]

    @sb.field(graphql_type=list[ConstraintConflictType])
    @staticmethod
    def constraint_conflicts(root: 'NodeSpecType', info: gql.Info) -> list[ConstraintConflictType]:

        assert root._node is not None
        config = root._node.context.instance.config
        source = runtime_source(info, root._node)
        return conflicts_for_node(
            info.context.require_instance_graph(config, source=source),
            info.context.require_constraint_solve(config, source=source),
            get_node_uuid_with_fallback(root._node),
        )

    @sb.field(
        description=(
            "The node class's semantic input roles, with the ports currently instantiating each. "
            'This is the catalog behind add-port affordances: a repeatable role can always take '
            'another instance, a non-repeatable role at most one.'
        ),
    )
    @staticmethod
    def input_port_declarations(root: 'NodeSpecType') -> list['InputPortDeclarationType']:
        spec = root._original_model
        node_class = node_class_for_spec(spec)
        return [
            InputPortDeclarationType.from_declaration(declaration, spec.input_ports)
            for declaration in node_class.input_port_declarations
        ]

    @sb.field(
        description=(
            'Whether the editor may add free-form input ports on this node '
            '(instance-authored algebra: formula and pipeline nodes).'
        ),
    )
    @staticmethod
    def supports_authored_ports(root: 'NodeSpecType') -> bool:
        return node_class_for_spec(root._original_model).supports_authored_ports


@sb.type(name='NodeError')
class NodeErrorType:
    """A problem recorded at a node during initialization or computation."""

    phase: NodeErrorPhase
    message: str


def _maybe_compute_status(node: Node, compute: bool) -> None:
    """
    Trigger computation to determine a node's status, on explicit opt-in.

    Init-phase failures are known without computing, so ``status`` is cheap by
    default; pass ``compute=true`` (e.g. from a node-detail view) to actually run
    ``get_output_pl()`` and surface a compute failure. A failure leaves the node's
    status/errors populated, so the exception is swallowed here.
    """
    if not compute or node.status is not None:
        return
    # get_output_pl records FAILED status + the error on the node before raising, so we only
    # need to suppress the exception here.
    with contextlib.suppress(NodeError):
        node.get_output_pl()


@sb.type(name='NodeEditor')
class NodeEditorFields:
    _node: sb.Private['Node']
    _config: sb.Private[InstanceConfig]

    @sb.field(
        graphql_type=list[Annotated['InstanceModelLogEntryType', sb.lazy('nodes.graphql.types.change_history')]],
        description='Row-level change history for this node, newest first.',
    )
    @staticmethod
    def change_history(
        root: 'NodeEditorFields',
        info: gql.Info,
        limit: int = 50,
        before: datetime | None = None,
    ) -> list[Any]:
        if not root._config.gql_action_allowed(info, 'change', raise_on_denied=False):
            return []
        return fetch_entity_history_by_uuid(
            NodeConfig,
            get_node_uuid_with_fallback(root._node),
            info,
            limit=limit,
            before=before,
        )

    @sb.field(
        graphql_type=list[Annotated['DatasetType', sb.lazy('datasets.graphql.types')]],
        description='Datasets owned by this node.',
    )
    @staticmethod
    def datasets(root: 'NodeEditorFields', info: gql.Info) -> list[Any]:
        from datasets.graphql.types import DatasetType

        nc = root._node.db_obj
        if nc is None:
            return []
        qs = (
            DatasetModel.objects
            .get_queryset()
            .with_schema_editability(Framework)
            .filter(scope_content_type=ContentType.objects.get_for_model(NodeConfig), scope_id=nc.pk)
            .viewable_by(info.context.user)
            .select_related('schema', 'created_by', 'last_modified_by')
            .prefetch_related('schema__metrics__validation_rules', 'schema__dimensions__dimension__categories', 'schema__scopes')
            .order_by('created_at', 'pk')
        )
        return [DatasetType.from_model(ds) for ds in qs]

    @sb.field
    @staticmethod
    def status(root: 'NodeEditorFields', compute: bool = False) -> NodeStatus | None:
        """Health of the node; null until evaluated. Pass `compute: true` to run it now (may be slow)."""
        _maybe_compute_status(root._node, compute)
        return root._node.status

    @sb.field
    @staticmethod
    def errors(root: 'NodeEditorFields', compute: bool = False) -> list[NodeErrorType]:
        """Problems recorded at this node (own errors only). Pass `compute: true` to run it now (may be slow)."""
        _maybe_compute_status(root._node, compute)
        return [NodeErrorType(phase=e.phase, message=e.message) for e in root._node.status_errors]

    @sb.field(graphql_type=list['NodeInterface'])
    @staticmethod
    def failure_origins(root: 'NodeEditorFields', compute: bool = False) -> list['Node']:
        """
        Upstream nodes whose own failure this node inherits; empty when the problem is the node's own.

        A node that fails, or computes without an input, because an upstream node failed records
        no error of its own (see `errors`). These are the nodes where the errors are.
        """
        _maybe_compute_status(root._node, compute)
        return list(root._node.failure_origins)

    @sb.field(graphql_type=NodeSpecType | None)
    @staticmethod
    def spec(root: 'NodeEditorFields') -> NodeSpecType | None:
        node = root._node
        if node.has_spec:
            spec_type = NodeSpecType.from_pydantic(node.spec)
        else:
            nc = node.db_obj
            if nc is None:
                return None
            if nc.spec is None:
                return None
            spec_type = NodeSpecType.from_pydantic(nc.spec)
            node._spec = nc.spec
        spec_type._node = node
        return spec_type

    @sb.field
    @staticmethod
    def node_group(root: 'NodeEditorFields') -> str | None:
        node = root._node
        nc = node.db_obj
        if nc is not None and nc.spec is not None and nc.spec.node_group is not None:
            return nc.spec.node_group
        return node.node_group

    @sb.field
    @staticmethod
    def layout_meta(root: 'NodeEditorFields') -> NodeGraphLayoutMeta:
        return root._node.context.node_graph_classifier.for_node(root._node.id)

    @sb.field
    @staticmethod
    def layout(root: 'NodeEditorFields') -> NodeLayoutType | None:
        nc = root._node.db_obj
        if nc is None:
            return None
        return getattr(nc, 'layout', None)

    @sb.field
    @staticmethod
    def node_type(root: 'NodeEditorFields') -> str:
        typ = str(type(root._node))
        typstr = re.search(r"'([^']*)'", typ)
        if typstr is not None:
            return typstr.group(1)
        return ''

    @sb.field
    @staticmethod
    def tags(root: 'NodeEditorFields') -> list[str] | None:
        return list(root._node.tags)

    @sb.field
    @staticmethod
    def input_dimensions(root: 'NodeEditorFields') -> list[str] | None:
        return list(root._node.input_dimensions.keys())

    @sb.field
    @staticmethod
    def output_dimensions(root: 'NodeEditorFields') -> list[str] | None:
        return list(root._node.output_dimensions.keys())


def get_node_uuid_with_fallback(root: 'Node') -> UUID:  # noqa: UP037
    if root.source_snapshot is not None:
        return root.source_snapshot.uuid
    nc = root.db_obj
    if nc is None:
        return uuid5(NAMESPACE_URL, f'kausal-paths:{root.context.instance.id}:node:{root.id}')
    return nc.uuid


def _node_editor_fields(root: 'Node', info: gql.Info) -> NodeEditorFields | None:  # noqa: UP037
    config = root.context.instance.config
    if config is None or not config.gql_action_allowed(info, 'change', raise_on_denied=False):
        return None
    return NodeEditorFields(_node=root, _config=config)


@sb.interface
class NodeInterface(UserPermissionsMixin):
    id: sb.ID
    unit: UnitType | None
    quantity: str | None

    uuid: UUID = sb.field(resolver=get_node_uuid_with_fallback)

    input_nodes: list['NodeInterface']
    output_nodes: list['NodeInterface']

    @sb.field(
        graphql_type=UUID | None,
        description='Stable UUID, populated for DB-backed nodes. Null for unsynced YAML nodes.',
    )
    @staticmethod
    def resolve_uuid(root: 'Node') -> UUID | None:
        if root.source_snapshot is not None:
            return root.source_snapshot.uuid
        nc = root.db_obj
        return nc.uuid if nc is not None else None

    @sb.field(
        graphql_type=UUID | None,
        description='UUID of the node this one was copied from, if any.',
    )
    @staticmethod
    def copy_of(root: 'Node') -> UUID | None:
        if root.source_snapshot is not None:
            return root.source_snapshot.copy_of

        nc = root.db_obj
        if nc is None or nc.copy_of_id is None:
            return None
        return NodeConfig.objects.filter(pk=nc.copy_of_id).values_list('uuid', flat=True).first()

    @sb.field
    @staticmethod
    def quantity_kind(root: 'Node') -> QuantityKindType | None:
        if root.quantity is None:
            return None
        registry = get_quantity_registry()
        kind = registry.get(root.quantity)
        if kind is None:
            return None
        return QuantityKindType.from_kind(kind)

    @sb.field
    @staticmethod
    def name(root: 'Node') -> str:
        if root.source_snapshot is not None and root.source_snapshot.name is not None:
            return str(root.source_snapshot.name)
        nc = root.db_obj
        if nc is not None and nc.name_i18n:
            return nc.name_i18n
        return str(root.name)

    @sb.field
    @staticmethod
    def short_name(root: 'Node') -> str | None:
        if root.source_snapshot is not None and root.source_snapshot.short_name is not None:
            return str(root.source_snapshot.short_name)
        nc = root.db_obj
        if nc is not None and nc.short_name_i18n:
            return nc.short_name_i18n
        return str(root.short_name) if root.short_name is not None else None

    @sb.field
    @staticmethod
    def order(root: 'Node') -> int | None:
        if root.source_snapshot is not None:
            return root.source_snapshot.order
        return root.order

    @sb.field
    @staticmethod
    def kind(root: 'Node') -> NodeKind | None:
        if root._spec is None:
            return None
        return root.spec.kind

    @sb.field
    @staticmethod
    def identifier(root: 'Node') -> str:
        return root.id

    @sb.field
    @staticmethod
    def is_visible(root: 'Node') -> bool:
        if root.source_snapshot is not None:
            return root.source_snapshot.is_visible
        nc = root.db_obj
        if nc is not None:
            return nc.is_visible
        return root.is_visible

    @sb.field
    @staticmethod
    def is_inherited(root: 'Node') -> bool:
        return root.source_snapshot is not None and root.source_snapshot.template_revision_id is not None

    @sb.field
    @staticmethod
    def is_editable(root: 'Node', info: gql.Info) -> bool:

        return port_editable(info, root)

    @sb.field
    @staticmethod
    def editor(root: 'Node', info: gql.Info) -> NodeEditorFields | None:
        return _node_editor_fields(root, info)

    @sb.field
    @staticmethod
    def color(root: 'Node') -> str | None:
        if root.source_snapshot is not None and root.source_snapshot.color:
            return root.source_snapshot.color
        nc = root.db_obj
        if nc and nc.color:
            return nc.color
        if root.color:
            return root.color
        if root.quantity == 'emissions':
            for parent in root.output_nodes:
                if parent.color:
                    root.color = parent.color
                    return root.color
        return None

    @sb.field(deprecation_reason='Replaced by "goals".')
    @staticmethod
    def target_year_goal(root: 'Node') -> float | None:
        if root.goals is None:
            return None
        goal = root.goals.get_dimensionless()
        if not goal:
            return None
        target_year = root.context.target_year
        vals = goal.get_values()
        for val in vals:
            if val.year == target_year:
                break
        else:
            return None
        return val.value

    @sb.field
    @pass_context
    @staticmethod
    def goals(root: 'Node', context: 'Context', active_goal: sb.ID | None = None) -> list[NodeGoal]:
        if root.goals is None:
            return []
        instance = context.instance
        goal = None
        if active_goal:
            agoal = instance.get_goals(active_goal)
            if agoal.dimensions:
                dim_id, cats = next(iter(agoal.dimensions.items()))
                goal = root.goals.get_exact_match(
                    dim_id,
                    groups=cats.groups,
                    categories=cats.categories,
                )
        if not goal:
            goal = root.goals.get_dimensionless()
        if not goal:
            return []
        return [NodeGoal(year=val.year, value=val.value) for val in goal.get_values()]

    @sb.field(deprecation_reason='Use __typeName instead')
    @staticmethod
    def is_action(root: 'Node') -> bool:
        return isinstance(root, ActionNode)

    @sb.field(
        description=(
            'How the node is computed, generated from its configuration and computation (HTML). '
            'Null unless the instance shows explanations. Kept apart from the authored description, '
            'which never contains it.'
        )
    )
    @pass_context
    @staticmethod
    def explanation(root: 'Node', context: 'Context') -> str | None:
        if not context.instance.features.show_explanations:
            return None
        return root.get_explanation() or None

    @sb.field(graphql_type=list[VisualizationEntry] | None)
    @staticmethod
    def visualizations(root: 'Node') -> list[viz.VisualizationEntryType] | None:
        node_viz = root.visualizations
        if not node_viz:
            return None
        return node_viz.root

    @sb.field(graphql_type=list['NodeInterface'])
    @staticmethod
    def downstream_nodes(
        root: 'Node',
        info: gql.Info,
        max_depth: int | None = None,
        only_outcome: bool = False,
        until_node: sb.ID | None = None,
    ) -> list['Node']:
        info.context.upstream_nodes[tuple(info.path.as_list())] = root
        if until_node is not None:
            try:
                to_node = root.context.get_node(until_node)
            except KeyError:
                raise GraphQLError('Node %s not found' % until_node, graphql_error_nodes(info)) from None
        else:
            to_node = None
        return root.get_downstream_nodes(max_depth=max_depth, only_outcome=only_outcome, until_node=to_node)

    @sb.field(graphql_type=list['NodeInterface'])
    @staticmethod
    def upstream_nodes(
        root: 'Node',
        same_unit: bool = False,
        same_quantity: bool = False,
        include_actions: bool = True,
    ) -> list['Node']:
        def filter_nodes(node: Node) -> bool:
            if same_unit and root.unit != node.unit:
                return False
            if same_quantity and root.quantity != node.quantity:
                return False
            if not include_actions and isinstance(node, ActionNode):
                return False
            if not node.is_visible:
                return False
            return True

        return root.get_upstream_nodes(filter_func=filter_nodes)

    @sb.field(graphql_type=ForecastMetricType | None)
    @staticmethod
    def metric(root: 'Node', goal_id: sb.ID | None = None) -> 'Metric | None':
        return Metric.from_node(root, goal_id=goal_id)

    @sb.field(graphql_type=DimensionalMetricType | None)
    @staticmethod
    def outcome(root: 'Node') -> 'DimensionalMetric | None':
        return getattr(root, 'outcome', None)

    @sb.field(graphql_type=ForecastMetricType | None)
    @pass_context
    @staticmethod
    def impact_metric(
        root: 'Node',
        info: gql.Info,
        context: 'Context',
        target_node_id: sb.ID | None = None,
        goal_id: sb.ID | None = None,
    ) -> 'Metric | None':
        source_node, target_node, goal = _impact_pair(root, info, context, target_node_id, goal_id)
        if not isinstance(source_node, ActionNode):
            return None
        return get_impact_metric(source_node, target_node, goal)

    @sb.field(
        graphql_type=DistributionType | None,
        description=(
            "The distribution of the node's values over the instance's Monte Carlo samples, per year, summed over "
            'its dimensions as `metric` is. Null in a custom scenario, which has no distributions; an error when '
            'the instance has no Monte Carlo.'
        ),
    )
    @staticmethod
    def metric_distribution(
        root: 'Node',
        info: gql.Info,
        goal_id: sb.ID | None = None,
        quantiles: list[float] | None = None,
    ) -> DistributionType | None:
        goal = _goal_of(root.context, info, goal_id)
        return _distribution(
            info, root.context, lambda probabilities: summaries.node_distribution(root, goal, probabilities), quantiles
        )

    @sb.field(
        graphql_type=DistributionType | None,
        description=(
            "The distribution of this action's impact over the instance's Monte Carlo samples, per year, with the "
            'target chosen as for `impactMetric`. Null for a node that is not an action and in a custom scenario; an '
            'error when the instance has no Monte Carlo.'
        ),
    )
    @pass_context
    @staticmethod
    def impact_distribution(
        root: 'Node',
        info: gql.Info,
        context: 'Context',
        target_node_id: sb.ID | None = None,
        goal_id: sb.ID | None = None,
        quantiles: list[float] | None = None,
    ) -> DistributionType | None:
        source_node, target_node, goal = _impact_pair(root, info, context, target_node_id, goal_id)
        if not isinstance(source_node, ActionNode):
            return None
        action = source_node
        return _distribution(
            info,
            context,
            lambda probabilities: summaries.impact_distribution(action, target_node, goal, probabilities),
            quantiles,
        )

    @sb.field(ForecastMetricType, graphql_type=list[ForecastMetricType])
    @staticmethod
    def impact_metrics(root: 'Node') -> list['Metric']:
        if not isinstance(root, ActionNode):
            return []
        metrics = []
        for outcome_node in root.get_downstream_nodes(only_outcome=True):
            metric_val = get_impact_metric(root, outcome_node)
            if metric_val is not None:
                metrics.append(metric_val)
        return metrics

    @sb.field(graphql_type=list[ForecastMetricType] | None)
    @staticmethod
    def metrics(root: 'Node') -> list['Metric'] | None:
        return getattr(root, 'metrics', None)

    @sb.field(graphql_type=DimensionalFlowType | None)
    @staticmethod
    def dimensional_flow(root: 'Node') -> 'DimensionalFlow | None':
        if not isinstance(root, ActionNode):
            return None
        return DimensionalFlow.from_action_node(root)

    @sb.field(graphql_type=DimensionalMetricType | None)
    @staticmethod
    def metric_dim(
        root: 'Node',
        with_scenarios: list[str] | None = None,
        include_scenario_kinds: list[ScenarioKind] | None = None,
        historical_only: Annotated[
            bool,
            sb.argument(
                description=(
                    "Leave out forecast values and the years after the instance's last historical year, "
                    'so that the metric holds the balance and not the scenario path.'
                )
            ),
        ] = False,
    ) -> 'DimensionalMetric | None':
        # An argument node computes nothing: its output is a placeholder for the edge that says
        # what the argument is about, so a graph of it would only show a line at zero.
        if root.quantity == 'argument':
            return None
        context = root.context
        extra_scenarios: list[Scenario] = []
        for scenario_id in with_scenarios or []:
            extra_scenario = context.find_scenario(scenario_id)
            if extra_scenario is None:
                sentry_sdk.capture_message('Scenario %s not found' % scenario_id, level='error')
                continue
            extra_scenarios.append(extra_scenario)

        for kind in include_scenario_kinds or []:
            for scenario in context.scenarios.values():
                if scenario.kind == kind and scenario not in extra_scenarios:
                    extra_scenarios.append(scenario)
        if include_scenario_kinds and context.active_scenario not in extra_scenarios:
            extra_scenarios.append(context.active_scenario)

        try:
            ret = DimensionalMetric.from_node(root, extra_scenarios=extra_scenarios, historical_only=historical_only)
        except Exception as e:
            # The field answers null rather than an error, so the client never sees
            # this; without the capture it reaches Sentry only as a breadcrumb.
            sentry_sdk.capture_exception(e)
            context.log.exception('Exception while resolving metric_dim for node %s' % root.id)
            return None
        return ret

    @sb.field(graphql_type=list[Annotated['ParameterInterface', sb.lazy('params.schema')]])
    @staticmethod
    def parameters(root: 'Node') -> list[Parameter[Any]]:
        return [param for param in root.parameters.values() if param.is_visible]

    @grapple_field
    @staticmethod
    def short_description(root: 'Node') -> WagtailRichText | None:
        if root.source_snapshot is not None and root.source_snapshot.short_description is not None:
            return expand_db_html(str(root.source_snapshot.short_description))
        nc = root.db_obj
        if nc is not None and nc.short_description_i18n:
            return expand_db_html(nc.short_description_i18n)
        if root.description:
            desc = str(root.description)
            if desc:
                return markdown.render(desc)
        return None

    @sb.field(description='The authored long description (HTML). The generated explanation is in `explanation`.')
    @staticmethod
    def description(root: 'Node') -> str | None:
        if root.source_snapshot is not None:
            if root.source_snapshot.description is not None:
                return expand_db_html(str(root.source_snapshot.description))
            return None
        nc = root.db_obj
        if nc is None or not nc.description_i18n:
            return None
        return expand_db_html(nc.description_i18n)

    @sb.field(graphql_type=list[StreamFieldInterface] | None)
    @staticmethod
    def body(root: 'Node') -> StreamValue | None:
        if root.source_snapshot is not None:
            if root.source_snapshot.body is None:
                return None

            body_field = NodeConfig._meta.get_field('body')
            assert isinstance(body_field, StreamField)
            return body_field.to_python(root.source_snapshot.body)
        nc = root.db_obj
        if nc is None or not nc.body:
            return None
        return nc.body


def _goal_of(context: Context, info: gql.Info, goal_id: str | None) -> NodeGoalsEntry | None:
    if goal_id is None:
        return None
    try:
        return context.instance.get_goals(goal_id=goal_id)
    except Exception:
        raise GraphQLError('Goal not found', graphql_error_nodes(info)) from None


def _impact_pair(
    root: Node, info: gql.Info, context: Context, target_node_id: str | None, goal_id: str | None
) -> tuple[Node, Node, NodeGoalsEntry | None]:
    """Return the action, the node its impact is measured on, and the goal, for `impactMetric` and `impactDistribution`."""
    # Set when this node is an item of a `downstreamNodes` list: the path is
    # [..., 'downstreamNodes', <index>, <field>].
    list_path = info.path.prev.prev if info.path.prev is not None else None
    upstream_node = info.context.upstream_nodes.get(tuple(list_path.as_list())) if list_path is not None else None
    goal = _goal_of(context, info, goal_id)

    if target_node_id is not None:
        if target_node_id not in context.nodes:
            raise GraphQLError('Node %s not found' % target_node_id, graphql_error_nodes(info))
        return root, context.get_node(target_node_id), goal
    if upstream_node is not None:
        return upstream_node, root, goal
    if goal is not None:
        return root, goal.get_node(), goal
    outcome_nodes = context.get_outcome_nodes()
    if not len(outcome_nodes):
        raise GraphQLError('No default target node available', graphql_error_nodes(info))
    return root, outcome_nodes[0], goal


def _distribution(
    info: gql.Info,
    context: Context,
    compute: Callable[[tuple[float, ...]], summaries.DistributionSummary | None],
    quantiles: list[float] | None,
) -> DistributionType | None:
    """Return a distribution computed (or read from the cache) by ``compute``, or None in a custom scenario."""
    probabilities = tuple(quantiles) if quantiles is not None else DEFAULT_QUANTILES
    if any(not 0.0 <= p <= 1.0 for p in probabilities):
        raise GraphQLError('Quantiles must be between 0 and 1', graphql_error_nodes(info))
    if context.sample_design is None:
        raise GraphQLError(f'Monte Carlo is not enabled for instance {context.instance.id}', graphql_error_nodes(info))
    if not summaries.has_distributions(context):
        return None
    summary = compute(probabilities)
    if summary is None:
        return None
    return DistributionType(_summary=summary, _context=context)


@register_strawberry_type
@sb.type(name='Node')
class NodeType(NodeInterface, EditableEntity):  # type: ignore[override]
    is_outcome: bool

    @classmethod
    def is_type_of(cls, obj: Any, _info: gql.Info) -> bool:
        return isinstance(obj, Node) and not isinstance(obj, ActionNode)

    @sb.field(graphql_type=list[Annotated['ActionNodeType', sb.lazy('nodes.graphql.types.node')]])
    @staticmethod
    def upstream_actions(
        root: 'Node',
        only_root: bool = False,
        decision_level: DecisionLevel | None = None,
    ) -> list['Node']:
        def filter_action(n: Node) -> bool:
            if not isinstance(n, ActionNode):
                return False
            if only_root and n.parent_action is not None:
                return False
            if decision_level is not None and n.decision_level != decision_level:
                return False
            return True

        return root.get_upstream_nodes(filter_func=filter_action)


@register_strawberry_type
@sb.type(name='ActionNode')
class ActionNodeType(NodeInterface, EditableEntity):  # type: ignore[override]
    decision_level: DecisionLevel | None

    @classmethod
    def is_type_of(cls, obj: Any, _info: gql.Info) -> bool:
        return isinstance(obj, ActionNode)

    @sb.field
    @staticmethod
    def is_enabled(root: ActionNode) -> bool:
        return bool(root.is_enabled())

    @sb.field(graphql_type=Optional[Annotated['ActionNodeType', sb.lazy('nodes.graphql.types.node')]])  # noqa: UP045  # pyright: ignore[reportDeprecated]
    @staticmethod
    def parent_action(root: ActionNode) -> ActionNode | None:
        return root.parent_action

    @sb.field(graphql_type=list[Annotated['ActionNodeType', sb.lazy('nodes.graphql.types.node')]])
    @staticmethod
    def subactions(root: ActionNode) -> list[ActionNode]:
        if not isinstance(root, ParentActionNode):
            return []
        return root.subactions

    @sb.field(graphql_type=ActionGroupType | None)
    @staticmethod
    def group(root: ActionNode) -> ActionGroupType | None:
        if root.group is None:
            return None
        return action_group_type(root.group, list(root.context.instance.action_groups), context=root.context)

    @grapple_field
    @staticmethod
    def goal(root: ActionNode) -> WagtailRichText | None:
        if root.source_snapshot is not None:
            if root.source_snapshot.goal is None:
                return None
            return expand_db_html(str(root.source_snapshot.goal))
        nc = root.db_obj
        if nc is None:
            return None
        val = nc.goal_i18n
        if val:
            return expand_db_html(val)
        return None

    @sb.field(graphql_type=Optional[Annotated['NodeType', sb.lazy('nodes.graphql.types.node')]])  # noqa: UP045  # pyright: ignore[reportDeprecated]
    @staticmethod
    def indicator_node(root: ActionNode) -> 'Node | None':
        if root.source_snapshot is not None:
            indicator_uuid = root.source_snapshot.indicator_node
            if indicator_uuid is None:
                return None
            return root.context.instance.source_nodes_by_uuid.get(indicator_uuid)
        nc = root.db_obj
        if nc is None:
            return None
        if nc.indicator_node is None:
            return None
        return root.context.nodes.get(nc.indicator_node.identifier)


AnyNodeType = Annotated[ActionNodeType | NodeType, sb.union('AnyNodeType')]
