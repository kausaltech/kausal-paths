"""
Strawberry GraphQL schema for the model editor.

Provides queries and mutations for reading and editing DB-sourced
model instances (NodeConfig, NodeInputPortBinding, ActionGroup, Scenario).
"""

import ast
import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, Literal, cast
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import strawberry as sb
from django.contrib.contenttypes.models import ContentType
from django.core.exceptions import ValidationError
from django.db import transaction
from django.db.models import ProtectedError, Q
from django.utils.module_loading import import_string
from django.utils.translation import get_language
from graphql import GraphQLError
from pydantic import JsonValue, ValidationError as PydanticValidationError
from strawberry import Maybe, auto

from kausal_common.datasets.models import (
    Dataset,
    DatasetSchema,
    DatasetSchemaDimension,
    DatasetSchemaScope,
    DatasetSourceReference,
    DataSource,
    Dimension,
    DimensionCategory,
    DimensionScope,
)
from kausal_common.i18n.helpers import convert_language_code
from kausal_common.i18n.pydantic import (
    TranslatedString,
    get_default_language,
    get_modeltrans_attrs_from_str,
    get_translated_string_from_modeltrans,
)
from kausal_common.models.uuid import is_uuid
from kausal_common.ordering import InconsistentSiblingOrderError, reorder_siblings
from kausal_common.strawberry.errors import GraphQLValidationError, NotFoundError, PermissionDeniedError
from kausal_common.strawberry.helpers import get_or_error
from kausal_common.strawberry.ordering import SiblingPositionInputMixin
from kausal_common.strawberry.pydantic import StrawberryPydanticType, pydantic_input
from kausal_common.users import user_or_bust, user_or_none

from paths import gql
from paths.identifiers import LOWER_IDENTIFIER_PATTERN, identifier_or_none

from datasets.graphql.editor import DatasetEditorMutation, create_metric_row
from datasets.graphql.types import DatasetType
from datasets.materialization import refresh_dataset_materialization
from datasets.validation import InstanceDatasetValidationError
from frameworks.catalogue import dimension_scopes, schema_scopes
from frameworks.models import Framework
from frameworks.submission_schema import SubmissionMutations
from nodes import inventory_years, scenario_editing
from nodes.actions.simple import AdditiveAction
from nodes.change_ops import gql_change_operation, record_change
from nodes.constraints.validation import BindingChange, InstanceConstraintError
from nodes.defs.binding_def import EdgeBindingDef
from nodes.defs.instance_defs import ActionGroup
from nodes.defs.node_defs import ActionConfig, FormulaConfig, NodeKind, NodeSpec, PipelineConfig, SimpleConfig, TypeConfig
from nodes.defs.port_def import InputPortDef, OutputPortDef, pair_input_ports_to_outputs
from nodes.editor_access import EditorAccess, editor_access
from nodes.exceptions import NodeError
from nodes.formula import FormulaNode, spec_with_formula
from nodes.graphql.binding_storage import LocalBindingEditor
from nodes.graphql.bindings import bind_dataset, binding_editor, port_occupants
from nodes.graphql.constraint_checks import check_binding_change, edge_candidate, require_draft_graph
from nodes.graphql.editor_guard import contributor_fields
from nodes.graphql.inputs import get_input_port, get_output_port, is_maybe_set
from nodes.graphql.types.graph import DatasetPortType
from nodes.input_bindings import compact_port_positions, next_port_position
from nodes.instance_goals import GoalPoint, InstanceGoalError, build_goal, clear_node_goal, set_node_goal
from nodes.instance_graph import InstanceGraph, NodeEditContext, NodeMeta, node_class_for_spec, node_class_for_type_config
from nodes.instance_problems import DataEntryDefinitionError
from nodes.instance_serialization import InputBindingSnapshot, NodeLayoutSnapshot, NodePortSource
from nodes.models import (
    InputPortBindingReference,
    InputPortBindingSet,
    InstanceConfig,
    NodeConfig,
    NodeInputPortBinding,
    NodeLayout,
    NodeLayoutSource,
    PreferredInstanceSource,
)
from nodes.node import Node
from nodes.node_layouts import InheritedNodeLayout, clear_inherited_node_layouts, set_inherited_node_layouts
from nodes.parameter_values import set_scenario_parameter
from nodes.scenario import Scenario, ScenarioKind
from nodes.template_graph import replace_input_port_bindings, upgrade_template_instance
from nodes.units import unit_registry
from nodes.value_validation import InstanceValueValidationError
from params.param import BoolParameter, NumberParameter, StringParameter

from .types.constraints import ConstraintConflictType, ConstraintViolationsType, conflicts_for_node
from .types.dimension import DimensionType
from .types.graph import ActionGroupType, NodeEdgeType, action_group_type
from .types.instance import InstanceType
from .types.layout import NodeLayoutType, UpdateNodeLayoutsResult
from .types.node import AnyNodeType, NodeInterface
from .types.problems import DataEntryDefinitionProblemsType, DatasetValidationViolationsType, NodeValueValidationViolationsType
from .types.scenario import ScenarioType
from .types.spec import InputPortType, OutputPortType
from .types.transformations import EdgeTransformationInput, edge_transformations_from_input

if TYPE_CHECKING:
    from collections.abc import Sequence

    from kausal_common.i18n.pydantic import I18nString
    from kausal_common.models.ordered import OrderedModel

    from datasets.graphql.editor import CreateDatasetMetricInput
    from datasets.graphql.types import DataSourceType
    from nodes.defs.transform_def import PortTransformOp
    from nodes.graphql.action_hooks import ActionHookInput
    from nodes.graphql.action_wizard import CreateActionOnNodesInput, CreateActionOnNodesResult
    from nodes.graphql.bindings import BindDatasetInput, PortBindingEditorMutation
    from nodes.graphql.create_action import CreateActionInput, CreateActionResult
    from nodes.graphql.template_bindings import InputPortBindingInput
    from users.models import User


def _require_user(info: gql.Info) -> User:
    """Return the authenticated user, or raise the mutation-level permission error."""
    try:
        return user_or_bust(info.context.user)
    except ValueError as exc:
        raise PermissionDeniedError(info, 'Permission denied') from exc


def _instance_ct(ic: InstanceConfig) -> ContentType:
    """Return the ContentType used in scope generic FKs pointing at this instance."""
    return ContentType.objects.get_for_model(type(ic))


def _find_instance_config(instance_id: sb.ID) -> InstanceConfig:
    qs = InstanceConfig.objects.qs.by_all_identifiers(str(instance_id))
    try:
        return qs.defer(None).get()
    except InstanceConfig.DoesNotExist:
        raise GraphQLError(f'Instance "{instance_id}" not found') from None


def _get_instance_config(info: gql.Info, instance_id: sb.ID) -> InstanceConfig:
    ic = _find_instance_config(instance_id)
    ic.ensure_gql_action_allowed(info, 'change')
    return ic


def _resolve_model_instance(info: gql.Info, ic: InstanceConfig, *, refresh: bool = False) -> InstanceType:
    if refresh:
        info.context.invalidate_runtime_instance(ic, source=PreferredInstanceSource.DRAFT)
    return InstanceType.from_model(ic, source=PreferredInstanceSource.DRAFT)


def _resolve_runtime_node(info: gql.Info, ic: InstanceConfig, node_id: int) -> Node:
    try:
        nc = NodeConfig.objects.select_related('instance').get(pk=node_id)
    except NodeConfig.DoesNotExist:
        raise GraphQLError('Node not found') from None

    instance = info.context.require_instance(
        nc.instance,
        source=PreferredInstanceSource.DRAFT,
        refresh=True,
    )
    node = instance.context.nodes.get(nc.identifier)
    if node is None:
        raise GraphQLError(f'Node "{node_id}" not found in runtime instance "{ic.identifier}"')
    return node


def _parse_port_id(info: gql.Info, raw_port_id: str, *, field_name: str) -> UUID:
    try:
        return UUID(raw_port_id)
    except ValueError as exc:
        raise GraphQLValidationError(info, f'"{field_name}" must be a UUID, got "{raw_port_id}"') from exc


def _node_class_for(nc: NodeConfig) -> type[Node]:
    assert nc.spec is not None
    return node_class_for_spec(nc.spec)


def _is_additive_action_class(node_class: type[Node]) -> bool:
    return issubclass(node_class, AdditiveAction)


def _paired_action_input_ports(
    node_class: type[Node],
    input_ports: list[InputPortDef],
    output_ports: list[OutputPortDef],
) -> list[InputPortDef]:
    paired = [declaration for declaration in node_class.input_port_declarations if declaration.paired_output]
    if not paired:
        return input_ports
    if len(paired) != 1:
        raise ValueError('Cannot choose between multiple input roles with paired outputs')

    declaration = paired[0]
    candidates = [port for port in input_ports if port.role in (None, declaration.role)]
    other_inputs = [port for port in input_ports if port.role not in (None, declaration.role)]
    return [
        *pair_input_ports_to_outputs(
            candidates, output_ports, role=declaration.role, keep_unpaired=False, default_multi=declaration.multi
        ),
        *other_inputs,
    ]


def _unique_port_identifier(existing: set[str], base: str) -> str:
    if base not in existing:
        return base
    index = 2
    while f'{base}{index}' in existing:
        index += 1
    return f'{base}{index}'


def _default_input_ports(type_config: TypeConfig) -> list[InputPortDef]:
    """Instantiate every class-declared input role at its default count for a new node."""
    node_class = node_class_for_type_config(type_config)
    ports: list[InputPortDef] = []
    identifiers: set[str] = set()
    for declaration in node_class.input_port_declarations:
        for _ in range(declaration.effective_default_count):
            identifier = _unique_port_identifier(identifiers, str(declaration.instance_identifier))
            identifiers.add(identifier)
            ports.append(
                InputPortDef(
                    id=uuid4(),
                    identifier=identifier,
                    role=declaration.role,
                    multi=declaration.multi,
                ),
            )
    return ports


def _plan_declared_input_port(to_node: NodeConfig) -> InputPortDef | None:
    """
    Instantiate a class-declared input role for a new connection, if one is available.

    Declarations are considered in class order: a ``repeatable`` role can
    always take another instance, and a missing non-repeatable role can take
    its first — except roles whose ``default_count`` is zero (``impute``),
    which exist only for explicit authoring, never for a plain connect.
    """
    declarations = _node_class_for(to_node).input_port_declarations
    if not declarations:
        return None
    assert to_node.spec is not None
    ports = to_node.spec.input_ports
    identifiers = {str(port.identifier) for port in ports if port.identifier}
    roles_present = {str(port.role) for port in ports if port.role}
    for declaration in declarations:
        if declaration.effective_default_count == 0 and declaration.min_count == 0:
            continue
        if not declaration.repeatable and str(declaration.role) in roles_present:
            continue
        # The declaration's label is presentation fallback, not authored data:
        # an instantiated port stores no label until a user gives it one.
        return InputPortDef(
            id=uuid4(),
            identifier=_unique_port_identifier(identifiers, str(declaration.instance_identifier)),
            role=declaration.role,
            multi=declaration.multi,
        )
    return None


def _select_existing_target_port(
    to_node: NodeConfig, source_port: OutputPortDef, occupied_port_ids: set[UUID] | None = None
) -> UUID | None:
    """Pick an existing input port with capacity for a new connection, if any fits."""
    assert to_node.spec is not None
    input_ports = to_node.spec.input_ports

    def has_capacity(port: InputPortDef) -> bool:
        if port.multi:
            return True
        if occupied_port_ids is not None:
            return port.id not in occupied_port_ids
        return not NodeInputPortBinding.objects.filter(node=to_node, port_id=port.id).exists()

    # Preserve single-port convenience: if the target has exactly one input
    # port with capacity, use it even when quantity/unit look incompatible.
    # An occupied sole port falls through to role planning instead, so e.g.
    # a one-factor multiplicative node can still grow a second factor.
    if len(input_ports) == 1 and has_capacity(input_ports[0]):
        return input_ports[0].id

    # Otherwise require a quantity/unit match alongside capacity.
    for port in input_ports:
        if source_port.quantity is not None and port.quantity is not None and port.quantity != source_port.quantity:
            continue
        if port.unit is not None and source_port.unit.dimensionality != port.unit.dimensionality:
            continue
        if has_capacity(port):
            return port.id
    return None


def _plan_target_port(
    info: gql.Info,
    to_node: NodeConfig,
    to_port: UUID | None,
    source_port: OutputPortDef,
    occupied_port_ids: set[UUID] | None = None,
) -> tuple[UUID, InputPortDef | None]:
    """
    Resolve the target input port, planning a new one on demand.

    If ``to_port`` is null, reuse a matching unbound/multi port or plan a new
    input port — from the node class's role declarations when it has any,
    otherwise mirroring ``source_port``. A planned port is not written here:
    the caller validates the whole change first and persists the port only
    when the connection is accepted.
    """
    if to_port is not None:
        if get_input_port(to_node, to_port) is not None:
            return to_port, None
        raise GraphQLValidationError(info, f'Input port "{to_port}" does not exist on node "{to_node.identifier}"')

    existing = _select_existing_target_port(to_node, source_port, occupied_port_ids)
    if existing is not None:
        return existing, None

    planned = _plan_declared_input_port(to_node)
    if _is_additive_action_class(_node_class_for(to_node)):
        raise GraphQLValidationError(
            info,
            f'Add an output port to node "{to_node.identifier}" before connecting another impact metric',
        )
    if planned is None:
        # No declared role available: plan a port mirroring the source port,
        # so declaration-less classes (formula, pipeline, legacy) keep
        # accepting connections alongside their existing bindings.
        planned = InputPortDef(
            id=uuid4(),
            label=source_port.label,
            quantity=source_port.quantity,
            unit=source_port.unit,
            multi=False,
            required_dimensions=list(source_port.dimensions or []),
        )
    return planned.id, planned


def _append_input_port(to_node: NodeConfig, port: InputPortDef) -> None:
    """Persist a planned input port, recorded as a ``node.update`` entry so undo can strip it."""
    assert to_node.spec is not None
    before = to_node.serializable_data()
    to_node.spec.input_ports = [*to_node.spec.input_ports, port]
    NodeConfig.objects.filter(pk=to_node.pk).update(spec=to_node.spec)
    to_node.refresh_from_db()
    record_change(to_node, action='node.update', before=before, after=to_node.serializable_data())


def _resolve_source_port(info: gql.Info, from_node: NodeConfig | NodeMeta, from_port: UUID | None) -> UUID:
    assert from_node.spec is not None
    output_ports = from_node.spec.output_ports
    if from_port is None:
        if len(output_ports) == 1:
            return output_ports[0].id
        raise GraphQLValidationError(
            info,
            f'Node "{from_node.identifier}" has {len(output_ports)} output ports; `fromRef.portId` must name one',
        )
    if get_output_port(from_node, from_port) is not None:
        return from_port
    raise GraphQLValidationError(
        info,
        f'Output port "{from_port}" does not exist on node "{from_node.identifier}"',
    )


def _resolve_edge_transformations(
    info: gql.Info,
    raw: list[EdgeTransformationInput] | None,
) -> list[PortTransformOp]:
    """Convert the one-of EdgeTransformationInput list into pydantic objects, in the current vocabulary."""
    if not raw:
        return []
    try:
        return edge_transformations_from_input(raw)
    except ValueError as e:
        raise GraphQLValidationError(info, str(e)) from None


def _check_target_port_capacity(info: gql.Info, to_node: NodeConfig, to_port: UUID) -> None:
    """
    Reject a non-``multi`` target port that already holds a binding.

    Occupancy is structural capacity, not shape: it stays a hard error while
    every shape/unit/quantity question belongs to the constraint solver.
    """
    target_port = get_input_port(to_node, to_port)
    if target_port is None:
        raise GraphQLValidationError(info, f'Input port "{to_port}" does not exist on node "{to_node.identifier}"')
    if target_port.multi:
        return
    if NodeInputPortBinding.objects.filter(node=to_node, port_id=to_port).exists():
        raise GraphQLValidationError(
            info,
            f'Input port "{to_port}" on node "{to_node.identifier}" already has a binding and does not allow multiple inputs',
        )


@pydantic_input(model=FormulaConfig)
class FormulaConfigInput(StrawberryPydanticType[FormulaConfig]):
    formula: str


@pydantic_input(model=SimpleConfig)
class SimpleConfigInput(StrawberryPydanticType[SimpleConfig]):
    node_class: str


@pydantic_input(model=ActionConfig)
class ActionConfigInput(StrawberryPydanticType[ActionConfig]):
    formula: auto
    node_class: str
    decision_level: auto
    group: auto
    parent: auto
    no_effect_value: auto


@sb.input
class InputPortInput:
    id: UUID | None = None
    identifier: str | None = None
    label: str | None = sb.field(
        default=None,
        description=(
            'Written into the active request locale; translations in other languages are preserved '
            'when `id` names an existing port.'
        ),
    )
    role: str | None = sb.field(
        default=None,
        description=(
            "Semantic role from the node class's input port declarations. "
            'Null keeps the existing role when `id` names an existing port.'
        ),
    )
    quantity: str | None = None
    unit: str | None = None
    multi: bool = False
    is_editable: bool | None = sb.field(
        default=None,
        description='Null keeps the existing value when `id` names an existing port; defaults to true for new ports.',
    )
    required_dimensions: list[str] | None = None


@sb.input
class OutputPortInput:
    id: UUID | None = None
    identifier: str | None = None
    label: str | None = sb.field(
        default=None,
        description=(
            'Written into the active request locale; translations in other languages are preserved '
            'when `id` names an existing port.'
        ),
    )
    role: str | None = sb.field(
        default=None,
        description=(
            "Semantic role from the node class's output port declarations. "
            'Null keeps the existing role when `id` names an existing port.'
        ),
    )
    quantity: str | None = None
    unit: str
    column_id: str | None = None
    is_editable: bool | None = sb.field(
        default=None,
        description='Null keeps the existing value when `id` names an existing port; defaults to true for new ports.',
    )
    dimensions: list[str] | None = sb.field(
        default=None,
        description='Asserted exact dimensions; null infers them from the inputs, an empty list asserts a scalar.',
    )


@sb.input
class OutputMetricInput:
    id: str
    label: str | None = None
    quantity: str | None = None
    unit: str
    column_id: str | None = None
    port_id: UUID | None = None


@sb.input(description='Partial update of one input port. Unset fields are left untouched.')
class UpdateInputPortInput:
    identifier: Maybe[str]
    label: Maybe[str] = sb.field(
        default=None,
        description='Written into the active request locale; translations in other languages are preserved.',
    )
    role: Maybe[str]
    quantity: Maybe[str]
    unit: Maybe[str]
    multi: Maybe[bool]
    is_editable: Maybe[bool]
    required_dimensions: Maybe[list[str]]


@sb.input(description='Partial update of one output port. Unset fields are left untouched.')
class UpdateOutputPortInput:
    identifier: Maybe[str]
    label: Maybe[str] = sb.field(
        default=None,
        description='Written into the active request locale; translations in other languages are preserved.',
    )
    role: Maybe[str]
    quantity: Maybe[str]
    unit: Maybe[str]
    column_id: Maybe[str]
    is_editable: Maybe[bool]
    dimensions: Maybe[list[str]] = sb.field(
        default=None,
        description='Asserted exact dimensions; null infers them from the inputs, an empty list asserts a scalar.',
    )


@sb.type(description='Result of an in-place port update.')
class UpdateInputPortResult:
    port: InputPortType
    conflicts: list[ConstraintConflictType] = sb.field(
        description='All structural constraint conflicts still touching this node after the update.',
    )


@sb.type(description='Result of an in-place port update.')
class UpdateOutputPortResult:
    port: OutputPortType
    conflicts: list[ConstraintConflictType] = sb.field(
        description='All structural constraint conflicts still touching this node after the update.',
    )


@pydantic_input(model=PipelineConfig)
class PipelineConfigInput(StrawberryPydanticType[PipelineConfig]):
    operations: sb.scalars.JSON = sb.field(description='The steps, in their stored form.')
    output_ref: sb.auto
    description: sb.auto


@sb.input(one_of=True)
class NodeConfigInput:
    formula: Maybe[FormulaConfigInput]
    simple: Maybe[SimpleConfigInput]
    action: Maybe[ActionConfigInput]
    pipeline: Maybe[PipelineConfigInput]


type AnyTypeConfig = FormulaConfigInput | SimpleConfigInput | ActionConfigInput | PipelineConfigInput


@sb.input(name='CreateNodeInput')
class CreateNodeInput:
    identifier: sb.ID
    name: str = ''
    kind: NodeKind = NodeKind.FORMULA
    color: str | None = None
    order: int | None = None
    is_visible: bool = True
    is_outcome: bool = False
    short_name: str | None = None
    short_description: str | None = None
    description: str | None = None
    node_group: sb.ID | None = None
    allow_nulls: bool = False
    minimum_year: int | None = None
    input_ports: list[InputPortInput] | None = None
    output_ports: list[OutputPortInput] | None = None
    output_metrics: list[OutputMetricInput] | None = None
    input_dimensions: list[str] | None = None
    params: sb.scalars.JSON | None = None
    tags: list[str] | None = None
    i18n: sb.scalars.JSON | None = None

    config: NodeConfigInput


@sb.input
class UpdateNodeInput:
    name: Maybe[str]
    kind: Maybe[NodeKind]
    color: Maybe[str]
    order: Maybe[int]
    is_visible: Maybe[bool]
    is_outcome: Maybe[bool]
    short_name: Maybe[str]
    short_description: Maybe[str]
    description: Maybe[str]
    node_group: Maybe[sb.ID]
    allow_nulls: Maybe[bool]
    minimum_year: Maybe[int]
    input_ports: Maybe[list[InputPortInput]]
    output_ports: Maybe[list[OutputPortInput]]
    output_metrics: Maybe[list[OutputMetricInput]]
    input_dimensions: Maybe[list[str]]
    params: Maybe[sb.scalars.JSON]
    tags: Maybe[list[str]]
    i18n: Maybe[sb.scalars.JSON]
    config: Maybe[NodeConfigInput]


@sb.input(description='One year of a goal.')
class GoalValueInput:
    year: int
    value: float = sb.field(
        description=(
            "An amount in the node's unit; or, with a reference year, the change relative to that year's value: "
            '-0.65 is a reduction of 65 %.'
        )
    )


@sb.input(description="An instance's goal for an outcome node.")
class InstanceGoalInput:
    values: list[GoalValueInput] = sb.field(description='One or more years after the last inventory year.')
    reference_year: int | None = sb.field(
        default=None,
        description=(
            "If given, the values are changes relative to the node's value in this year, which has to be an "
            'inventory year of the instance. Omitted: the values are amounts.'
        ),
    )
    label: str | None = None


def _goal_node_uuid(info: gql.Info, graph: InstanceGraph, node_id: sb.ID) -> UUID:
    """Resolve a node of the draft, the instance's own or inherited, from its uuid or identifier."""
    raw = str(node_id)
    node = graph.node_by_id.get(UUID(raw)) if is_uuid(raw) else next((n for n in graph.nodes if n.identifier == raw), None)
    if node is None:
        raise NotFoundError(info, f'Node "{node_id}" not found')
    return node.id


@sb.input
class UpdateNodeLayoutInput:
    node_id: sb.ID
    x: float
    y: float
    source: NodeLayoutSource = NodeLayoutSource.USER


@sb.input
class NodePortRefInput:
    node_uuid: UUID
    port_id: UUID | None = sb.field(
        default=None,
        description=(
            "Omit to let the server choose. On the source side that is the node's only output port; "
            'on the target side a free matching port is reused, or a new one is instantiated from the '
            "node class's port declarations."
        ),
    )


def _require_identifier(info: gql.Info, value: str, kind: str) -> str:
    """
    Reject an identifier the runtime model would not accept.

    The ORM fields validate only on `full_clean()`, which these mutations do not call, and their
    pattern allows hyphens; the runtime (`paths.identifiers.Identifier`) does not. An identifier
    with a capital, an umlaut or a hyphen therefore saved fine and then broke the whole model on
    the next load, with no way back except the database. Checking here keeps it out.
    """
    if not re.fullmatch(LOWER_IDENTIFIER_PATTERN, value):
        raise GraphQLValidationError(
            info,
            f'Invalid {kind} identifier "{value}": use only lowercase letters a-z, digits and '
            'underscores (no capitals, umlauts, spaces or hyphens), e.g. "district_heating".',
        )
    return value


@sb.input
class CreateEdgeInput:
    instance_id: sb.ID
    from_ref: NodePortRefInput
    port_ref: NodePortRefInput
    transformations: list[EdgeTransformationInput] | None = None
    replace: bool = sb.field(
        default=False,
        description=(
            'Atomically displace whatever occupies the target port — an edge or a dataset binding — '
            'instead of rejecting the edge. Validation runs first, so a rejected edge leaves the old '
            'binding untouched. Requires an explicit `portRef.portId` (an auto-selected port is never '
            'occupied) and is not valid for `multi` ports.'
        ),
    )


def _resolve_create_edge_nodes(ic: InstanceConfig, input: CreateEdgeInput) -> tuple[NodeConfig, NodeConfig]:
    try:
        from_node = NodeConfig.objects.get(instance=ic, uuid=input.from_ref.node_uuid)
        to_node = NodeConfig.objects.get(instance=ic, uuid=input.port_ref.node_uuid)
    except NodeConfig.DoesNotExist:
        raise GraphQLError('Source or target node not found') from None
    return from_node, to_node


@sb.input(
    description=(
        'A scenario is created from a name. It gets no identifier, unless it takes a role, and is '
        'known by its UUID. Its parameter values are set with `setInstanceParameter`.'
    ),
)
class CreateScenarioInput:
    name: str
    id: UUID | None = sb.field(default=None, description='Optional UUID for the new scenario.')
    description: str | None = None
    kind: ScenarioKind | None = sb.field(
        default=None,
        description='The role the scenario takes: BASELINE or PROGRESS_TRACKING, when the instance has none yet.',
    )
    all_actions_enabled: bool | None = sb.field(
        default=None,
        description=(
            'Whether an action the scenario does not name is enabled. '
            'Defaults to the value of the scenario copied from, or else to false.'
        ),
    )
    is_selectable: bool = True
    copy_from: UUID | None = sb.field(
        default=None,
        description=(
            'A scenario whose parameter values the new one starts with. They are copied once: '
            'the new scenario does not follow later changes to it.'
        ),
    )


@sb.input
class UpdateScenarioInput:
    name: Maybe[str]
    description: Maybe[str | None]
    all_actions_enabled: Maybe[bool]
    is_selectable: Maybe[bool]


@sb.input
class ActionGroupPositionInput:
    previous_sibling: Maybe[UUID]
    next_sibling: Maybe[UUID]


@sb.input
class CreateActionGroupInput(ActionGroupPositionInput):
    identifier: str
    name: str
    id: UUID | None = sb.field(default=None, description='Optional UUID for the new action group.')
    color: str | None = None


@sb.input
class UpdateActionGroupInput(ActionGroupPositionInput):
    identifier: Maybe[str]
    name: Maybe[str]
    color: Maybe[str | None]


@sb.input
class CreateDimensionCategoryInput(SiblingPositionInputMixin):
    dimension_id: UUID
    label: str
    id: Maybe[UUID]
    identifier: Maybe[str]


@sb.input
class UpdateDimensionCategoryInput(SiblingPositionInputMixin):
    category_id: UUID
    identifier: Maybe[str]
    label: Maybe[str]


@sb.input
class UpdateDimensionInput:
    dimension_id: UUID
    name: Maybe[str]


@sb.input
class DimensionCategoryItemInput:
    """A category of a dimension being created; order follows list position."""

    label: str
    identifier: Maybe[str]
    id: Maybe[UUID]


@sb.input
class CreateDimensionInput:
    identifier: str
    name: str
    id: UUID | None = sb.field(default=None, description='Optional UUID for the new dimension.')
    categories: list[DimensionCategoryItemInput] = sb.field(default_factory=list)


@sb.input
class CreateDatasetInput:
    name: str
    schema_id: UUID | None = None
    metrics: list[Annotated['CreateDatasetMetricInput', sb.lazy('datasets.graphql.editor')]] = sb.field(
        description='Metrics for a new schema. Omit when using schemaId.',
        default_factory=list,
    )
    identifier: str | None = sb.field(
        default=None,
        description='Optional identifier, unique within the instance.',
    )
    id: UUID | None = sb.field(default=None, description='Optional UUID for the new dataset.')
    dimensions: list[UUID] = sb.field(
        default_factory=list,
        description='UUIDs of instance dimensions the data points are categorized by, in column order.',
    )


def _select_dataset_schema(info: gql.Info, ic: InstanceConfig, input: CreateDatasetInput) -> DatasetSchema | None:
    selected_schema = None
    if input.schema_id is not None:
        selected_schema = DatasetSchema.objects.filter(
            pk__in=schema_scopes(ic).values('schema_id'),
            uuid=input.schema_id,
        ).first()
        if selected_schema is None:
            raise NotFoundError(info, 'Schema is not available to this instance')
        if input.metrics or input.dimensions:
            raise GraphQLValidationError(info, 'An existing schema already defines metrics and dimensions')
        if Dataset.objects.filter(schema=selected_schema, scope_content_type=_instance_ct(ic), scope_id=ic.pk).exists():
            raise GraphQLValidationError(info, 'A dataset for this schema already exists in this instance')
    elif not input.metrics:
        raise GraphQLValidationError(info, 'At least one metric is required')
    return selected_schema


@sb.input
class UpdateDatasetInput:
    dataset_id: UUID
    name: Maybe[str]
    identifier: Maybe[str | None]


@sb.input
class CreateDataSourceInput:
    name: str
    edition: str | None = None
    authority: str | None = None
    description: str | None = None
    url: str | None = None


@sb.input
class UpdateDataSourceInput:
    name: Maybe[str]
    edition: Maybe[str | None]
    authority: Maybe[str | None]
    description: Maybe[str | None]
    url: Maybe[str | None]


@sb.type(name='ModelNodePayload')
class NodePayload:
    ok: bool
    node: NodeInterface | None = sb.field(graphql_type=Annotated['NodeInterface', sb.lazy('nodes.graphql.types.node')])


@sb.type(name='ModelEdgePayload')
class EdgePayload:
    ok: bool
    edge: NodeEdgeType | None = None


@sb.type(name='ModelDeletePayload')
class DeletePayload:
    ok: bool


@sb.type
class ModelEditorQuery:
    @sb.field(description='Fetch a complete model instance with all nodes, edges, and scenarios')
    @staticmethod
    def model_instance(info: gql.Info, instance_id: sb.ID) -> InstanceType:
        ic = _get_instance_config(info, instance_id)
        return _resolve_model_instance(info, ic, refresh=True)


def _action_group_snapshot(group: ActionGroup) -> dict[str, Any]:
    return group.model_dump(mode='json')


def _normalize_action_group_order(groups: list[ActionGroup]) -> list[ActionGroup]:
    return [group.model_copy(update={'order': index}) for index, group in enumerate(groups)]


@dataclass(frozen=True)
class _ActionGroupOrderHint:
    uuid: UUID
    previous_sibling: UUID | None
    next_sibling: UUID | None


def _position_action_group(
    info: gql.Info,
    groups: list[ActionGroup],
    group_uuid: UUID,
    position: ActionGroupPositionInput,
) -> list[ActionGroup]:
    previous_uuid = position.previous_sibling.value if is_maybe_set(position.previous_sibling) else None
    next_uuid = position.next_sibling.value if is_maybe_set(position.next_sibling) else None
    hint = _ActionGroupOrderHint(
        uuid=group_uuid,
        previous_sibling=previous_uuid,
        next_sibling=next_uuid,
    )
    try:
        ordered = reorder_siblings(groups, hinted=[hint])
    except InconsistentSiblingOrderError as exc:
        raise GraphQLValidationError(info, 'previousSibling and nextSibling do not describe one gap') from exc
    except ValueError as exc:
        raise GraphQLValidationError(info, str(exc)) from exc
    return _normalize_action_group_order(ordered)


def _active_request_language(default_language: str) -> str:
    """
    Return the language a translated write goes into, as an ISO code.

    The active locale is read from the i18n ContextVar — the request-locale
    contract established by ``ActivateInstanceContextExtension`` — with
    Django's ``get_language()`` as the fallback for callers outside a
    GraphQL request.
    """
    return convert_language_code(get_default_language() or get_language() or default_language, 'iso')


def _merged_i18n_string(current: I18nString | None, value: str, default_language: str) -> TranslatedString:
    """
    Write ``value`` into the active request locale's slot of ``current``.

    GraphQL inputs carry one string per translated field, so a write can only
    mean "set the active locale's translation"; the other languages' values
    are preserved. A ``current`` that predates translation (a plain string) is
    kept as the default language's value. The active locale comes from
    ``_active_request_language``.
    """
    active_language = _active_request_language(default_language)
    if isinstance(current, TranslatedString):
        return current.with_translation(active_language, value)
    translations: dict[str, str] = {}
    if current is not None:
        translations[default_language] = str(current)
    translations[active_language] = value
    return TranslatedString(default_language=default_language, **translations)


def _translated_action_group_name(group: ActionGroup, value: str, default_language: str) -> TranslatedString:
    return _merged_i18n_string(group.name, value, default_language)


def _persist_action_groups(ic: InstanceConfig, groups: list[ActionGroup]) -> None:
    spec = ic.ensure_spec().model_copy(update={'action_groups': groups})
    InstanceConfig.objects.filter(pk=ic.pk).update(spec=spec)
    ic.spec = spec


def _invalidate_action_group_runtime(info: gql.Info, ic: InstanceConfig) -> None:
    info.context.invalidate_runtime_instance(ic, source=PreferredInstanceSource.DRAFT)


def _scenario_snapshot(scenario: Scenario) -> dict[str, Any]:
    return scenario.model_dump(mode='json')


def _runtime_scenario(info: gql.Info, ic: InstanceConfig, scenario: Scenario) -> Scenario:
    """Return a stored scenario as the rebuilt draft runtime has it, which shows the draft still loads."""
    info.context.invalidate_runtime_instance(ic, source=PreferredInstanceSource.DRAFT)
    instance = info.context.require_instance(ic, source=PreferredInstanceSource.DRAFT, refresh=True)
    runtime = instance.context.find_scenario(scenario.uuid)
    if runtime is None:
        raise GraphQLError(f'Scenario "{scenario.uuid}" not found in runtime instance "{ic.identifier}"')
    return runtime


def _generated_port_id(node_identifier: str, direction: str, key: str) -> UUID:
    return uuid5(NAMESPACE_URL, f'kausal-paths:node-port:{node_identifier}:{direction}:{key}')


def _merged_port_label(
    existing: InputPortDef | OutputPortDef | None,
    label: str | None,
    default_language: str,
) -> I18nString | None:
    if label is None:
        return None
    return _merged_i18n_string(existing.label if existing is not None else None, label, default_language)


def _input_port_to_def(
    node_identifier: str,
    index: int,
    port: InputPortInput,
    existing_by_id: dict[UUID, InputPortDef],
    default_language: str,
) -> InputPortDef:
    key = port.identifier or port.label or port.quantity or str(index)
    port_id = port.id or _generated_port_id(node_identifier, 'input', key)
    existing = existing_by_id.get(port_id)
    return InputPortDef(
        id=port_id,
        identifier=port.identifier or identifier_or_none(port.label or port.quantity),
        label=_merged_port_label(existing, port.label, default_language),
        role=identifier_or_none(port.role) or (existing.role if existing is not None else None),
        quantity=port.quantity,
        unit=unit_registry.parse_units(port.unit) if port.unit is not None else None,
        multi=port.multi,
        paired_output_port_id=existing.paired_output_port_id if existing is not None else None,
        is_editable=port.is_editable if port.is_editable is not None else (existing is None or existing.is_editable),
        required_dimensions=port.required_dimensions or [],
    )


def _output_port_to_def(
    node_identifier: str,
    index: int,
    port: OutputPortInput,
    existing_by_id: dict[UUID, OutputPortDef],
    default_language: str,
) -> OutputPortDef:
    key = port.identifier or port.column_id or port.label or port.quantity or str(index)
    port_id = port.id or _generated_port_id(node_identifier, 'output', key)
    existing = existing_by_id.get(port_id)
    return OutputPortDef(
        id=port_id,
        identifier=port.identifier or identifier_or_none(port.column_id or port.label or port.quantity),
        label=_merged_port_label(existing, port.label, default_language),
        role=identifier_or_none(port.role) or (existing.role if existing is not None else None),
        quantity=port.quantity,
        unit=unit_registry.parse_units(port.unit),
        column_id=port.column_id,
        is_editable=port.is_editable if port.is_editable is not None else (existing is None or existing.is_editable),
        dimensions=port.dimensions,
    )


def _output_metric_to_port_def(
    node_identifier: str,
    metric: OutputMetricInput,
    existing_by_id: dict[UUID, OutputPortDef],
    default_language: str,
) -> OutputPortDef:
    column_id = metric.column_id or metric.id
    port_id = metric.port_id or _generated_port_id(node_identifier, 'output', metric.id)
    existing = existing_by_id.get(port_id)
    return OutputPortDef(
        id=port_id,
        identifier=identifier_or_none(metric.id),
        label=_merged_port_label(existing, metric.label, default_language),
        role=existing.role if existing is not None else None,
        quantity=metric.quantity,
        unit=unit_registry.parse_units(metric.unit),
        column_id=column_id,
        is_editable=existing.is_editable if existing is not None else True,
        # A metric input carries no dimensions: an existing port keeps its assertion, a new one infers.
        dimensions=existing.dimensions if existing is not None else None,
    )


def _parse_optional_unit(info: gql.Info, unit: str) -> Any:
    try:
        return unit_registry.parse_units(unit)
    except Exception as exc:
        raise GraphQLValidationError(info, f'Invalid unit {unit!r}: {exc}') from exc


def _apply_common_port_updates(
    data: dict[str, Any],
    port: InputPortDef | OutputPortDef,
    input: UpdateInputPortInput | UpdateOutputPortInput,
    default_language: str,
) -> None:
    """Apply the update fields shared by input and output ports onto ``data``."""
    if is_maybe_set(input.identifier):
        data['identifier'] = input.identifier.value
    if is_maybe_set(input.label):
        value = input.label.value
        data['label'] = _merged_i18n_string(port.label, value, default_language) if value is not None else None
    if is_maybe_set(input.role):
        data['role'] = identifier_or_none(input.role.value) if input.role.value is not None else None
    if is_maybe_set(input.quantity):
        data['quantity'] = input.quantity.value
    if is_maybe_set(input.is_editable):
        data['is_editable'] = bool(input.is_editable.value)


def _updated_input_port_def(
    info: gql.Info,
    port: InputPortDef,
    input: UpdateInputPortInput,
    default_language: str,
) -> InputPortDef:
    data: dict[str, Any] = {
        'id': port.id,
        'identifier': port.identifier,
        'label': port.label,
        'role': port.role,
        'quantity': port.quantity,
        'unit': port.unit,
        'multi': port.multi,
        'paired_output_port_id': port.paired_output_port_id,
        'is_editable': port.is_editable,
        'required_dimensions': list(port.required_dimensions),
    }
    _apply_common_port_updates(data, port, input, default_language)
    if is_maybe_set(input.unit):
        data['unit'] = _parse_optional_unit(info, input.unit.value) if input.unit.value is not None else None
    if is_maybe_set(input.multi):
        data['multi'] = bool(input.multi.value)
    if is_maybe_set(input.required_dimensions):
        data['required_dimensions'] = input.required_dimensions.value or []
    try:
        return InputPortDef(**data)
    except PydanticValidationError as exc:
        raise GraphQLValidationError(info, str(exc)) from exc


def _updated_output_port_def(
    info: gql.Info,
    port: OutputPortDef,
    input: UpdateOutputPortInput,
    default_language: str,
) -> OutputPortDef:
    data: dict[str, Any] = {
        'id': port.id,
        'identifier': port.identifier,
        'label': port.label,
        'role': port.role,
        'quantity': port.quantity,
        'unit': port.unit,
        'column_id': port.column_id,
        'is_editable': port.is_editable,
        'dimensions': list(port.dimensions) if port.dimensions is not None else None,
    }
    _apply_common_port_updates(data, port, input, default_language)
    if is_maybe_set(input.unit):
        if input.unit.value is None:
            raise GraphQLValidationError(info, 'An output port requires a unit')
        data['unit'] = _parse_optional_unit(info, input.unit.value)
    if is_maybe_set(input.column_id):
        data['column_id'] = input.column_id.value
    if is_maybe_set(input.dimensions):
        data['dimensions'] = input.dimensions.value
    try:
        return OutputPortDef(**data)
    except PydanticValidationError as exc:
        raise GraphQLValidationError(info, str(exc)) from exc


def _check_port_identifier_unique(
    info: gql.Info,
    ports: Sequence[InputPortDef | OutputPortDef],
    updated: InputPortDef | OutputPortDef,
    direction: str,
) -> None:
    if updated.identifier is None:
        return
    for port in ports:
        if port.id != updated.id and port.identifier == updated.identifier:
            raise GraphQLValidationError(info, f'Duplicate {direction} port identifier {updated.identifier!r}')


def _apply_paired_input_update(info: gql.Info, spec: NodeSpec, port: InputPortDef, updated: InputPortDef) -> None:
    """Route label/unit/quantity edits through a paired input to its canonical output."""
    editable_fields = {'label', 'unit', 'quantity'}
    if port.model_dump(exclude=editable_fields) != updated.model_dump(exclude=editable_fields):
        raise GraphQLValidationError(info, 'Only label, unit and quantity can be edited through a paired input port')
    if port.model_dump(include=editable_fields) == updated.model_dump(include=editable_fields):
        return
    output = spec.output_port_by_id.get(port.paired_output_port_id) if port.paired_output_port_id is not None else None
    if output is None:
        raise GraphQLValidationError(info, f'Input port "{port.id}" has no paired output')
    if not output.is_editable:
        raise GraphQLValidationError(info, f'Paired output port "{output.id}" is not editable')
    if updated.unit is None:
        raise GraphQLValidationError(info, 'A paired input port requires a unit')
    updated_output = output.model_copy(update={'label': updated.label, 'unit': updated.unit, 'quantity': updated.quantity})
    spec.output_ports = [updated_output if item.id == output.id else item for item in spec.output_ports]


def _node_conflicts(info: gql.Info, ic: InstanceConfig, nc: NodeConfig) -> list[ConstraintConflictType]:
    """Solve the draft graph's constraints and return the conflicts touching this node."""
    graph = info.context.require_instance_graph(ic, source=PreferredInstanceSource.DRAFT)
    result = info.context.require_constraint_solve(ic, source=PreferredInstanceSource.DRAFT)
    return conflicts_for_node(graph, result, nc.uuid)


def _type_config_for_kind(info: gql.Info, kind: NodeKind, config: NodeConfigInput) -> AnyTypeConfig:
    if kind == NodeKind.FORMULA:
        maybe_type_config = config.formula
    elif kind == NodeKind.SIMPLE:
        maybe_type_config = config.simple
    elif kind == NodeKind.ACTION:
        maybe_type_config = config.action
    elif kind == NodeKind.PIPELINE:
        maybe_type_config = config.pipeline
    else:
        raise GraphQLError(f'Invalid node kind: {kind}')

    if maybe_type_config is None or maybe_type_config is sb.UNSET:
        raise GraphQLValidationError(info, 'Invalid node type config')

    return maybe_type_config.value


def _kind_from_config(info: gql.Info, config: NodeConfigInput) -> NodeKind:
    provided = [
        kind
        for kind, maybe_type_config in (
            (NodeKind.FORMULA, config.formula),
            (NodeKind.SIMPLE, config.simple),
            (NodeKind.ACTION, config.action),
            (NodeKind.PIPELINE, config.pipeline),
        )
        if maybe_type_config is not None and maybe_type_config is not sb.UNSET
    ]
    if len(provided) != 1:
        raise GraphQLValidationError(info, 'Exactly one node type config must be provided')
    return provided[0]


def _node_class_path(node_class: str, kind: NodeKind) -> str:
    if node_class.startswith('nodes.'):
        return node_class
    if kind == NodeKind.ACTION:
        return f'nodes.actions.{node_class}'
    return f'nodes.{node_class}'


def _allowed_parameter_templates(node_class: str, kind: NodeKind) -> dict[str, Any]:
    try:
        cls = import_string(_node_class_path(node_class, kind))
    except ImportError:
        return {}
    return {p.local_id: p for p in getattr(cls, 'allowed_parameters', [])}


def _normalize_param_config(raw_param: dict[str, Any]) -> dict[str, Any]:
    param = dict(raw_param)
    if 'localId' in param and 'local_id' not in param:
        param['local_id'] = param.pop('localId')
    if 'id' in param and 'local_id' not in param:
        param['local_id'] = param.pop('id')
    for camel, snake in (
        ('isCustomized', 'is_customized'),
        ('isCustomizable', 'is_customizable'),
        ('owner', 'owner'),
        ('isVisible', 'is_visible'),
        ('minValue', 'min_value'),
        ('maxValue', 'max_value'),
    ):
        if camel in param and snake not in param:
            param[snake] = param.pop(camel)
    return param


def _raw_param_configs(info: gql.Info, raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if isinstance(raw, dict):
        return [{'local_id': key, 'value': value} for key, value in raw.items()]
    if isinstance(raw, list):
        if not all(isinstance(raw_param, dict) for raw_param in raw):
            raise GraphQLValidationError(info, 'Each parameter config must be an object')
        return cast('list[dict[str, Any]]', raw)
    raise GraphQLValidationError(info, 'params must be an object or a list')


def _infer_param_type(info: gql.Info, param_id: str, value: Any) -> str:
    if isinstance(value, bool):
        return 'bool'
    if isinstance(value, int | float):
        return 'number'
    if isinstance(value, str):
        return 'string'
    raise GraphQLValidationError(info, f'Could not infer type for parameter "{param_id}"')


def _build_custom_param(
    info: gql.Info,
    param_id: str,
    param_config: dict[str, Any],
    value: Any,
    value_provided: bool,
) -> BoolParameter | NumberParameter | StringParameter:
    if 'type' not in param_config:
        param_config['type'] = _infer_param_type(info, param_id, value)
    param_type = param_config['type']
    param_cls = {'bool': BoolParameter, 'number': NumberParameter, 'string': StringParameter}.get(param_type)
    if param_cls is None:
        raise GraphQLValidationError(info, f'Unsupported parameter type "{param_type}" for "{param_id}"')
    param = param_cls(**param_config)
    if value_provided:
        param.set(value, notify=False)
    return param


def _parse_params(info: gql.Info, raw: Any, type_config: Any, kind: NodeKind) -> list[Any]:
    node_class = getattr(type_config, 'node_class', None)
    templates = _allowed_parameter_templates(node_class, kind) if isinstance(node_class, str) else {}
    params = []
    for raw_param in _raw_param_configs(info, raw):
        param_config = _normalize_param_config(raw_param)
        param_id = param_config.get('local_id')
        if not isinstance(param_id, str):
            raise GraphQLValidationError(info, 'Each parameter config must contain id or localId')
        value_provided = 'value' in param_config
        value = param_config.pop('value', None)

        template = templates.get(param_id)
        if template is not None:
            param = template.copy(**param_config)
            if value_provided:
                param.set(value, notify=False)
            params.append(param)
            continue

        params.append(_build_custom_param(info, param_id, param_config, value, value_provided))
    return params


def _node_text_updates(input: UpdateNodeInput) -> dict[str, str | None]:
    """Collect the translatable node texts this input sets, keyed by model field."""
    texts: dict[str, str | None] = {}
    if is_maybe_set(input.name):
        texts['name'] = input.name.value
    if is_maybe_set(input.short_name):
        texts['short_name'] = input.short_name.value
    if is_maybe_set(input.short_description):
        texts['short_description'] = input.short_description.value
    if is_maybe_set(input.description):
        texts['description'] = input.description.value
        # Compatibility for clients written while description was also copied
        # into NodeSpec.description. An explicit shortDescription wins.
        if not is_maybe_set(input.short_description):
            texts['short_description'] = input.description.value
    return texts


def _apply_node_db_field_updates(nc: NodeConfig, input: UpdateNodeInput, updates: dict[str, object]) -> None:
    if is_maybe_set(input.color):
        updates['color'] = input.color.value
    if is_maybe_set(input.order):
        updates['order'] = input.order.value
    if is_maybe_set(input.is_visible):
        updates['is_visible'] = input.is_visible.value

    current_i18n = input.i18n.value if is_maybe_set(input.i18n) else nc.i18n
    i18n = dict(cast('dict[str, str]', current_i18n or {}))
    texts = _node_text_updates(input)
    primary_language = convert_language_code(nc.instance.primary_language, 'iso')
    language = _active_request_language(primary_language)
    if language == primary_language:
        # The primary language lives in the plain columns.
        updates.update(texts)
    elif texts:
        # Any other language is a modeltrans translation; the @locale directive has
        # already refused languages the instance does not support. An empty value
        # removes the translation, so the field falls back to the primary language.
        suffix = convert_language_code(language, 'modeltrans')
        for field, value in texts.items():
            key = f'{field}_{suffix}'
            if value:
                i18n[key] = value
            else:
                i18n.pop(key, None)
    if is_maybe_set(input.i18n) or (texts and language != primary_language):
        updates['i18n'] = i18n


def _apply_node_spec_field_updates(spec: NodeSpec, input: UpdateNodeInput) -> None:
    if is_maybe_set(input.is_outcome):
        spec.is_outcome = input.is_outcome.value
    if is_maybe_set(input.node_group):
        spec.node_group = input.node_group.value
    if is_maybe_set(input.allow_nulls):
        spec.allow_nulls = input.allow_nulls.value
    if is_maybe_set(input.minimum_year):
        spec.minimum_year = input.minimum_year.value
    if is_maybe_set(input.input_dimensions):
        spec.input_dimensions = input.input_dimensions.value or []
    if is_maybe_set(input.tags):
        spec.extra.tags = input.tags.value or []


def _apply_node_type_update(
    info: gql.Info,
    spec: NodeSpec,
    input: UpdateNodeInput,
) -> None:
    if is_maybe_set(input.kind) and input.kind.value != spec.kind and not is_maybe_set(input.config):
        raise GraphQLValidationError(info, 'config must be provided when changing node kind')

    if is_maybe_set(input.config):
        kind = _kind_from_config(info, input.config.value) if not is_maybe_set(input.kind) else input.kind.value
        type_config = _type_config_for_kind(info, kind, input.config.value).to_pydantic()
        # `ActionConfigInput` does not carry hooks; they are edited with `addActionHook`
        # and `deleteActionHook`, so a config update keeps them.
        if isinstance(type_config, ActionConfig) and isinstance(spec.type_config, ActionConfig):
            type_config.hooks = list(spec.type_config.hooks)
        spec.type_config = type_config


def _apply_node_port_updates(info: gql.Info, nc: NodeConfig, spec: NodeSpec, input: UpdateNodeInput) -> None:
    from nodes.instance_graph import node_class_for_spec

    node_class = node_class_for_spec(spec)
    default_language = nc.instance.primary_language
    if is_maybe_set(input.input_ports):
        existing_inputs = {port.id: port for port in spec.input_ports}
        updated_inputs = [
            _input_port_to_def(nc.identifier, index, port, existing_inputs, default_language)
            for index, port in enumerate(input.input_ports.value or [])
        ]
        if any(declaration.paired_output for declaration in node_class.input_port_declarations):
            if len(updated_inputs) != len(existing_inputs) or {port.id for port in updated_inputs} != set(existing_inputs):
                raise GraphQLValidationError(info, 'Paired input ports are generated from their output ports; edit them in place')
            for updated in updated_inputs:
                previous = existing_inputs[updated.id]
                if previous.paired_output_port_id is not None:
                    _apply_paired_input_update(info, spec, previous, updated)
        spec.input_ports = updated_inputs
    if not is_maybe_set(input.output_ports) and not is_maybe_set(input.output_metrics):
        return

    existing_outputs = {port.id: port for port in spec.output_ports}
    output_ports = [
        _output_port_to_def(nc.identifier, index, port, existing_outputs, default_language)
        for index, port in enumerate(input.output_ports.value if is_maybe_set(input.output_ports) else [])
    ]
    output_ports.extend(
        _output_metric_to_port_def(nc.identifier, metric, existing_outputs, default_language)
        for metric in (input.output_metrics.value if is_maybe_set(input.output_metrics) else [])
    )
    if not output_ports:
        raise GraphQLValidationError(info, 'At least one outputPort or outputMetric must be provided')

    if _is_additive_action_class(node_class):
        retained_output_ids = {port.id for port in output_ports}
        removed_input_ids = {
            port.id
            for port in spec.input_ports
            if port.paired_output_port_id is not None and port.paired_output_port_id not in retained_output_ids
        }
        if removed_input_ids and NodeInputPortBinding.objects.filter(node=nc, port_id__in=removed_input_ids).exists():
            raise GraphQLValidationError(
                info,
                'Disconnect bindings from an AdditiveAction output before removing it',
            )

    spec.output_ports = output_ports
    spec.input_ports = _paired_action_input_ports(node_class, spec.input_ports, output_ports)


def _apply_node_data_updates(info: gql.Info, spec: NodeSpec, input: UpdateNodeInput) -> None:
    if is_maybe_set(input.params):
        spec.params = _parse_params(info, input.params.value, spec.type_config, spec.kind)


def _apply_update_node_input(
    info: gql.Info,
    nc: NodeConfig,
    spec: NodeSpec,
    input: UpdateNodeInput,
    updates: dict[str, object],
) -> None:
    _apply_node_db_field_updates(nc, input, updates)
    _apply_node_spec_field_updates(spec, input)
    _apply_node_type_update(info, spec, input)
    _apply_node_port_updates(info, nc, spec, input)
    _apply_node_data_updates(info, spec, input)


def _formula_syntax_error(formula: str) -> str | None:
    try:
        ast.parse(formula, '<formula>', mode='eval')
    except SyntaxError as exc:
        lines = formula.split('\n')
        lineno = exc.lineno if exc.lineno and exc.lineno <= len(lines) else len(lines)
        multiline = len(lines) > 1
        # A formula that stops short ("a *") is reported at offset 0, which is no column at all.
        if not exc.offset or exc.offset > len(lines[lineno - 1]):
            position = f'the end of line {lineno}' if multiline and lineno < len(lines) else 'the end of the formula'
        else:
            position = f'line {lineno}, column {exc.offset}' if multiline else f'column {exc.offset}'
        return f'Syntax error at {position}: {exc.msg}'
    return None


def _describe_compute_failure(exc: BaseException) -> str:
    """
    Return the most specific message in an exception chain.

    Node computation wraps the real failure (``NodeComputationError('Error computing
    node') from e``), so the outermost message alone says nothing a formula author can act
    on. A ``NodeError`` deeper in the chain already names its node; anything else is
    prefixed with the outermost message so the user still sees which node failed.
    """
    innermost = exc
    while innermost.__cause__ is not None:
        innermost = innermost.__cause__
    message = str(innermost) or type(innermost).__name__
    if innermost is exc or isinstance(innermost, NodeError):
        return message
    return f'{exc}: {message}'


def _formula_compute_error(info: gql.Info, ic: InstanceConfig, node_identifier: str, formula: str) -> str | None:
    """Compute the node with ``formula`` in a fresh draft runtime, discarded afterwards; return the failure, if any."""
    instance = info.context.require_instance(
        ic,
        source=PreferredInstanceSource.DRAFT,
        tolerate_node_failures=False,
        refresh=True,
    )
    try:
        node = instance.context.nodes.get(node_identifier)
        if not isinstance(node, FormulaNode):
            return f'Node "{node_identifier}" is not a formula node in the draft runtime'
        node.try_formula(formula)
    except Exception as exc:  # any failure means the formula does not compute
        return _describe_compute_failure(exc)
    finally:
        info.context.invalidate_runtime_instance(ic, source=PreferredInstanceSource.DRAFT)
    return None


@sb.type
class NodeEditorMutation:
    instance: sb.Private[InstanceConfig]
    node: sb.Private[NodeConfig]
    graph: sb.Private[InstanceGraph]
    node_meta: sb.Private[NodeMeta]
    type Me = NodeEditorMutation

    def _current_node_meta(self, info: gql.Info) -> NodeMeta:
        """Refresh the editor snapshot if an earlier mutation advanced the draft."""
        from nodes.graphql.constraint_checks import require_draft_graph

        graph = require_draft_graph(info, self.instance)
        if graph is not self.graph:
            meta = graph.node_by_id.get(self.node.uuid)
            if meta is None:
                raise NotFoundError(info, f'Node "{self.node.identifier}" no longer exists in the draft')
            self.node = self.instance.nodes.get_queryset().with_spec().get(pk=self.node.pk)
            self.graph = graph
            self.node_meta = meta
        return self.node_meta

    @gql.mutation(description='Update this node', graphql_type=AnyNodeType)
    @staticmethod
    def update(info: gql.Info, root: sb.Parent[Me], input: UpdateNodeInput) -> Node:
        spec = root._current_node_meta(info).spec.model_copy(deep=True)
        nc = root.node
        with gql_change_operation(info, root.instance, action='node.update'):
            before = nc.serializable_data()

            updates: dict[str, object] = {}
            _apply_update_node_input(info, nc, spec, input, updates)
            nc.spec = spec
            updates['spec'] = spec
            NodeConfig.objects.filter(pk=nc.pk).update(**updates)
            # QuerySet.update() bypasses the instance; refresh so snapshot_data()
            # reflects the committed state.
            nc.refresh_from_db()
            record_change(nc, action='node.update', before=before, after=nc.serializable_data())

        return _resolve_runtime_node(info, nc.instance, nc.pk)

    @gql.mutation(
        description=(
            "Replace this formula node's formula. The node is first computed in the draft with the "
            'new formula; if that fails, nothing is saved and the error says why.'
        ),
        graphql_type=AnyNodeType,
    )
    @staticmethod
    def set_formula(
        info: gql.Info,
        root: sb.Parent[Me],
        formula: Annotated[str, sb.argument(description='The formula expression, e.g. "energy * emission_factor".')],
    ) -> Node:
        spec = root._current_node_meta(info).spec
        nc = root.node
        if not issubclass(node_class_for_spec(spec), FormulaNode):
            raise GraphQLValidationError(info, f'Node "{nc.identifier}" is not a formula node')
        resources = info.context.instance_resources
        assert resources is not None
        if not NodeMeta.can_edit(
            resources.node_edit_context(info, root.instance, PreferredInstanceSource.DRAFT),
            inherited=nc.instance_id != root.instance.pk,
            node_is_editable=nc.is_editable,
        ):
            raise GraphQLValidationError(info, f'The formula of node "{nc.identifier}" is not editable')
        formula = formula.strip()
        if not formula:
            raise GraphQLValidationError(info, 'The formula is empty')
        problem = _formula_syntax_error(formula)
        if problem is None:
            problem = _formula_compute_error(info, root.instance, nc.identifier, formula)
        if problem is not None:
            raise GraphQLValidationError(info, problem)

        new_spec = spec_with_formula(spec, formula)
        with gql_change_operation(info, root.instance, action='node.formula.update'):
            before = nc.serializable_data()
            nc.spec = new_spec
            NodeConfig.objects.filter(pk=nc.pk).update(spec=new_spec)
            nc.refresh_from_db()
            record_change(nc, action='node.formula.update', before=before, after=nc.serializable_data())

        return _resolve_runtime_node(info, nc.instance, nc.pk)

    @gql.mutation(description='Delete this node')
    @staticmethod
    def delete(info: gql.Info, root: sb.Parent[Me]) -> None:
        root._current_node_meta(info)
        nc = root.node
        with gql_change_operation(info, root.instance, action='node.delete'):
            # Log cascade-delete entries BEFORE the DB CASCADE wipes the rows,
            # while pks are still valid. After the ``nc.delete()`` call below,
            # only the IMLE rows carry the pre-state.
            affected_bindings = list(
                NodeInputPortBinding.objects.filter(Q(node=nc) | Q(source_node=nc)).select_related(
                    'node', 'source_node', 'dataset', 'metric'
                ),
            )
            for binding in affected_bindings:
                record_change(
                    binding,
                    action='node.edges.delete' if binding.source_node_id is not None else 'node.dataset_ports.delete',
                    before=binding.serializable_data(),
                    after=None,
                )

            record_change(
                nc,
                action='node.delete',
                before=nc.serializable_data(),
                after=None,
            )

            # In an instance that inherits a template, the sources selected for this node's own
            # ports are stored apart from it, and hold protected references to the node and its
            # datasets so that neither vanishes from under a selection. Deleting the node is the
            # one case where the selection goes too; one on another node that reads this node is
            # left alone, and still refuses the deletion.
            InputPortBindingSet.objects.filter(instance=root.instance, node_uuid=nc.uuid).delete()
            nc.delete()

    @gql.mutation(
        description=(
            "Let this action act on another node's output port (a hook). The node computes as before, and the "
            "action's output is added to its output in the years after the last historical year."
        ),
        graphql_type=AnyNodeType,
    )
    @staticmethod
    def add_action_hook(
        info: gql.Info, root: sb.Parent[Me], input: Annotated['ActionHookInput', sb.lazy('nodes.graphql.action_hooks')]
    ) -> Node:
        from nodes.graphql.action_hooks import add_action_hook

        add_action_hook(info, root.instance, root.node, input)
        return _resolve_runtime_node(info, root.instance, root.node.pk)

    @gql.mutation(description='Stop this action acting on a node it acts on.', graphql_type=AnyNodeType)
    @staticmethod
    def delete_action_hook(
        info: gql.Info, root: sb.Parent[Me], input: Annotated['ActionHookInput', sb.lazy('nodes.graphql.action_hooks')]
    ) -> Node:
        from nodes.graphql.action_hooks import delete_action_hook

        delete_action_hook(info, root.instance, root.node, input)
        return _resolve_runtime_node(info, root.instance, root.node.pk)

    @gql.mutation(description='Append a new input port to this node', graphql_type=InputPortType)
    @staticmethod
    def add_input_port(info: gql.Info, root: sb.Parent[Me], input: InputPortInput) -> InputPortType:
        meta = root._current_node_meta(info)
        nc = root.node
        new_port = _input_port_to_def(nc.identifier, len(meta.spec.input_ports), input, {}, root.instance.primary_language)
        if input.id is None:
            new_port = new_port.model_copy(update={'id': uuid4()})

        try:
            spec = meta.add_input_port(new_port)
        except ValueError as exc:
            raise GraphQLValidationError(info, str(exc)) from exc

        with gql_change_operation(info, root.instance, action='node.input_ports.create'):
            before = nc.serializable_data()
            nc.spec = spec
            NodeConfig.objects.filter(pk=nc.pk).update(spec=spec)
            nc.refresh_from_db()
            record_change(nc, action='node.input_ports.create', before=before, after=nc.serializable_data())

        new_port = spec.input_port_by_id[new_port.id]
        port_type = InputPortType.from_def(new_port, bindings=[], node_uuid=nc.uuid)
        port_type._mutation_editable = NodeMeta.can_edit(
            NodeEditContext(
                can_change_instance=True,
                is_draft=True,
                is_template=root.instance.is_template,
                is_superuser=info.context.user.is_superuser,
            ),
            inherited=False,
            node_is_editable=nc.is_editable,
            definition_is_editable=new_port.is_editable,
        )
        return port_type

    @gql.mutation(
        description='Bind a dataset metric to an existing input port on this node',
        graphql_type=Annotated['DatasetPortType', sb.lazy('nodes.graphql.types.graph')] | ConstraintViolationsType,
    )
    @staticmethod
    def bind_dataset(
        info: gql.Info,
        root: sb.Parent[Me],
        input: Annotated['BindDatasetInput', sb.lazy('nodes.graphql.bindings')],
    ) -> Any:
        root._current_node_meta(info)
        return bind_dataset(info, root.instance, root.node, input)

    @gql.mutation(description='Append a new output port to this node', graphql_type=OutputPortType)
    @staticmethod
    def add_output_port(info: gql.Info, root: sb.Parent[Me], input: OutputPortInput) -> OutputPortType:
        meta = root._current_node_meta(info)
        nc = root.node
        new_port = _output_port_to_def(nc.identifier, len(meta.spec.output_ports), input, {}, root.instance.primary_language)
        if input.id is None:
            new_port = new_port.model_copy(update={'id': uuid4()})

        try:
            spec = meta.add_output_port(new_port)
        except ValueError as exc:
            raise GraphQLValidationError(info, str(exc)) from exc

        with gql_change_operation(info, root.instance, action='node.output_ports.create'):
            before = nc.serializable_data()
            nc.spec = spec
            NodeConfig.objects.filter(pk=nc.pk).update(spec=spec)
            nc.refresh_from_db()
            record_change(nc, action='node.output_ports.create', before=before, after=nc.serializable_data())

        new_port = spec.output_port_by_id[new_port.id]
        port_type = OutputPortType.from_def(new_port, edges=[], node=None, node_uuid=nc.uuid)
        port_type._mutation_editable = NodeMeta.can_edit(
            NodeEditContext(
                can_change_instance=True,
                is_draft=True,
                is_template=root.instance.is_template,
                is_superuser=info.context.user.is_superuser,
            ),
            inherited=False,
            node_is_editable=nc.is_editable,
            definition_is_editable=new_port.is_editable,
        )
        return port_type

    @staticmethod
    def _port_bindings(ic: InstanceConfig, nc: NodeConfig, port_id: UUID, direction: str) -> list[Any]:
        """Project the port's current bindings the same way the node read side does."""
        annotated = ic.nodes.get_queryset().annotate_ports().get(pk=nc.pk)
        if direction == 'output':
            return [
                NodeEdgeType.from_binding(edge)
                for edge in annotated.port_edge_bindings
                if edge.from_ref.port_id == port_id and edge.from_ref.node_id == nc.identifier
            ]
        bindings: list[Any] = [
            NodeEdgeType.from_binding(edge)
            for edge in annotated.port_edge_bindings
            if edge.port_ref.port_id == port_id and edge.port_ref.node_id == nc.identifier
        ]
        bindings.extend(
            DatasetPortType.from_binding(dataset)
            for dataset in annotated.port_dataset_bindings
            if dataset.port_ref.port_id == port_id
        )
        return bindings

    @gql.mutation(
        description=(
            'Update fields of one input port in place. Unset fields are left untouched, so bindings, '
            'pairing and translations survive the edit. Paired inputs allow label, unit and quantity edits '
            'through their editable output; other protected ports refuse edits. '
            'The payload carries the structural conflicts still touching this node, so a fix '
            'can be verified from the mutation response alone.'
        ),
    )
    @staticmethod
    def update_input_port(
        info: gql.Info,
        root: sb.Parent[Me],
        port_id: sb.ID,
        input: UpdateInputPortInput,
    ) -> UpdateInputPortResult:
        spec = root._current_node_meta(info).spec.model_copy(deep=True)
        nc = root.node
        ic = root.instance
        pid = _parse_port_id(info, str(port_id), field_name='portId')
        port = spec.input_port_by_id.get(pid)
        if port is None:
            raise NotFoundError(info, f'Input port "{port_id}" not found on node "{nc.identifier}"')
        resources = info.context.instance_resources
        assert resources is not None
        if not NodeMeta.can_edit(
            resources.node_edit_context(info, root.instance, PreferredInstanceSource.DRAFT),
            inherited=nc.instance_id != root.instance.pk,
            node_is_editable=nc.is_editable,
            definition_is_editable=(
                spec.output_port_by_id[port.paired_output_port_id].is_editable
                if port.paired_output_port_id is not None
                else port.is_editable
            ),
        ):
            raise GraphQLValidationError(info, f'Input port "{port_id}" is not editable')

        new_port = _updated_input_port_def(info, port, input, ic.primary_language)
        if port.paired_output_port_id is not None:
            _apply_paired_input_update(info, spec, port, new_port)
        _check_port_identifier_unique(info, spec.input_ports, new_port, 'input')

        with gql_change_operation(info, ic, action='node.input_ports.update'):
            before = nc.serializable_data()
            spec.input_ports = [new_port if p.id == pid else p for p in spec.input_ports]
            nc.spec = spec
            NodeConfig.objects.filter(pk=nc.pk).update(spec=spec)
            nc.refresh_from_db()
            record_change(nc, action='node.input_ports.update', before=before, after=nc.serializable_data())

        port_type = InputPortType.from_def(
            new_port,
            bindings=NodeEditorMutation._port_bindings(ic, nc, pid, 'input'),
            node_uuid=nc.uuid,
        )
        port_type._mutation_editable = NodeMeta.can_edit(
            NodeEditContext(
                can_change_instance=True, is_draft=True, is_template=ic.is_template, is_superuser=info.context.user.is_superuser
            ),
            inherited=False,
            node_is_editable=nc.is_editable,
            definition_is_editable=new_port.is_editable,
        )
        return UpdateInputPortResult(port=port_type, conflicts=_node_conflicts(info, ic, nc))

    @gql.mutation(
        description=(
            'Update fields of one output port in place. Unset fields are left untouched, so edges, '
            'roles and translations survive the edit. Refused for ports marked not editable. '
            'The payload carries the structural conflicts still touching this node, so a fix '
            'can be verified from the mutation response alone.'
        ),
    )
    @staticmethod
    def update_output_port(
        info: gql.Info,
        root: sb.Parent[Me],
        port_id: sb.ID,
        input: UpdateOutputPortInput,
    ) -> UpdateOutputPortResult:
        spec = root._current_node_meta(info).spec.model_copy(deep=True)
        nc = root.node
        ic = root.instance
        pid = _parse_port_id(info, str(port_id), field_name='portId')
        port = spec.output_port_by_id.get(pid)
        if port is None:
            raise NotFoundError(info, f'Output port "{port_id}" not found on node "{nc.identifier}"')
        resources = info.context.instance_resources
        assert resources is not None
        if not NodeMeta.can_edit(
            resources.node_edit_context(info, root.instance, PreferredInstanceSource.DRAFT),
            inherited=nc.instance_id != root.instance.pk,
            node_is_editable=nc.is_editable,
            definition_is_editable=port.is_editable,
        ):
            raise GraphQLValidationError(info, f'Output port "{port_id}" is not editable')

        new_port = _updated_output_port_def(info, port, input, ic.primary_language)
        _check_port_identifier_unique(info, spec.output_ports, new_port, 'output')

        with gql_change_operation(info, ic, action='node.output_ports.update'):
            before = nc.serializable_data()
            spec.output_ports = [new_port if p.id == pid else p for p in spec.output_ports]
            spec.input_ports = _paired_action_input_ports(root.node_meta.node_class, spec.input_ports, spec.output_ports)
            nc.spec = spec
            NodeConfig.objects.filter(pk=nc.pk).update(spec=spec)
            nc.refresh_from_db()
            record_change(nc, action='node.output_ports.update', before=before, after=nc.serializable_data())

        port_type = OutputPortType.from_def(
            new_port,
            edges=NodeEditorMutation._port_bindings(ic, nc, pid, 'output'),
            node=None,
            node_uuid=nc.uuid,
        )
        port_type._mutation_editable = NodeMeta.can_edit(
            NodeEditContext(
                can_change_instance=True, is_draft=True, is_template=ic.is_template, is_superuser=info.context.user.is_superuser
            ),
            inherited=False,
            node_is_editable=nc.is_editable,
            definition_is_editable=new_port.is_editable,
        )
        return UpdateOutputPortResult(port=port_type, conflicts=_node_conflicts(info, ic, nc))


@sb.type
class InventoryYearsChange:
    year: int
    min_historical: int = sb.field(description='The first historical year after this change.')
    max_historical: int = sb.field(description='The last historical year after this change.')
    historical: list[int] = sb.field(description='The inventory years after this change.')

    @staticmethod
    def fields(year: int, years: inventory_years.InventoryYears) -> dict[str, Any]:
        return {
            'year': year,
            'min_historical': years.min_historical,
            'max_historical': years.max_historical,
            'historical': sorted(years.years),
        }


@sb.type
class AddInventoryYearResult(InventoryYearsChange):
    created_cells: int


@sb.type
class RemoveInventoryYearResult(InventoryYearsChange):
    deleted_cells: int


@sb.type(
    description=(
        'The year was not removed because its cells hold entered work. Repeat with force to delete it; '
        'the counts say what would be lost.'
    )
)
class InventoryYearNotEmpty:
    year: int
    values: int = sb.field(description='Cells with a value.')
    evidence: int = sb.field(description='Cells with an evidence kind or quality grade.')
    comments: int
    source_references: int


def create_node_config(info: gql.Info, ic: InstanceConfig, input: CreateNodeInput) -> NodeConfig:
    """Create a node from `input`, recording the change; the body of `createNode`, shared with the action wizard."""
    if not NodeConfig.gql_create_allowed(info, ic):
        raise PermissionDeniedError(info, 'Permission denied for create')
    _require_identifier(info, str(input.identifier), 'node')

    type_config = _type_config_for_kind(info, input.kind, input.config)
    node_class = node_class_for_type_config(type_config.to_pydantic())

    input_dimensions = input.input_dimensions or []
    if input.input_ports is not None and _is_additive_action_class(node_class):
        raise GraphQLValidationError(info, 'AdditiveAction input ports are generated from its output ports')
    if input.input_ports is None:
        # Instantiate the class-declared default ports (e.g. two factors
        # and an additive input for a MultiplicativeNode). An explicit
        # empty list opts out.
        input_ports = _default_input_ports(type_config.to_pydantic())
    else:
        input_ports = [
            _input_port_to_def(str(input.identifier), index, port, {}, ic.primary_language)
            for index, port in enumerate(input.input_ports)
        ]
    output_ports = [
        _output_port_to_def(str(input.identifier), index, port, {}, ic.primary_language)
        for index, port in enumerate(input.output_ports or [])
    ]
    output_ports.extend(
        _output_metric_to_port_def(str(input.identifier), metric, {}, ic.primary_language)
        for metric in input.output_metrics or []
    )
    if not output_ports:
        raise GraphQLValidationError(info, 'At least one outputPort or outputMetric must be provided')
    input_ports = _paired_action_input_ports(node_class, input_ports, output_ports)

    spec = NodeSpec(
        type_config=type_config.to_pydantic(),
        is_outcome=input.is_outcome,
        node_group=input.node_group,
        allow_nulls=input.allow_nulls,
        minimum_year=input.minimum_year,
        input_ports=input_ports,
        output_ports=output_ports,
        input_dimensions=input_dimensions,
    )
    spec.params = _parse_params(info, input.params, spec.type_config, input.kind)
    spec.extra.tags = input.tags or []

    nc = ic.nodes.filter(identifier=input.identifier).first()
    if nc is not None:
        raise GraphQLValidationError(info, 'Node with identifier %s already exists' % input.identifier)

    with gql_change_operation(info, ic, action='node.create'):
        nc = ic.nodes.create(
            identifier=input.identifier,
            name=input.name or input.identifier,
            short_name=input.short_name,
            short_description=input.short_description if input.short_description is not None else input.description,
            color=input.color or '',
            order=input.order,
            is_visible=input.is_visible,
            description=input.description,
            i18n=input.i18n or {},
            spec=spec,
        )
        record_change(nc, action='node.create', before=None, after=nc.serializable_data())

    return nc


def create_edge_binding(
    info: gql.Info, input: CreateEdgeInput, *, new_port: InputPortDef | None = None
) -> NodeEdgeType | ConstraintViolationsType:
    """
    Create an edge from `input`, after the constraint check; the body of `createEdge`.

    `new_port`, when given, is an input port to add to the target and connect to, in place
    of the port `_plan_target_port` would choose. The action wizard uses it to name the
    port its effect must land on.
    """
    ic = _get_instance_config(info, input.instance_id)
    if ic.config_source != 'database':
        raise GraphQLError('Cannot edit YAML-sourced instances')

    if ic.template_revision_id is not None:
        return InstanceEditorMutation._create_effective_edge(info, ic, input, new_port=new_port)

    from_node, to_node = _resolve_create_edge_nodes(ic, input)
    to_node.ensure_gql_action_allowed(info, 'change')
    LocalBindingEditor.require_node(info, ic, to_node)

    requested_to_port = input.port_ref.port_id
    from_port = _resolve_source_port(info, from_node, input.from_ref.port_id)
    source_port = get_output_port(from_node, from_port)
    assert source_port is not None  # _resolve_source_port validated it

    if new_port is not None:
        to_port, planned_port = new_port.id, new_port
    else:
        to_port, planned_port = _plan_target_port(info, to_node, requested_to_port, source_port)

    displaced: list[NodeInputPortBinding] = []
    if input.replace:
        if requested_to_port is None:
            raise GraphQLValidationError(
                info,
                '`replace` requires an explicit `portRef.portId`: an auto-selected or auto-created port is never occupied',
            )
        displaced = port_occupants(info, to_node, to_port)
    elif planned_port is None:
        _check_target_port_capacity(info, to_node, to_port)

    transformations = _resolve_edge_transformations(info, input.transformations)

    graph = require_draft_graph(info, ic)
    candidate = edge_candidate(
        graph,
        from_node=from_node,
        from_port=from_port,
        to_node=to_node,
        to_port=to_port,
        transformations=transformations,
    )
    change = BindingChange(
        add_bindings=(candidate,),
        remove_binding_ids=frozenset(binding.uuid for binding in displaced),
        add_input_ports=((to_node.uuid, planned_port),) if planned_port is not None else (),
    )
    violations = check_binding_change(info, ic, change)
    if violations is not None:
        # Validation failed before any write: a rejected edge leaves the
        # graph — including a would-be displaced binding — untouched.
        return violations

    action = 'edge.replace' if displaced else 'edge.create'
    with gql_change_operation(info, ic, action=action):
        # A planned port is persisted inside the change_operation so the
        # resulting ``node.update`` entry groups with this edge.create.
        if planned_port is not None:
            _append_input_port(to_node, planned_port)
        for binding in displaced:
            delete_action = 'edge.delete' if binding.source_node_id is not None else 'node.dataset_binding.delete'
            record_change(binding, action=delete_action, before=binding.serializable_data(), after=None)
            binding.delete()
        edge = NodeInputPortBinding.objects.create(
            instance=ic,
            node=to_node,
            port_id=to_port,
            position=next_port_position(to_node, to_port),
            source_node=from_node,
            source_port_id=from_port,
            transformations=transformations,
        )
        record_change(edge, action='edge.create', before=None, after=edge.serializable_data())

    return NodeEdgeType.from_input_binding(edge)


# Dataset contributors may only reach the dataset editor, which checks each dataset.
@contributor_fields('dataset_editor')
@sb.type
class InstanceEditorMutation:
    instance: sb.Private[InstanceConfig]
    editor_access: sb.Private[EditorAccess]
    type Me = InstanceEditorMutation

    @gql.mutation(
        description=(
            'Add a historical inventory year and create blank local input cells for it. A year outside the '
            'historical span widens the span; the years it jumps over are skipped. An added year is checked by '
            'the dataset rules like any year with data.'
        )
    )
    @staticmethod
    def add_inventory_year(info: gql.Info, root: sb.Parent[Me], year: int) -> AddInventoryYearResult:
        ic = root.instance
        ic.ensure_gql_action_allowed(info, 'change')
        with gql_change_operation(info, ic, action='inventory.year.add'):
            added = inventory_years.add_inventory_year(ic, year)
        return AddInventoryYearResult(
            **InventoryYearsChange.fields(added.year, added.inventory_years), created_cells=added.created_cells
        )

    @gql.mutation(
        description=(
            'Remove a historical inventory year and delete its local cells. A year whose cells hold values, '
            'evidence, comments or source references is left alone unless force is set, and '
            'InventoryYearNotEmpty says what it holds. An inner year becomes skipped; the first or last year '
            'shrinks the span to the nearest remaining inventory year. A year with a submission cannot be removed.'
        )
    )
    @staticmethod
    def remove_inventory_year(
        info: gql.Info, root: sb.Parent[Me], year: int, force: bool = False
    ) -> RemoveInventoryYearResult | InventoryYearNotEmpty:
        ic = root.instance
        ic.ensure_gql_action_allowed(info, 'change')
        with gql_change_operation(info, ic, action='inventory.year.remove'):
            removed = inventory_years.remove_inventory_year(ic, year, force=force)
        if isinstance(removed, inventory_years.YearContents):
            return InventoryYearNotEmpty(
                year=removed.year,
                values=removed.values,
                evidence=removed.evidence,
                comments=removed.comments,
                source_references=removed.source_references,
            )
        return RemoveInventoryYearResult(
            **InventoryYearsChange.fields(removed.year, removed.inventory_years), deleted_cells=removed.deleted_cells
        )

    @gql.mutation(description='Replace the local bindings of an effective input port; null restores its default.')
    @staticmethod
    def set_input_port_bindings(
        info: gql.Info,
        root: sb.Parent[Me],
        node_id: UUID,
        port_id: UUID,
        bindings: list[Annotated['InputPortBindingInput', sb.lazy('nodes.graphql.template_bindings')]] | None,
    ) -> DeletePayload | ConstraintViolationsType:
        ic = root.instance
        ic.ensure_gql_action_allowed(info, 'change')
        if ic.template_revision_id is None:
            raise GraphQLValidationError(info, 'Instance does not use a framework release')
        resources = info.context.instance_resources
        assert resources is not None
        snapshot = info.context.require_instance_snapshot(ic, source=PreferredInstanceSource.DRAFT)
        node = next((node for node in snapshot.nodes if node.uuid == node_id), None)
        port = node.spec.input_port_by_id.get(port_id) if node is not None and node.spec is not None else None
        if (
            node is None
            or port is None
            or not NodeMeta.can_edit(
                resources.node_edit_context(info, ic, PreferredInstanceSource.DRAFT),
                inherited=node.template_revision_id is not None,
                node_is_editable=node.is_editable is not False,
                binding_owner=port.binding_owner,
            )
        ):
            raise GraphQLValidationError(info, 'Input bindings are not editable in this instance')
        snapshots = (
            None
            if bindings is None
            else [binding.to_snapshot(ic, node_id, port_id, position) for position, binding in enumerate(bindings)]
        )
        try:
            with gql_change_operation(info, ic, action='framework.input_bindings.set'):
                config = ic
                previous = config.binding_overrides.filter(node_uuid=node_id, port_uuid=port_id).first()
                before = None if previous is None else [binding.model_dump(mode='json') for binding in previous.bindings]
                replace_input_port_bindings(ic, node_id, port_id, snapshots)
                record_change(
                    ic,
                    action='framework.input_bindings.set',
                    before={'node': str(node_id), 'port': str(port_id), 'bindings': before},
                    after={
                        'node': str(node_id),
                        'port': str(port_id),
                        'bindings': None if snapshots is None else [b.model_dump(mode='json') for b in snapshots],
                    },
                )
        except InstanceConstraintError as exc:
            return ConstraintViolationsType.from_conflicts(exc.conflicts)
        return DeletePayload(ok=True)

    @gql.mutation(
        description=(
            "Create an action acting on the given nodes: one output port, one edge into the node's additive "
            "input and one source per effect. Each effect's numbers come from the action's own dataset, an "
            'existing instance dataset or another node, as the input says. All of it is created in one step, '
            'or nothing is.'
        ),
        graphql_type=Annotated['CreateActionOnNodesResult', sb.lazy('nodes.graphql.action_wizard')] | ConstraintViolationsType,
    )
    @staticmethod
    def create_action_on_nodes(
        info: gql.Info,
        root: sb.Parent[Me],
        input: Annotated['CreateActionOnNodesInput', sb.lazy('nodes.graphql.action_wizard')],
    ) -> Any:
        from nodes.graphql.action_wizard import create_action_on_nodes

        return create_action_on_nodes(info, root.instance, input)

    @gql.mutation(
        description=(
            'Create an action from its effects. Each effect lands on an output port of a node, through a hook, or '
            "in a node's additive input, through an edge, and takes its numbers from the action's own dataset, an "
            'existing instance dataset or another node. All of it is created in one step, or nothing is.'
        ),
        graphql_type=Annotated['CreateActionResult', sb.lazy('nodes.graphql.create_action')] | ConstraintViolationsType,
    )
    @staticmethod
    def create_action(
        info: gql.Info,
        root: sb.Parent[Me],
        input: Annotated['CreateActionInput', sb.lazy('nodes.graphql.create_action')],
    ) -> Any:
        from nodes.graphql.create_action import create_action

        return create_action(info, root.instance, input)

    @gql.mutation(description='Create a new node in the model', graphql_type=AnyNodeType)
    @staticmethod
    def create_node(info: gql.Info, root: sb.Parent[Me], input: CreateNodeInput) -> Node:
        nc = create_node_config(info, root.instance, input)
        return _resolve_runtime_node(info, root.instance, nc.pk)

    @sb.field(description='Edit a node that belongs to this instance')
    @staticmethod
    def node_editor(info: gql.Info, root: sb.Parent[Me], node_id: sb.ID) -> NodeEditorMutation:
        from nodes.graphql.constraint_checks import require_draft_graph

        ic = root.instance
        nc = InstanceEditorMutation._lookup_node(info, ic, node_id, with_spec=True)
        if nc.spec is None:
            raise GraphQLError(f'Node "{nc.identifier}" has no spec')
        graph = require_draft_graph(info, ic)
        meta = graph.node_by_id.get(nc.uuid)
        if meta is None:
            raise NotFoundError(info, f'Node "{nc.identifier}" not found in the draft graph')
        return NodeEditorMutation(instance=ic, node=nc, graph=graph, node_meta=meta)

    @gql.mutation(
        description='Update shared node-card positions without creating model revisions or change-log operations.',
        graphql_type=UpdateNodeLayoutsResult,
    )
    @staticmethod
    def update_node_layouts(
        info: gql.Info,
        root: sb.Parent[Me],
        input: list[UpdateNodeLayoutInput],
    ) -> UpdateNodeLayoutsResult:
        user = user_or_bust(info.context.user)
        if len({str(item.node_id) for item in input}) != len(input):
            raise GraphQLValidationError(info, 'Each node may occur only once in a layout update')
        if any(not math.isfinite(item.x) or not math.isfinite(item.y) for item in input):
            raise GraphQLValidationError(info, 'Node layout coordinates must be finite numbers')

        layouts: list[NodeLayout | InheritedNodeLayout] = []
        inherited: dict[UUID, NodeLayoutSnapshot] = {}
        ic = root.instance
        with transaction.atomic():
            locked_ic = InstanceConfig.objects.select_for_update().get(pk=ic.pk)
            if not locked_ic.gql_action_allowed(info, 'change'):
                raise PermissionDeniedError(info, 'Model editor access denied')

            for item in input:
                raw = str(item.node_id)
                node = (locked_ic.nodes.filter(uuid=raw) if is_uuid(raw) else locked_ic.nodes.filter(identifier=raw)).first()
                if node is None:
                    # An inherited node: its NodeConfig is the template's, and its position is
                    # one of this instance's node settings.
                    meta = InstanceEditorMutation._lookup_inherited_node(info, locked_ic, raw)
                    source = NodeLayoutSource(item.source)
                    snapshot_source = cast("Literal['auto', 'user']", source.value)
                    inherited[meta.id] = NodeLayoutSnapshot(x=item.x, y=item.y, source=snapshot_source)
                    assert meta.identifier is not None
                    layouts.append(InheritedNodeLayout(node_identifier=meta.identifier, x=item.x, y=item.y, source=source))
                    continue
                values = {
                    'x': item.x,
                    'y': item.y,
                    'source': item.source,
                    'last_modified_by': user,
                }
                layout, _created = NodeLayout.objects.update_or_create(
                    node=node,
                    defaults=values,
                    create_defaults={**values, 'created_by': user},
                )
                layouts.append(layout)
            set_inherited_node_layouts(locked_ic, inherited)

        return UpdateNodeLayoutsResult(layouts=cast('list[NodeLayoutType]', layouts))

    @staticmethod
    def _lookup_inherited_node(info: gql.Info, ic: InstanceConfig, node_id: str) -> NodeMeta:
        """Resolve a node the instance inherits from its template, by UUID or identifier."""
        if ic.template_revision_id is not None:
            graph = require_draft_graph(info, ic)
            meta = graph.node_by_id.get(UUID(node_id)) if is_uuid(node_id) else graph.node_by_identifier.get(node_id)
            if meta is not None and meta.template_revision_id is not None and meta.identifier is not None:
                return meta
        raise NotFoundError(info, f'Node "{node_id}" not found in instance "{ic.identifier}"')

    @gql.mutation(description='Clear shared node-card positions so the editor can compute a fresh automatic layout.')
    @staticmethod
    def clear_node_layouts(info: gql.Info, root: sb.Parent[Me]) -> None:
        ic = root.instance
        with transaction.atomic():
            locked_ic = InstanceConfig.objects.select_for_update().get(pk=ic.pk)
            if not locked_ic.gql_action_allowed(info, 'change'):
                raise PermissionDeniedError(info, 'Model editor access denied')
            NodeLayout.objects.filter(node__instance=locked_ic).delete()
            clear_inherited_node_layouts(locked_ic)

    @sb.field(description='Edit a DB-backed dataset that belongs to this instance')
    @staticmethod
    def dataset_editor(
        info: gql.Info, root: sb.Parent[Me], dataset_id: sb.ID
    ) -> Annotated[
        'DatasetEditorMutation',
        sb.lazy('datasets.graphql.editor'),
    ]:
        ic = root.instance
        dataset = get_or_error(
            info,
            Dataset.objects.get_queryset().governed_by_instance(ic),
            uuid=str(dataset_id),
            for_action='change',
        )
        return DatasetEditorMutation(dataset=dataset, instance=ic)

    @sb.field(description='Manage the submissions (reported balances) of this instance')
    @staticmethod
    def submissions(root: sb.Parent[Me]) -> Annotated['SubmissionMutations', sb.lazy('frameworks.submission_schema')]:
        return SubmissionMutations(instance=root.instance)

    @sb.field(description='Edit an input-port binding (dataset or edge) that belongs to this instance')
    @staticmethod
    def binding_editor(
        info: gql.Info, root: sb.Parent[Me], binding_id: sb.ID
    ) -> Annotated['PortBindingEditorMutation', sb.lazy('nodes.graphql.bindings')]:
        return binding_editor(info, root.instance, binding_id)

    @gql.mutation(
        description='Create a new edge between nodes',
        graphql_type=NodeEdgeType | ConstraintViolationsType,
    )
    @staticmethod
    def create_edge(info: gql.Info, input: CreateEdgeInput) -> NodeEdgeType | ConstraintViolationsType:
        return create_edge_binding(info, input)

    @staticmethod
    def _create_effective_edge(
        info: gql.Info, ic: InstanceConfig, input: CreateEdgeInput, *, new_port: InputPortDef | None = None
    ) -> NodeEdgeType | ConstraintViolationsType:
        graph = require_draft_graph(info, ic)
        from_node = graph.node_by_id.get(input.from_ref.node_uuid)
        to_node = ic.nodes.filter(uuid=input.port_ref.node_uuid).first()
        if from_node is None or to_node is None:
            raise GraphQLError('Source or local target node not found')
        to_node.ensure_gql_action_allowed(info, 'change')
        LocalBindingEditor.require_node(info, ic, to_node)
        from_port = _resolve_source_port(info, from_node, input.from_ref.port_id)
        source_port = from_node.spec.output_port_by_id[from_port]
        occupied = {b.port_ref.port_id for b in graph.bindings_for_node(to_node.uuid)}
        if new_port is not None:
            to_port, planned_port = new_port.id, new_port
        else:
            to_port, planned_port = _plan_target_port(info, to_node, input.port_ref.port_id, source_port, occupied)
        binding = InputBindingSnapshot(
            uuid=uuid4(),
            node_id=to_node.uuid,
            port_id=to_port,
            position=0,
            source=NodePortSource(node_id=from_node.id, port_id=from_port),
            transformations=_resolve_edge_transformations(info, input.transformations),
        )
        if input.replace and input.port_ref.port_id is None:
            raise GraphQLValidationError(info, 'replace requires an explicit input port')
        with transaction.atomic(), gql_change_operation(info, ic, action='edge.create'):
            if planned_port is not None:
                _append_input_port(to_node, planned_port)
            violations = LocalBindingEditor.add(info, ic, to_node, binding, replace=input.replace)
            if violations is not None:
                transaction.set_rollback(True)
                return violations
        assert binding.uuid is not None
        current = require_draft_graph(info, ic).binding_by_id[binding.uuid]
        assert isinstance(current, EdgeBindingDef)
        return NodeEdgeType.from_binding(current)

    @gql.mutation(description='Delete an edge')
    @staticmethod
    def delete_edge(root: sb.Parent[Me], info: gql.Info, edge_id: sb.ID) -> None:
        ic = root.instance
        if ic.template_revision_id is not None:
            node, binding = LocalBindingEditor.find(info, ic, str(edge_id))
            if not isinstance(binding.source, NodePortSource):
                raise GraphQLError('Edge not found')
            LocalBindingEditor.delete(info, ic, node, binding)
            return
        try:
            edge = NodeInputPortBinding.objects.select_related('node', 'source_node').get(
                instance=ic, uuid=edge_id, source_node__isnull=False
            )
        except NodeInputPortBinding.DoesNotExist, ValueError:
            raise GraphQLError('Edge not found') from None

        if ic.config_source != 'database':
            raise GraphQLError('Cannot edit YAML-sourced instances')
        edge.node.ensure_gql_action_allowed(info, 'change')

        with gql_change_operation(info, ic, action='edge.delete'):
            record_change(edge, action='edge.delete', before=edge.serializable_data(), after=None)
            target_node = edge.node
            port_id = edge.port_id
            edge.delete()
            compact_port_positions(target_node, [port_id])

    # -- Port mutations -------------------------------------------------------

    @staticmethod
    def _lookup_node(
        info: gql.Info,
        ic: InstanceConfig,
        node_id: str,
        *,
        with_spec: bool = False,
        for_change: bool = True,
    ) -> NodeConfig:
        """
        Resolve a node from a GQL ``nodeId`` (UUID or human-readable identifier).

        pk lookup is intentionally not supported — GQL surfaces must not expose
        DB primary keys.
        """
        qs = ic.nodes.get_queryset()
        if with_spec:
            qs = qs.with_spec()
        raw = str(node_id)
        nc = qs.filter(uuid=raw).first() if is_uuid(raw) else qs.filter(identifier=raw).first()
        if nc is None:
            raise NotFoundError(info, f'Node "{node_id}" not found in instance "{ic.identifier}"')
        if for_change:
            nc.ensure_gql_action_allowed(info, 'change')
        return nc

    # -- Dimension mutations --------------------------------------------------

    @staticmethod
    def _get_dimension_scope(info: gql.Info, ic: InstanceConfig, dimension_id: UUID) -> DimensionScope:
        scope = (
            DimensionScope.objects
            .get_queryset()
            .for_instance_config(ic)
            .filter(dimension__uuid=dimension_id)
            .select_related('dimension')
            .first()
        )
        if scope is None:
            raise NotFoundError(info, f'Dimension "{dimension_id}" not found in instance "{ic.identifier}"')
        return scope

    @staticmethod
    def _set_sibling_hints(info: gql.Info, target: OrderedModel, input: SiblingPositionInputMixin) -> None:
        """Transfer previousSibling/nextSibling from a mutation input to an OrderedModel instance."""
        prev = input.previous_sibling if is_maybe_set(input.previous_sibling) else None
        nxt = input.next_sibling if is_maybe_set(input.next_sibling) else None
        if prev is not None:
            target.previous_sibling = UUID(prev.value)
        if nxt is not None:
            target.next_sibling = UUID(nxt.value)

    @staticmethod
    def _dimension_snapshot(dim: Any) -> dict[str, Any]:
        """Lightweight snapshot of a shared Dimension (not an EditableInstanceChild)."""
        return {
            'uuid': str(dim.uuid),
            'name': dim.name,
            'i18n': dict(dim.i18n or {}),
        }

    @staticmethod
    def _dimension_category_snapshot(cat: Any) -> dict[str, Any]:
        """Lightweight snapshot of a DimensionCategory."""
        return {
            'uuid': str(cat.uuid),
            'dimension_uuid': str(cat.dimension.uuid),
            'identifier': cat.identifier,
            'label': cat.label,
            'i18n': dict(cat.i18n or {}),
            'order': cat.order,
        }

    @staticmethod
    def _modeltrans_value(obj: Any, field_name: str, primary_language: str) -> str | dict[str, str]:
        ts = get_translated_string_from_modeltrans(obj, field_name, primary_language)
        if not ts.i18n:
            return ''
        # A single value collapses to a plain string only when it is the primary language's;
        # otherwise the language it was written in would be lost.
        if ts.i18n.keys() == {convert_language_code(primary_language, 'iso')}:
            return str(ts)
        return dict(ts.i18n)

    @staticmethod
    def _sync_spec_dimension_from_orm(ic: InstanceConfig, scope: DimensionScope) -> None:
        """
        Keep the transitional InstanceSpec.dimensions copy in step with ORM edits.

        Runtime DB hydration still reads dimensions from InstanceSpec, while
        Trailhead edits write Dimension/DimensionCategory rows. Until hydration
        is fully ORM-backed, replace only the mutated dimension's spec entry
        from the ORM source of truth.
        """
        spec = ic.spec
        if spec is None:
            return

        dim = scope.dimension
        dim_id = scope.identifier
        if dim_id is None:
            return

        existing_dims = list(spec.dimensions)
        existing_dim = next((d for d in existing_dims if d.get('id') == dim_id), {})
        existing_cats = {cat.get('id'): cat for cat in existing_dim.get('categories', [])}

        dim_dict = {
            **existing_dim,
            **(dim.spec or {}),
            'id': dim_id,
            'label': InstanceEditorMutation._modeltrans_value(dim, 'name', ic.primary_language),
            'categories': [],
        }
        categories: list[dict[str, Any]] = []
        for cat in dim.categories.all().order_by('order'):
            if cat.identifier is None:
                continue
            cat_dict = {
                **existing_cats.get(cat.identifier, {}),
                **(cat.spec or {}),
                'id': cat.identifier,
                'label': InstanceEditorMutation._modeltrans_value(cat, 'label', ic.primary_language),
            }
            categories.append(cat_dict)
        dim_dict['categories'] = categories

        replaced = False
        new_dims: list[dict[str, Any]] = []
        for existing in existing_dims:
            if existing.get('id') == dim_id:
                new_dims.append(dim_dict)
                replaced = True
            else:
                new_dims.append(existing)
        if not replaced:
            new_dims.append(dim_dict)

        spec = spec.model_copy(update={'dimensions': new_dims})
        InstanceConfig.objects.filter(pk=ic.pk).update(spec=spec)
        ic.spec = spec

    @gql.mutation(description='Update a dimension (e.g. rename)')
    def update_dimension(self, info: gql.Info, root: sb.Parent[Me], input: UpdateDimensionInput) -> DimensionType:
        ic = root.instance
        scope = self._get_dimension_scope(info, ic, input.dimension_id)
        dim = scope.dimension

        updates: dict[str, object] = {}
        if is_maybe_set(input.name):
            updates['name'] = input.name.value
        if not updates:
            return DimensionType.from_scope(scope)

        with gql_change_operation(info, ic, action='dimension.update'):
            before = self._dimension_snapshot(dim)
            type(dim).objects.filter(pk=dim.pk).update(**updates)
            dim.refresh_from_db()
            record_change(
                dim,
                action='dimension.update',
                before=before,
                after=self._dimension_snapshot(dim),
            )
            self._sync_spec_dimension_from_orm(ic, scope)
        return DimensionType.from_scope(scope)

    @gql.mutation(description='Add categories to a dimension')
    def create_dimension_categories(
        self, info: gql.Info, root: sb.Parent[Me], input: list[CreateDimensionCategoryInput]
    ) -> DimensionType:
        if not input:
            raise GraphQLValidationError(info, 'At least one category input is required')

        ic = root.instance
        # All inputs must target the same dimension
        dim_ids = {item.dimension_id for item in input}
        if len(dim_ids) > 1:
            raise GraphQLValidationError(info, 'All categories in a batch must target the same dimension')

        scope = self._get_dimension_scope(info, ic, input[0].dimension_id)
        dim = scope.dimension

        created: list[DimensionCategory] = []
        with gql_change_operation(info, ic, action='dimension.categories.create'):
            for item in input:
                cat_uuid = item.id.value if is_maybe_set(item.id) else uuid4()
                identifier = item.identifier.value if is_maybe_set(item.identifier) else None
                if identifier is not None:
                    _require_identifier(info, identifier, 'category')

                if identifier is not None and dim.categories.filter(identifier=identifier).exists():
                    raise GraphQLValidationError(
                        info,
                        f'Category with identifier "{identifier}" already exists in dimension "{scope.identifier}"',
                    )

                cat = DimensionCategory(
                    dimension=dim,
                    uuid=cat_uuid,
                    identifier=identifier,
                    label=item.label,
                )
                cat.save()
                self._set_sibling_hints(info, cat, item)
                created.append(cat)

            try:
                DimensionCategory.finalize_sibling_order(dim.categories.all(), hinted=created)
            except ValueError as e:
                raise GraphQLValidationError(info, str(e)) from e

            # Record after sibling ordering has been finalized so the
            # snapshot captures the resolved `order` values.
            for cat in created:
                cat.refresh_from_db()
                record_change(
                    cat,
                    action='dimension.categories.create',
                    before=None,
                    after=self._dimension_category_snapshot(cat),
                )

            self._sync_spec_dimension_from_orm(ic, scope)

        return DimensionType.from_scope(scope)

    @staticmethod
    def _apply_category_update(info: gql.Info, item: UpdateDimensionCategoryInput) -> DimensionCategory:
        """Look up and apply field updates for a single category. Returns the updated instance."""
        cat = DimensionCategory.objects.filter(uuid=item.category_id).select_related('dimension').first()
        if cat is None:
            raise NotFoundError(info, f'Category "{item.category_id}" not found')

        updates: dict[str, object] = {}
        if is_maybe_set(item.identifier):
            updates['identifier'] = _require_identifier(info, item.identifier.value, 'category')
        if is_maybe_set(item.label):
            updates['label'] = item.label.value
        if updates:
            DimensionCategory.objects.filter(pk=cat.pk).update(**updates)
        return cat

    @gql.mutation(description='Update dimension categories')
    def update_dimension_categories(
        self, info: gql.Info, root: sb.Parent[Me], input: list[UpdateDimensionCategoryInput]
    ) -> DimensionType:
        if not input:
            raise GraphQLValidationError(info, 'At least one category input is required')

        ic = root.instance
        dim = None
        updated: list[tuple[DimensionCategory, dict[str, Any]]] = []

        with gql_change_operation(info, ic, action='dimension.categories.update'):
            for item in input:
                # Snapshot before the update; _apply_category_update issues
                # the UPDATE and returns the (stale) in-memory instance.
                pre = DimensionCategory.objects.filter(uuid=item.category_id).select_related('dimension').first()
                before = self._dimension_category_snapshot(pre) if pre is not None else None

                cat = self._apply_category_update(info, item)

                if dim is None:
                    dim = cat.dimension
                    scope = DimensionScope.objects.for_instance_config(ic).filter(dimension=dim).first()
                    if scope is None:
                        raise NotFoundError(info, 'Category does not belong to this instance')
                elif cat.dimension_id != dim.pk:
                    raise GraphQLValidationError(info, 'All categories in a batch must belong to the same dimension')

                self._set_sibling_hints(info, cat, item)
                updated.append((cat, before or {}))

            assert dim is not None
            try:
                DimensionCategory.finalize_sibling_order(dim.categories.all(), hinted=[c for c, _ in updated])
            except ValueError as e:
                raise GraphQLValidationError(info, str(e)) from e

            for cat, before in updated:
                cat.refresh_from_db()
                record_change(
                    cat,
                    action='dimension.categories.update',
                    before=before,
                    after=self._dimension_category_snapshot(cat),
                )

            scope = self._get_dimension_scope(info, ic, dim.uuid)
            self._sync_spec_dimension_from_orm(ic, scope)

        return DimensionType.from_scope(scope)

    @gql.mutation(description='Delete a dimension category')
    def delete_dimension_category(self, info: gql.Info, root: sb.Parent[Me], category_id: UUID) -> None:
        cat = DimensionCategory.objects.filter(uuid=category_id).select_related('dimension').first()
        if cat is None:
            raise NotFoundError(info, f'Category "{category_id}" not found')

        ic = root.instance
        scope = DimensionScope.objects.for_instance_config(ic).filter(dimension=cat.dimension).first()
        if scope is None:
            raise GraphQLError('Category does not belong to this instance')

        with gql_change_operation(info, ic, action='dimension.category.delete'):
            record_change(
                cat,
                action='dimension.category.delete',
                before=self._dimension_category_snapshot(cat),
                after=None,
            )
            cat.delete()
            self._sync_spec_dimension_from_orm(ic, scope)

    @gql.mutation(description='Create a dimension in this instance')
    def create_dimension(self, info: gql.Info, root: sb.Parent[Me], input: CreateDimensionInput) -> DimensionType:
        ic = root.instance
        ct = _instance_ct(ic)
        _require_identifier(info, input.identifier, 'dimension')
        for item in input.categories:
            if is_maybe_set(item.identifier):
                _require_identifier(info, item.identifier.value, 'category')
        if DimensionScope.objects.for_instance_config(ic).filter(identifier=input.identifier).exists():
            raise GraphQLValidationError(
                info,
                f'Dimension with identifier "{input.identifier}" already exists in instance "{ic.identifier}"',
            )
        cat_identifiers = [item.identifier.value for item in input.categories if is_maybe_set(item.identifier)]
        if len(cat_identifiers) != len(set(cat_identifiers)):
            raise GraphQLValidationError(info, 'Category identifiers must be unique within the dimension')

        with gql_change_operation(info, ic, action='dimension.create'):
            name, name_i18n = get_modeltrans_attrs_from_str(input.name, 'name', ic.primary_language)
            dim = Dimension.objects.create(uuid=input.id or uuid4(), name=name, i18n=name_i18n)
            scope = DimensionScope.objects.create(
                dimension=dim,
                scope_content_type=ct,
                scope_id=ic.pk,
                identifier=input.identifier,
            )
            for item in input.categories:
                cat = DimensionCategory(
                    dimension=dim,
                    uuid=item.id.value if is_maybe_set(item.id) else uuid4(),
                    identifier=item.identifier.value if is_maybe_set(item.identifier) else None,
                    label=item.label,
                )
                cat.save()
            record_change(dim, action='dimension.create', before=None, after=self._dimension_snapshot(dim))
            self._sync_spec_dimension_from_orm(ic, scope)
        return DimensionType.from_scope(scope)

    @staticmethod
    def _nodes_using_dimension(ic: InstanceConfig, dim_id: str) -> list[str]:
        """Return identifiers of nodes whose spec references the dimension `dim_id`."""
        used: list[str] = []
        for nc in ic.nodes.get_queryset().with_spec():
            spec = nc.spec
            if spec is None:
                continue
            dims: set[str] = set(spec.input_dimensions)
            for in_port in spec.input_ports:
                dims |= set(in_port.required_dimensions)
            for out_port in spec.output_ports:
                dims |= set(out_port.dimensions or ())
            if dim_id in dims:
                used.append(nc.identifier)
        return used

    @staticmethod
    def _remove_spec_dimension(ic: InstanceConfig, dim_id: str | None) -> None:
        """Drop the deleted dimension's entry from the transitional InstanceSpec.dimensions mirror."""
        spec = ic.spec
        if spec is None or dim_id is None:
            return
        new_dims = [d for d in spec.dimensions if d.get('id') != dim_id]
        if len(new_dims) == len(spec.dimensions):
            return
        spec = spec.model_copy(update={'dimensions': new_dims})
        InstanceConfig.objects.filter(pk=ic.pk).update(spec=spec)
        ic.spec = spec

    @gql.mutation(
        description=('Delete a dimension from this instance. Refused while a dataset schema or a node references the dimension.'),
    )
    def delete_dimension(self, info: gql.Info, root: sb.Parent[Me], dimension_id: UUID) -> DeletePayload:
        ic = root.instance
        scope = self._get_dimension_scope(info, ic, dimension_id)
        dim = scope.dimension

        if DatasetSchemaDimension.objects.filter(dimension=dim).exists():
            raise GraphQLValidationError(
                info,
                'The dimension is used by a dataset; remove it from the dataset first',
                code='dimension_in_use',
            )
        dim_identifier = scope.identifier
        if dim_identifier:
            using_nodes = self._nodes_using_dimension(ic, dim_identifier)
            if using_nodes:
                raise GraphQLValidationError(
                    info,
                    f'The dimension is referenced by nodes: {", ".join(sorted(using_nodes))}',
                    code='dimension_in_use',
                )

        with gql_change_operation(info, ic, action='dimension.delete'):
            record_change(dim, action='dimension.delete', before=self._dimension_snapshot(dim), after=None)
            has_other_scopes = dim.scopes.exclude(pk=scope.pk).exists()
            scope.delete()
            if not has_other_scopes:
                dim.delete()
            self._remove_spec_dimension(ic, dim_identifier)
        return DeletePayload(ok=True)

    # -- Action-group mutations ---------------------------------------------

    @gql.mutation(description='Create an action group in this instance.', graphql_type=ActionGroupType)
    @staticmethod
    def create_action_group(
        info: gql.Info,
        root: sb.Parent[Me],
        input: CreateActionGroupInput,
    ) -> ActionGroupType:
        ic = root.instance
        with gql_change_operation(info, ic, action='action_group.create'):
            ic.refresh_from_db(fields=['spec'])
            groups = list(ic.ensure_spec().action_groups)
            group_uuid = input.id or uuid4()
            if any(group.uuid == group_uuid for group in groups):
                raise GraphQLValidationError(info, f'Action group with UUID "{group_uuid}" already exists')
            if any(group.id == input.identifier for group in groups):
                raise GraphQLValidationError(info, f'Action group with identifier "{input.identifier}" already exists')
            try:
                group = ActionGroup(
                    uuid=group_uuid,
                    id=input.identifier,
                    name=input.name,
                    color=input.color,
                    order=len(groups),
                )
            except PydanticValidationError as exc:
                raise GraphQLValidationError(info, str(exc)) from exc
            groups.append(group)
            groups = _position_action_group(info, groups, group.uuid, input)
            group = next(candidate for candidate in groups if candidate.uuid == group.uuid)
            _persist_action_groups(ic, groups)
            record_change(
                ic,
                action='action_group.create',
                before=None,
                after=_action_group_snapshot(group),
                target_uuid=group.uuid,
            )
        _invalidate_action_group_runtime(info, ic)
        return action_group_type(group, groups, config=ic)

    @gql.mutation(description='Update an action group selected by UUID.', graphql_type=ActionGroupType)
    @staticmethod
    def update_action_group(
        info: gql.Info,
        root: sb.Parent[Me],
        id: Annotated[UUID, sb.argument(description='UUID of the action group to update.')],
        input: UpdateActionGroupInput,
    ) -> ActionGroupType:
        has_update = any(
            value is not None and value is not sb.UNSET
            for value in (
                input.identifier,
                input.name,
                input.color,
                input.previous_sibling,
                input.next_sibling,
            )
        )
        ic = root.instance
        if not has_update:
            groups = list(ic.ensure_spec().action_groups)
            group = next((group for group in groups if group.uuid == id), None)
            if group is None:
                raise NotFoundError(info, f'Action group with UUID "{id}" not found')
            return action_group_type(group, groups, config=ic)

        with gql_change_operation(info, ic, action='action_group.update'):
            ic.refresh_from_db(fields=['spec'])
            groups = list(ic.ensure_spec().action_groups)
            index = next((index for index, group in enumerate(groups) if group.uuid == id), None)
            if index is None:
                raise NotFoundError(info, f'Action group with UUID "{id}" not found')
            before = groups[index]
            group = before.model_copy(deep=True)
            try:
                if is_maybe_set(input.identifier):
                    identifier = input.identifier.value
                    if any(candidate.uuid != id and candidate.id == identifier for candidate in groups):
                        raise GraphQLValidationError(
                            info,
                            f'Action group with identifier "{identifier}" already exists',
                        )
                    group.id = identifier
                if is_maybe_set(input.name):
                    group.name = _translated_action_group_name(group, input.name.value, ic.primary_language)
                if is_maybe_set(input.color):
                    group.color = input.color.value
            except PydanticValidationError as exc:
                raise GraphQLValidationError(info, str(exc)) from exc
            groups[index] = group
            groups = _position_action_group(info, groups, group.uuid, input)
            group = next(candidate for candidate in groups if candidate.uuid == id)
            _persist_action_groups(ic, groups)
            record_change(
                ic,
                action='action_group.update',
                before=_action_group_snapshot(before),
                after=_action_group_snapshot(group),
                target_uuid=group.uuid,
            )
        _invalidate_action_group_runtime(info, ic)
        return action_group_type(group, groups, config=ic)

    @gql.mutation(description='Delete an unreferenced action group selected by UUID.')
    @staticmethod
    def delete_action_group(
        info: gql.Info,
        root: sb.Parent[Me],
        id: Annotated[UUID, sb.argument(description='UUID of the action group to delete.')],
    ) -> None:
        ic = root.instance
        with gql_change_operation(info, ic, action='action_group.delete'):
            ic.refresh_from_db(fields=['spec'])
            groups = list(ic.ensure_spec().action_groups)
            group = next((group for group in groups if group.uuid == id), None)
            if group is None:
                raise NotFoundError(info, f'Action group with UUID "{id}" not found')
            referring_actions = [
                node.identifier
                for node in ic.nodes.get_queryset().with_spec()
                if node.spec is not None and isinstance(node.spec.type_config, ActionConfig) and node.spec.type_config.group == id
            ]
            if referring_actions:
                raise GraphQLValidationError(
                    info,
                    'Cannot delete an action group referenced by actions: ' + ', '.join(sorted(referring_actions)),
                )
            groups = _normalize_action_group_order([candidate for candidate in groups if candidate.uuid != id])
            _persist_action_groups(ic, groups)
            record_change(
                ic,
                action='action_group.delete',
                before=_action_group_snapshot(group),
                after=None,
                target_uuid=group.uuid,
            )
        _invalidate_action_group_runtime(info, ic)

    @gql.mutation(description='Set a persisted municipal parameter value; omit scenarioId for the municipal default.')
    @staticmethod
    def set_instance_parameter(
        info: gql.Info,
        root: sb.Parent[Me],
        parameter_id: str,
        value: sb.scalars.JSON | None = None,
        scenario_id: str | None = None,
        reset: bool = False,
    ) -> InstanceType:
        ic = root.instance
        with gql_change_operation(info, ic, action='instance.parameter.set'):
            ic.refresh_from_db(fields=['spec'])
            before = ic.ensure_spec().model_dump(mode='json')
            set_scenario_parameter(
                ic,
                parameter_id,
                cast('JsonValue', value),
                scenario_id=scenario_id,
                reset=reset,
                user=_require_user(info),
            )
            ic.refresh_from_db(fields=['spec'])
            record_change(ic, action='instance.parameter.set', before=before, after=ic.ensure_spec().model_dump(mode='json'))
        return _resolve_model_instance(info, ic, refresh=True)

    @gql.mutation(
        description=(
            "Set this instance's goal for an outcome node, replacing the one it had: either amounts in the "
            "node's unit, or changes relative to the node's value in an inventory year (`referenceYear`). The "
            "goal path runs in a straight line from the last inventory year's value through the years given."
        )
    )
    @staticmethod
    def set_instance_goal(info: gql.Info, root: sb.Parent[Me], node_id: sb.ID, input: InstanceGoalInput) -> InstanceType:
        ic = root.instance
        graph = require_draft_graph(info, ic)
        node_uuid = _goal_node_uuid(info, graph, node_id)
        try:
            goal = build_goal(
                ic,
                graph,
                [GoalPoint(year=value.year, value=value.value) for value in input.values],
                reference_year=input.reference_year,
                label=input.label,
            )
            with gql_change_operation(info, ic, action='node.goal.set'):
                set_node_goal(ic, graph, node_uuid, goal)
        except InstanceGoalError as exc:
            raise GraphQLValidationError(info, str(exc)) from exc
        return _resolve_model_instance(info, ic, refresh=True)

    @gql.mutation(
        description=(
            "Remove this instance's goal for a node. A node inherited from a framework goes back to the goals "
            'its template gives it, if any.'
        )
    )
    @staticmethod
    def clear_instance_goal(info: gql.Info, root: sb.Parent[Me], node_id: sb.ID) -> InstanceType:
        ic = root.instance
        graph = require_draft_graph(info, ic)
        node_uuid = _goal_node_uuid(info, graph, node_id)
        try:
            with gql_change_operation(info, ic, action='node.goal.clear'):
                clear_node_goal(ic, graph, node_uuid)
        except InstanceGoalError as exc:
            raise GraphQLValidationError(info, str(exc)) from exc
        return _resolve_model_instance(info, ic, refresh=True)

    @gql.mutation(
        description='Upgrade the draft to the published framework template, preserving its published instance revision.'
    )
    @staticmethod
    def upgrade_framework_template(info: gql.Info, root: sb.Parent[Me]) -> InstanceType:
        ic = root.instance
        if not ic.has_framework_config():
            raise GraphQLValidationError(info, 'Instance has no framework')
        template = ic.framework_config.framework.template_instance
        if template is None or template.live_revision is None:
            raise GraphQLValidationError(info, 'Framework has no published template')
        with gql_change_operation(info, ic, action='instance.template.upgrade'):
            before = {'template_revision': ic.template_revision_id}
            upgrade_template_instance(ic, template.live_revision, user=_require_user(info))
            record_change(
                ic, action='instance.template.upgrade', before=before, after={'template_revision': template.live_revision_id}
            )
        return _resolve_model_instance(info, ic, refresh=True)

    # -- Scenario mutations -------------------------------------------------

    @gql.mutation(description='Create a scenario in this instance.', graphql_type=ScenarioType)
    @staticmethod
    def create_scenario(info: gql.Info, root: sb.Parent[Me], input: CreateScenarioInput) -> Scenario:
        ic = root.instance
        with gql_change_operation(info, ic, action='scenario.create'):
            ic.refresh_from_db(fields=['spec'])
            scenarios = scenario_editing.own_scenarios(ic)
            param_values: dict[str, Any] = {}
            all_actions_enabled = input.all_actions_enabled
            if input.copy_from is not None:
                context = info.context.require_instance(ic, source=PreferredInstanceSource.DRAFT, refresh=True).context
                param_values, all_actions_enabled = scenario_editing.copied_param_values(
                    ic, context, input.copy_from, all_actions_enabled
                )
            try:
                scenario = Scenario(
                    uuid=input.id or uuid4(),
                    name=_merged_i18n_string(None, input.name, ic.primary_language),
                    description=(
                        _merged_i18n_string(None, input.description, ic.primary_language) if input.description else None
                    ),
                    kind=input.kind,
                    all_actions_enabled=bool(all_actions_enabled),
                    is_selectable=input.is_selectable,
                    param_values=param_values,
                )
            except PydanticValidationError as exc:
                raise ValidationError(str(exc)) from exc
            scenario_editing.check_new_scenario(ic, scenario, scenarios)
            scenario_editing.persist_scenarios(ic, [*scenarios, scenario])
            record_change(
                ic, action='scenario.create', before=None, after=_scenario_snapshot(scenario), target_uuid=scenario.uuid
            )
        return _runtime_scenario(info, ic, scenario)

    @gql.mutation(description='Update a scenario of this instance, selected by UUID.', graphql_type=ScenarioType)
    @staticmethod
    def update_scenario(
        info: gql.Info,
        root: sb.Parent[Me],
        id: Annotated[UUID, sb.argument(description='UUID of the scenario to update.')],
        input: UpdateScenarioInput,
    ) -> Scenario:
        ic = root.instance
        with gql_change_operation(info, ic, action='scenario.update'):
            ic.refresh_from_db(fields=['spec'])
            scenarios = scenario_editing.own_scenarios(ic)
            before = scenario_editing.require_own_scenario(ic, scenarios, id)
            scenario = before.model_copy(deep=True)
            try:
                if is_maybe_set(input.name):
                    scenario.name = _merged_i18n_string(scenario.name, input.name.value, ic.primary_language)
                if is_maybe_set(input.description):
                    description = input.description.value
                    scenario.description = (
                        _merged_i18n_string(scenario.description, description, ic.primary_language) if description else None
                    )
                if is_maybe_set(input.all_actions_enabled):
                    if scenario.default:
                        # The default scenario's actions take their declared values, not this flag.
                        raise ValidationError("The default scenario does not use this flag; set the actions' own values instead")
                    scenario.all_actions_enabled = input.all_actions_enabled.value
                if is_maybe_set(input.is_selectable):
                    scenario.is_selectable = input.is_selectable.value
            except PydanticValidationError as exc:
                raise ValidationError(str(exc)) from exc
            scenario_editing.persist_scenarios(ic, [scenario if item.uuid == id else item for item in scenarios])
            record_change(
                ic,
                action='scenario.update',
                before=_scenario_snapshot(before),
                after=_scenario_snapshot(scenario),
                target_uuid=scenario.uuid,
            )
        return _runtime_scenario(info, ic, scenario)

    @gql.mutation(description='Delete a scenario of this instance that nothing refers to, selected by UUID.')
    @staticmethod
    def delete_scenario(
        info: gql.Info,
        root: sb.Parent[Me],
        id: Annotated[UUID, sb.argument(description='UUID of the scenario to delete.')],
    ) -> None:
        ic = root.instance
        with gql_change_operation(info, ic, action='scenario.delete'):
            ic.refresh_from_db(fields=['spec'])
            scenarios = scenario_editing.own_scenarios(ic)
            scenario = scenario_editing.require_own_scenario(ic, scenarios, id)
            if scenario.default:
                raise ValidationError('The default scenario cannot be deleted')
            references = scenario_editing.scenario_references(ic, scenario)
            if references:
                raise ValidationError('Cannot delete a scenario that is still referred to by ' + ', '.join(references))
            scenario_editing.persist_scenarios(ic, [item for item in scenarios if item.uuid != id])
            record_change(
                ic, action='scenario.delete', before=_scenario_snapshot(scenario), after=None, target_uuid=scenario.uuid
            )
        info.context.invalidate_runtime_instance(ic, source=PreferredInstanceSource.DRAFT)

    @gql.mutation(
        description=(
            'Publish the current model state as a new revision. '
            'A draft with structural constraint conflicts, input-value contract or dataset validation-rule '
            'violations cannot be published; the blocking problems are returned instead.'
        ),
        graphql_type=InstanceType
        | ConstraintViolationsType
        | DatasetValidationViolationsType
        | NodeValueValidationViolationsType
        | DataEntryDefinitionProblemsType,
    )
    @staticmethod
    def publish_model_instance(
        info: gql.Info,
        instance_id: sb.ID,
    ) -> (
        InstanceType
        | ConstraintViolationsType
        | DatasetValidationViolationsType
        | NodeValueValidationViolationsType
        | DataEntryDefinitionProblemsType
    ):
        ic = _get_instance_config(info, instance_id)
        if ic.config_source != 'database':
            raise GraphQLError('Cannot publish YAML-sourced instances')

        user = getattr(info.context, 'user', None)
        try:
            ic.publish_instance(user=user)
        except DataEntryDefinitionError as error:
            return DataEntryDefinitionProblemsType.from_problems(error.problems)
        except InstanceValueValidationError as error:
            return NodeValueValidationViolationsType.from_violations(error.violations)
        except InstanceConstraintError as error:
            return ConstraintViolationsType.from_conflicts(error.conflicts)
        except InstanceDatasetValidationError as error:
            return DatasetValidationViolationsType.from_violations(error.violations)
        ic.refresh_from_db()
        return _resolve_model_instance(info, ic, refresh=True)

    @sb.mutation(description='Revert draft to the last published revision')
    @staticmethod
    def revert_model_instance(info: gql.Info, instance_id: sb.ID) -> InstanceType:
        ic = _get_instance_config(info, instance_id)
        if ic.config_source != 'database':
            raise GraphQLError('Cannot revert YAML-sourced instances')

        with transaction.atomic():
            ic.revert_to_published()
        return _resolve_model_instance(info, ic, refresh=True)

    # ------------------------------------------------------------------
    # Data sources
    # ------------------------------------------------------------------

    @staticmethod
    def _data_source_snapshot(ds: DataSource) -> dict[str, Any]:
        return {
            'uuid': str(ds.uuid),
            'name': ds.name,
            'edition': ds.edition,
            'authority': ds.authority,
            'description': ds.description,
            'url': ds.url,
        }

    @staticmethod
    def _get_data_source(info: gql.Info, ic: InstanceConfig, data_source_id: sb.ID) -> DataSource:
        ct = _instance_ct(ic)
        return get_or_error(
            info,
            DataSource.objects.filter(scope_content_type=ct, scope_id=ic.pk),
            uuid=str(data_source_id),
            for_action='change',
        )

    @gql.mutation(
        description='Create a new DataSource in this instance.',
        graphql_type=Annotated['DataSourceType', sb.lazy('datasets.graphql.types')],
    )
    @staticmethod
    def create_data_source(
        info: gql.Info,
        root: sb.Parent[Me],
        input: 'CreateDataSourceInput',
    ) -> Any:
        ic = root.instance
        if not DataSource.gql_create_allowed(info, None):
            raise PermissionDeniedError(info, 'Permission denied for create')

        user = _require_user(info)

        ct = _instance_ct(ic)
        with gql_change_operation(info, ic, action='dataset.data_source.create'):
            data_source = DataSource.objects.create(
                scope_content_type=ct,
                scope_id=ic.pk,
                name=input.name,
                edition=input.edition,
                authority=input.authority,
                description=input.description,
                url=input.url,
                created_by=user,
                last_modified_by=user,
            )
            record_change(
                data_source,
                action='dataset.data_source.create',
                before=None,
                after=InstanceEditorMutation._data_source_snapshot(data_source),
            )
        return data_source

    @gql.mutation(
        description='Update an existing DataSource in this instance.',
        graphql_type=Annotated['DataSourceType', sb.lazy('datasets.graphql.types')],
    )
    @staticmethod
    def update_data_source(
        info: gql.Info,
        root: sb.Parent[Me],
        data_source_id: sb.ID,
        input: 'UpdateDataSourceInput',
    ) -> Any:
        ic = root.instance
        data_source = InstanceEditorMutation._get_data_source(info, ic, data_source_id)
        user = _require_user(info)

        with gql_change_operation(info, ic, action='dataset.data_source.update'):
            references = DatasetSourceReference.objects.filter(data_source=data_source).values_list(
                'dataset_id',
                'data_point__dataset_id',
            )
            affected_dataset_ids = {dataset_id or point_dataset_id for dataset_id, point_dataset_id in references}
            before = InstanceEditorMutation._data_source_snapshot(data_source)
            update_fields: list[str] = []
            if is_maybe_set(input.name):
                data_source.name = input.name.value
                update_fields.append('name')
            if is_maybe_set(input.edition):
                data_source.edition = input.edition.value
                update_fields.append('edition')
            if is_maybe_set(input.authority):
                data_source.authority = input.authority.value
                update_fields.append('authority')
            if is_maybe_set(input.description):
                data_source.description = input.description.value
                update_fields.append('description')
            if is_maybe_set(input.url):
                data_source.url = input.url.value
                update_fields.append('url')
            data_source.last_modified_by = user
            update_fields.extend(['last_modified_by', 'last_modified_at'])
            data_source.save(update_fields=update_fields)
            record_change(
                data_source,
                action='dataset.data_source.update',
                before=before,
                after=InstanceEditorMutation._data_source_snapshot(data_source),
            )
            for dataset in Dataset.objects.filter(pk__in=affected_dataset_ids).order_by('pk'):
                refresh_dataset_materialization(dataset, user=user)
        return data_source

    @gql.mutation(description='Delete a DataSource. Fails if still referenced.')
    @staticmethod
    def delete_data_source(
        info: gql.Info,
        root: sb.Parent[Me],
        data_source_id: sb.ID,
    ) -> DeletePayload:
        ic = root.instance
        data_source = InstanceEditorMutation._get_data_source(info, ic, data_source_id)
        data_source.ensure_gql_action_allowed(info, 'delete')

        with gql_change_operation(info, ic, action='dataset.data_source.delete'):
            record_change(
                data_source,
                action='dataset.data_source.delete',
                before=InstanceEditorMutation._data_source_snapshot(data_source),
                after=None,
            )
            try:
                data_source.delete()
            except ProtectedError as exc:
                raise ValidationError(
                    'Cannot delete a DataSource that is still referenced. Remove the references first.',
                ) from exc
        return DeletePayload(ok=True)

    # -- Dataset mutations -----------------------------------------------------

    @staticmethod
    def _dataset_snapshot(ds: Any) -> dict[str, Any]:
        """Lightweight snapshot of a Dataset (and its 1:1 schema identity) for change tracking."""
        schema = ds.schema
        return {
            'uuid': str(ds.uuid),
            'identifier': ds.identifier,
            'schema_uuid': str(schema.uuid) if schema is not None else None,
            'name': schema.name if schema is not None else None,
            'i18n': dict(schema.i18n or {}) if schema is not None else {},
        }

    @staticmethod
    def _get_dataset(info: gql.Info, ic: InstanceConfig, dataset_id: UUID, for_action: Any = 'change') -> Dataset:
        return get_or_error(
            info,
            Dataset.objects.get_queryset().for_instance_config(ic).select_related('schema'),
            uuid=str(dataset_id),
            for_action=for_action,
        )

    @staticmethod
    def _ensure_dataset_identifier_free(
        info: gql.Info,
        ic: InstanceConfig,
        identifier: str,
        *,
        exclude_pk: int | None = None,
    ) -> None:
        qs = Dataset.objects.filter(scope_content_type=_instance_ct(ic), scope_id=ic.pk, identifier=identifier)
        if exclude_pk is not None:
            qs = qs.exclude(pk=exclude_pk)
        if qs.exists():
            raise GraphQLValidationError(
                info,
                f'Dataset with identifier "{identifier}" already exists in instance "{ic.identifier}"',
            )

    @gql.mutation(
        description='Create a new dataset (with its own schema) in this instance.',
        graphql_type=Annotated['DatasetType', sb.lazy('datasets.graphql.types')],
    )
    @staticmethod
    def create_dataset(
        info: gql.Info,
        root: sb.Parent[Me],
        input: CreateDatasetInput,
    ) -> Any:
        ic = root.instance
        # The dataset's own policy inherits from the schema, which is created
        # here too — schema creation is the meaningful permission gate.
        if not DatasetSchema.gql_create_allowed(info, None):
            raise PermissionDeniedError(info, 'Permission denied for create')
        user = _require_user(info)

        selected_schema = _select_dataset_schema(info, ic, input)

        ct = _instance_ct(ic)
        if input.identifier:
            InstanceEditorMutation._ensure_dataset_identifier_free(info, ic, input.identifier)

        dim_scopes: list[DimensionScope] = []
        for dim_uuid in input.dimensions:
            scope = dimension_scopes(ic).filter(dimension__uuid=dim_uuid).select_related('dimension').first()
            if scope is None:
                raise NotFoundError(info, f'Dimension "{dim_uuid}" not found in instance "{ic.identifier}"')
            dim_scopes.append(scope)

        with gql_change_operation(info, ic, action='dataset.create'):
            name, name_i18n = get_modeltrans_attrs_from_str(input.name, 'name', ic.primary_language)
            schema = selected_schema
            if schema is None:
                schema = DatasetSchema.objects.create(name=name, i18n=name_i18n)
                DatasetSchemaScope.objects.create(schema=schema, scope_content_type=ct, scope_id=ic.pk)
                try:
                    for metric_input in input.metrics:
                        create_metric_row(schema, metric_input, ic.primary_language)
                except ValidationError as exc:
                    raise GraphQLValidationError(info, '; '.join(exc.messages)) from exc
                for idx, dim_scope in enumerate(dim_scopes):
                    DatasetSchemaDimension.objects.create(schema=schema, dimension=dim_scope.dimension, order=idx)
            dataset = Dataset.objects.create(
                schema=schema,
                uuid=input.id or uuid4(),
                identifier=input.identifier or None,
                scope_content_type=ct,
                scope_id=ic.pk,
                created_by=user,
                last_modified_by=user,
            )
            record_change(
                dataset,
                action='dataset.create',
                before=None,
                after=InstanceEditorMutation._dataset_snapshot(dataset),
            )
            refresh_dataset_materialization(dataset, user=user)
        return DatasetType.from_model(dataset)

    @gql.mutation(
        description='Update a dataset (rename it or change its identifier).',
        graphql_type=Annotated['DatasetType', sb.lazy('datasets.graphql.types')],
    )
    @staticmethod
    def update_dataset(
        info: gql.Info,
        root: sb.Parent[Me],
        input: UpdateDatasetInput,
    ) -> Any:
        ic = root.instance
        dataset = InstanceEditorMutation._get_dataset(info, ic, input.dataset_id)
        schema = dataset.schema

        if not is_maybe_set(input.identifier) and not is_maybe_set(input.name):
            return DatasetType.from_model(dataset)

        if is_maybe_set(input.identifier) and input.identifier.value:
            InstanceEditorMutation._ensure_dataset_identifier_free(
                info,
                ic,
                input.identifier.value,
                exclude_pk=dataset.pk,
            )

        with gql_change_operation(info, ic, action='dataset.update'):
            before = InstanceEditorMutation._dataset_snapshot(dataset)
            if is_maybe_set(input.identifier):
                dataset.identifier = input.identifier.value
                dataset.save(update_fields=['identifier'])
            if is_maybe_set(input.name) and schema is not None:
                if (
                    schema.datasets.exclude(pk=dataset.pk).exists()
                    or schema.scopes.filter(
                        scope_content_type=ContentType.objects.get_for_model(Framework),
                    ).exists()
                ):
                    raise GraphQLValidationError(info, 'Renaming a shared schema through a dataset is not allowed')
                # queryset.update() rather than save(): DatasetSchema is a
                # ClusterableModel, whose save() can revert i18n edits.
                DatasetSchema.objects.filter(pk=schema.pk).update(name=input.name.value)
                schema.refresh_from_db()
            record_change(
                dataset,
                action='dataset.update',
                before=before,
                after=InstanceEditorMutation._dataset_snapshot(dataset),
            )
        return DatasetType.from_model(dataset)

    @gql.mutation(
        description=(
            'Delete a dataset and its schema. Refused while a node input port is bound to the dataset '
            'or a published instance revision pins it. When the dataset has data points, the mutation '
            "fails with error code 'dataset_has_data_points' unless `force` is true, in which case "
            'the data points are deleted along with the dataset.'
        ),
    )
    @staticmethod
    def delete_dataset(
        info: gql.Info,
        root: sb.Parent[Me],
        dataset_id: UUID,
        force: bool = False,
    ) -> DeletePayload:
        ic = root.instance
        dataset = InstanceEditorMutation._get_dataset(info, ic, dataset_id, for_action='delete')

        if (
            dataset.node_input_bindings.exists()
            or dataset.nodes_edges.exists()
            or InputPortBindingReference.objects.filter(dataset=dataset).exists()
        ):
            raise GraphQLValidationError(
                info,
                'The dataset is bound to a node input port; remove the binding first',
                code='dataset_in_use',
            )
        if dataset.instance_revision_pins.exists():
            raise GraphQLValidationError(
                info,
                'The dataset is pinned by a published instance revision and cannot be deleted',
                code='dataset_pinned',
            )
        data_point_count = dataset.data_points.count()
        if data_point_count and not force:
            raise GraphQLValidationError(
                info,
                f'The dataset has {data_point_count} data points; pass force: true to delete them as well',
                code='dataset_has_data_points',
            )

        schema = dataset.schema
        with gql_change_operation(info, ic, action='dataset.delete'):
            before = InstanceEditorMutation._dataset_snapshot(dataset)
            before['data_point_count'] = data_point_count
            record_change(dataset, action='dataset.delete', before=before, after=None)
            dataset.delete()

            if (
                schema is not None
                and not schema.datasets.exists()
                and not schema.scopes.filter(
                    scope_content_type=ContentType.objects.get_for_model(Framework),
                ).exists()
            ):
                schema.delete()
        return DeletePayload(ok=True)


@sb.type
class SetInstanceLockedResult:
    instance_id: sb.ID
    is_locked: bool


@sb.type
class ModelEditorMutation:
    @gql.mutation(description='Set whether an instance is locked for end-user mutations')
    @staticmethod
    def set_instance_locked(info: gql.Info, instance_id: sb.ID, is_locked: bool) -> SetInstanceLockedResult:
        ic = InstanceConfig.objects.qs.by_all_identifiers(str(instance_id)).first()
        if ic is None:
            raise GraphQLError(f'Instance "{instance_id}" not found')

        user = user_or_none(info.context.user)
        if user is None or not ic.permission_policy().user_can_set_lock(user, ic):
            raise PermissionDeniedError(info, 'Permission denied for instance lock')

        if ic.is_locked != is_locked:
            ic.is_locked = is_locked
            ic.save(update_fields=['is_locked'])
            ic.notify_change()

        return SetInstanceLockedResult(instance_id=sb.ID(str(ic.identifier)), is_locked=ic.is_locked)

    @sb.field(description='Edit the nodes and edges of an instance')
    @staticmethod
    def instance_editor(
        info: gql.Info,
        instance_id: sb.ID,
        version: Annotated[
            UUID | None,
            sb.argument(
                description=(
                    'Optimistic-locking token — the `draftHeadToken` observed at read time. '
                    'Editing mutations rejected with a stale-version error if the head has advanced. '
                    'Optional during rollout; will become required once clients migrate.'
                ),
            ),
        ] = None,
    ) -> InstanceEditorMutation:
        # Not `_get_instance_config`, which requires `change`: contributors have less.
        ic = _find_instance_config(instance_id)
        access = editor_access(user_or_none(info.context.user), ic)
        if access is None:
            # Raises with the reason where there is one, such as a locked instance.
            ic.ensure_gql_action_allowed(info, 'change')
            raise PermissionDeniedError(info, 'Model editor access denied', code='permission_denied')
        if ic.config_source != 'database':
            raise GraphQLError('Cannot edit YAML-sourced instances')
        # Stash the expected version on the context so child mutations can
        # read it through ``gql_change_operation``. Directive-level
        # `@instance(version: ...)` callers set this too; last-writer-wins
        # when both are present.
        if version is not None:
            info.context.expected_version = version
        return InstanceEditorMutation(instance=ic, editor_access=access)
