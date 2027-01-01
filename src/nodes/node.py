import math
import typing
from collections import defaultdict

# import warnings
from contextlib import nullcontext
from dataclasses import dataclass
from enum import Enum
from typing import Any, ClassVar, Literal, Self, overload

import strawberry as sb
from django.utils.translation import gettext_lazy as _

import networkx as nx
import numpy as np
import pandas as pd
import pint_pandas
from polars.datatypes.group import INTEGER_DTYPES, NUMERIC_DTYPES
from rich import print as pprint

from kausal_common.deployment import env_bool
from kausal_common.i18n.pydantic import get_modeltrans_attrs_from_str

from paths.const import NODE_CALC_OP
from paths.identifiers import validate_identifier

from common import polars as ppl
from common.utils import hash_unit
from datasets.runtime import Dataset, JSONDataset
from nodes.constants import (
    DEFAULT_METRIC,
    FORECAST_COLUMN,
    NODE_COLUMN,
    UNCERTAINTY_COLUMN,
    VALUE_COLUMN,
    YEAR_COLUMN,
    ensure_known_quantity,
    get_quantity_icon,
)
from nodes.constraints.port_roles import PortRoleInferenceResult
from nodes.defs.binding_def import DatasetBindingDef, EdgeBindingDef
from nodes.defs.transform_def import FilterColumnOp, FlattenTransformation
from nodes.goals import NodeGoals
from nodes.hooks import apply_hooks
from nodes.kept_categories import KEEP_CATEGORIES_TAG, describe_dropped, dropped_rows
from nodes.metric import DimensionalMetric
from nodes.pipeline.compare import compare_node_with_lowered_pipeline
from nodes.runtime_input import RuntimeInputPort
from nodes.transforms import PipelineEnv, apply_port_transformations, filter_column_criterion
from nodes.uncertainty.parameters import parameter_factors, sample_parameter_values, uncertain_parameters_read_by
from nodes.uncertainty.sample_frames import sample_columns, slice_samples, stack_samples
from nodes.uncertainty.sampling import AllSamples
from params.base import ParameterWithUnit

from .debug import plot_node_output, print_node_output
from .edges import Edge
from .exceptions import NodeComputationError, NodeError, NodeMissingDefaultUnitError
from .node_cache import NodeHasher
from .units import Quantity, Unit, unit_registry

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Collection, Container, Iterator, Sequence
    from contextlib import AbstractContextManager
    from uuid import UUID

    import loguru
    from rich.repr import RichReprResult
    from sentry_sdk.traces import Span

    from kausal_common.i18n.pydantic import I18nString, I18nStringInstance, TranslatedString

    from paths.identifiers import MixedCaseIdentifier, NodeIdentifier

    from common.cache import CacheResult
    from nodes.constraints.rules import AnyShapeRule
    from nodes.defs.binding_def import AnyPortBindingDef
    from nodes.defs.node_defs import NodeKind, NodeSpec
    from nodes.defs.port_def import InputPortDeclaration, InputPortDef, OutputPortDeclaration
    from nodes.gpc import DatasetNode
    from nodes.hooks import ActionHook
    from nodes.instance_graph import NodeMeta
    from nodes.instance_loader import ConfigLocation
    from nodes.instance_serialization import NodeSnapshot
    from nodes.runtime_input import RuntimeInputBinding
    from nodes.visualizations import NodeVisualizations, VisualizationNodeDimension
    from params import Parameter

    from .context import Context
    from .dimensions import Dimension
    from .models import NodeConfig
    from .scenario import Scenario

import polars as pl


@sb.enum
class NodeStatus(Enum):
    """
    Health of a node within a single (per-request, ephemeral) computation graph.

    See ``docs/architecture/fault-tolerance.md``. Within one request a node's
    status only ever moves toward failure (see ``Node.mark_status``); a fresh
    graph is built per request, so a node fixed by the user "recovers" simply by
    being re-evaluated from scratch in the next request.
    """

    OK = 'ok'
    DEGRADED = 'degraded'
    """Produced output, but from a partial input set (a tolerant node dropped a failed/unavailable input)."""
    INCOMPLETE = 'incomplete'
    """Not enough inputs wired to compute — mid-construction, not an error."""
    FAILED = 'failed'
    """Construction or computation failed; no usable output."""


# Severity ordering for the monotonic status transition (higher = worse).
_NODE_STATUS_SEVERITY: dict[NodeStatus, int] = {
    NodeStatus.OK: 0,
    NodeStatus.DEGRADED: 1,
    NodeStatus.INCOMPLETE: 2,
    NodeStatus.FAILED: 3,
}


@sb.enum
class NodeErrorPhase(Enum):
    """The phase in which a node-level error occurred (reported to the editor)."""

    INITIALIZATION = 'initialization'
    COMPUTATION = 'computation'


@dataclass
class NodeStatusError:
    """A structured problem recorded at a node, surfaced via ``NodeEditorFields``."""

    phase: NodeErrorPhase
    message: str


DEBUG_NODE_EXCEPTIONS = env_bool('DEBUG_NODE_EXCEPTIONS', default=False)


def _failure_message(e: Exception) -> str:
    # A wrapping NodeError says where; the reason is in its cause.
    return f'{e}: {e.__cause__}' if isinstance(e, NodeError) and e.__cause__ is not None else str(e)


def post_mortem_possibly(e: Exception):
    global DEBUG_NODE_EXCEPTIONS  # noqa: PLW0603
    if DEBUG_NODE_EXCEPTIONS:
        from kausal_common.debugging import post_mortem

        # post_mortem() only once
        DEBUG_NODE_EXCEPTIONS = False
        post_mortem(e)


class NodeMetric:
    """
    Represents a metric for a node in the calculation graph.

    NodeMetric defines the measurement characteristics of a node's output, including
    its unit of measurement, physical quantity type, and identification information.

    Attributes:
        id (MixedCaseIdentifier): Unique identifier for the metric
        column_id (str): Column name in the node's output DataFrame
        unit (Unit): Unit of measurement for the metric (e.g. 'MWh/a')
        quantity (str): Type of quantity being measured (e.g. 'energy')
        label (I18nString | None): Optional internationalized label for the metric
        default_unit (str | Unit): Unit of measurement passed as a string.
            If it is a string, it is parsed at a later point in initialization
            using the context's unit registry.

    Methods:
        calculate_hash: Generates a unique hash for the metric configuration

    """

    id: MixedCaseIdentifier  # FIXME: Convert to Identifier
    column_id: str
    unit: Unit
    quantity: str
    label: I18nString | None
    default_unit: str | Unit

    # __slots__ = ('id', 'unit', 'quantity', 'default_unit', 'label', 'column_id')

    def __init__(
        self,
        unit: str | Unit,
        quantity: str,
        id: str | None = None,
        label: I18nString | None = None,
        column_id: str | None = None,
    ):
        if id is not None:
            self.id = validate_identifier(id, mixed=True)
        if isinstance(unit, Unit):
            self.unit = unit
        else:
            self.unit = unit_registry.parse_units(unit)
        self.default_unit = unit
        ensure_known_quantity(quantity)
        self.quantity = quantity
        self.label = label
        if column_id is not None:
            self.column_id = validate_identifier(column_id, mixed=True)
        else:
            self.column_id = None  # type: ignore

    def __rich_repr__(self) -> RichReprResult:
        yield 'id', self.id
        yield 'column_id', self.column_id
        yield 'unit', str(self.unit)
        yield 'quantity', self.quantity
        yield 'label', self.label

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Self:
        """Create a NodeMetric instance from a configuration dictionary."""
        return cls(
            unit=config['unit'],
            quantity=config['quantity'],
            id=config['id'],
            label=None,
            column_id=config.get('column_id'),
        )

    def copy(self) -> NodeMetric:
        """Create a deep copy of the NodeMetric instance."""
        unit = getattr(self, 'unit', self.default_unit)
        return NodeMetric(unit=unit, quantity=self.quantity, id=self.id, label=self.label, column_id=self.column_id)

    def populate_unit(self, context: Context):
        """Initialize the unit attribute using the context's unit registry."""

        unit = self.default_unit
        if isinstance(unit, Unit):
            self.unit = unit
        else:
            self.unit = context.unit_registry.parse_units(unit)

    def calculate_hash(self) -> bytes:
        s = '%s:%s:%s' % (self.id, self.quantity, self.column_id)
        return s.encode('utf-8') + hash_unit(self.unit)

    def ensure_output_unit(self, node: Node, s: pd.Series, input_node: Node | None = None):
        if hasattr(s, 'pint'):
            s_u: Unit = s.pint.u
            if self.unit.dimensionality != s_u.dimensionality:
                if input_node is not None:
                    node_str = ' from node %s' % input_node.id
                else:
                    node_str = ''
                raise NodeError(
                    node,
                    'Series with type %s%s is not compatible with %s'
                    % (
                        s_u,
                        node_str,
                        self.unit,
                    ),
                )
            # Units match exactly
            if s_u == self.unit:
                return s
            s_pt = pint_pandas.PintType(s_u)
            values_type = s.pint.m.dtype
        else:
            s_pt = None
            values_type = s.dtype

        if values_type not in (np.float64, np.float32):
            s = s.astype(np.float64)
            if s_pt is not None:
                s = s.astype(s_pt)

        node_pt = pint_pandas.PintType(self.unit)
        s = s.astype(node_pt)
        return s


@dataclass(frozen=True)
class InputPortMultiplicityHint:
    """Export-time hint for whether a runtime input can be represented as a multi port."""

    multi: bool = False
    group: str | None = None
    role: str | None = None
    """The class port role the grouped multi port carries, persisted as ``InputPortDef.role``."""


class Node:
    """
    Represents a node in the calculation graph.

    Nodes are the fundamental building blocks of the calculation model, representing
    data transformations, calculations, or data sources. Each node can have multiple
    inputs and outputs, and maintains its own metrics and parameters.

    The inputs can be datasets, other nodes, or parameters.
    """

    id: NodeIdentifier
    'Identifier of the Node instance.'

    database_id: int | None
    'The database row that corresponds to this Node instance.'

    db_obj: NodeConfig | None
    'The Django object for this Node Instance'

    source_snapshot: NodeSnapshot | None
    'The selected draft or published state from which this node was built.'

    _spec: NodeSpec | None
    kind: NodeKind

    name: I18nStringInstance
    'Human-readable label for the Node instance.'

    short_name: I18nStringInstance | None
    'Shortened label for the node'

    # Description for the Node instance
    #
    # This gets mapped to NodeType.short_description in the GraphQL schema and
    # wrapped in a <p> tag.
    description: I18nStringInstance | None
    'Long description for the node'

    # if the node has an established visualisation color
    color: str | None
    'Color for the node in visualizations'

    # order comes from NodeConfig
    order: int | None = None
    'Order of the node in visualizations'

    is_visible: bool = True
    'If the node should be visible in visualizations'

    is_editable: bool | None = None
    'Whether YAML explicitly declares the node editable'

    is_outcome: bool = False
    'If the node is classified as a key outcome for the model'

    # optional grouping information for nodes
    node_group: str | None = None
    'Grouping information for the node (e.g. "transport" or "buildings")'

    unit: Unit | None
    """Unit of measurement for the node's output. Applies only to single-metric nodes."""

    default_unit: ClassVar[str]
    'Default unit for the node class (defined as a class variable)'

    dataset_ports_take_output_unit: ClassVar[bool] = True
    """Whether a dataset input port declared in YAML without a unit takes the node's output unit.

    Off for a class that reads only whether its inputs have values, not what they are: its ports
    then have no unit and accept any.
    """

    interpolates_input_datasets_by_default: ClassVar[bool] = False
    """Whether a dataset bound to this class has year gaps filled unless the binding opts out.

    Off for the historical classes, which interpolate only when asked; on for the rebuilt
    ones, where it is the sane default and `interpolate: false` is the explicit exception.
    See ``docs/plans/additive-multiplicative-modernization.md``."""

    uses_framework_measure_data: ClassVar[bool] = False
    """Whether this class's input datasets are overlaid with framework measure datapoints.

    Effective only when the instance is framework-configured; declared by the
    class (rather than switched on concrete types in the loader) so the dataset
    semantics live with the node class that defines them."""

    output_is_baseline_delta: ClassVar[bool] = False
    """Whether this class's output is change from the baseline year rather than a level.

    Declared by the class (rather than switched on concrete types in a consumer) so the
    arithmetic and the claim about it cannot drift apart. A consumer that reads the output
    as an absolute figure has to know the difference: a delta presented as a level is wrong
    by the whole baseline. See ``MeasureType._get_placeholder_df``, which withholds a value
    it cannot present honestly."""

    input_port_declarations: ClassVar[tuple[InputPortDeclaration, ...]] = ()
    output_port_declarations: ClassVar[tuple[OutputPortDeclaration, ...]] = ()
    """Semantic role declarations shared by future get_input() and shape_rules()."""

    consumes_all_inputs_through_ports: ClassVar[bool] = False
    """
    Whether every input this class reads arrives through a declared port.

    Declaring ports is not the same claim. A part-migrated class can read some
    roles through ports while other inputs still reach it through
    ``input_dataset_instances``, ``get_input_node()`` or a parameter path such
    as ``replace_output_using_input_dataset`` — for those, a binding with no
    resolved port role is still consumed and nothing is lost.

    Set this only once the class's compute reads *nothing* the legacy way. The
    loader then treats an unresolved binding on this class as a fault rather
    than silently dropping it, because for such a class the drop is real. It is
    the per-class completion marker for the input-port migration; see
    docs/plans/node-input-port-runtime-migration.md.
    """

    legacy_fixed_dataset_input_role: ClassVar[str | None] = None
    """Temporary role for inline historical/forecast values absent from InstanceGraph."""

    legacy_input_port_roles_by_tag: ClassVar[dict[str, str]] = {}
    """Migration-only mapping from binding tags to declared semantic input roles."""

    legacy_input_port_roles_by_quantity: ClassVar[dict[str, str]] = {}
    """Migration-only mapping from a legacy port quantity to a declared role."""

    legacy_input_port_roles_by_source_metric: ClassVar[dict[str, str]] = {}
    """
    Migration-only mapping from the bound source metric column to a declared role.

    For a class that used to read several named columns of one source output
    (``triggered`` and ``compliant`` of an action, ``currency`` and ``term`` of a cost),
    the graph already carries one port per source metric, so the column name the old
    computation indexed by is the role selector. Consulted after tags and before
    quantity, and only where every binding on the port agrees on the column.
    """

    legacy_untagged_dataset_input_role: ClassVar[str | None] = None
    """Migration-only role for otherwise unclassified dataset bindings."""

    legacy_untagged_input_role: ClassVar[str | None] = None
    """Migration-only final fallback role for an anonymous legacy port."""

    legacy_edge_role_fanout: ClassVar[tuple[str, ...]] = ()
    """
    Roles one legacy edge may fill at once, each of which needs its own port.

    A legacy edge tagged with several of these (``tags: [removing, inserting]``) is one
    binding where the contract wants one per role. The parser expands it into a port per
    matching role and writes the role onto each, so what the tags used to mean becomes
    explicit configuration. Declaring a role here is a statement that the two quantities
    are genuinely distinct and merely happen to share a source in existing models; roles
    that are always the same thing belong in one port instead.

    Migration-only, like the other ``legacy_`` hooks: it exists to give old configurations
    the shape a new one would be authored with, and goes away with the tags.
    """

    supports_authored_ports: ClassVar[bool] = False
    """
    Whether the editor may add free-form input ports on instances of this class.

    True for classes whose algebra is instance-authored (formula, pipeline):
    their ports are authored artifacts referenced by the formula/operations,
    not instances of class-declared roles.
    """

    quantity: str | None
    """Physical quantity of the node's output (e.g. "energy" or "emissions")"""

    minimum_year: int | None
    'Minimum allowed year for the node. All output before this year is filtered out.'

    allow_nulls: bool
    'If the node allows null values in the output'

    status: NodeStatus | None
    'Health status within the current (per-request) computation graph; None until evaluated.'

    status_errors: list[NodeStatusError]
    'Structured problems recorded at this node (own errors only, not inherited cascades).'

    failure_origins: list[Node]
    """
    Upstream nodes whose own failure this node inherits, in the order met: the root of a cascade
    that failed this node, or an input a tolerant node computed without. Empty for an own failure.
    """

    tags: set[str]
    'Tags to differentiate between multiple input/output nodes'

    output_metrics: dict[str, NodeMetric] = {}
    """Units and quantities for the node's output (for single-metric and multi-metric nodes)"""

    output_dimensions: dict[str, Dimension]
    "The dimensions that this node's output will contain."

    output_dimension_ids: list[str] = []
    "References to the dimensions that this node's output will contain (typically set in a class)."

    input_dimensions: dict[str, Dimension]
    "The dimensions that this node's input must contain."

    input_dimension_ids: list[str] = []
    "References to the dimensions that this node's input must contain (typically set in a class)."

    explanation: str | I18nString = 'Text about the node class missing.'  # FIXME Remove attribute as redundant
    'Textual explanation about what the node computes (typicallly set in a class).'

    # set if this node has a specific goal for the simulation target year
    goals: NodeGoals | None
    "Set if there are official, future goals for the node's output."

    visualizations: NodeVisualizations | None = None
    """
    Specific visualizations for the node.

    These are considered to illustrate especially well the upstream causalities
    affecting the node's output.
    """

    input_datasets: list[str]
    'List of input dataset identifiers for the node.'
    input_dataset_instances: list[Dataset]
    'List of input dataset instances for the node.'

    edges: list[Edge]
    'List of edges that connect this node to other nodes, both input and output.'

    hooks: list[ActionHook]
    'Actions acting on this node: their outputs are added to what this node computes (see `nodes.hooks`).'

    hook_targets: list[ActionHook]
    'For an action, the nodes it acts on.'

    runtime_input_bindings: tuple[RuntimeInputBinding, ...]
    """Graph-defined inputs paired with request-local sources, ordered by binding position."""
    runtime_node_meta: NodeMeta | None

    global_parameters: list[str] = []
    "List of identifiers for global parameters that affect the node's output."

    parameters: dict[str, Parameter[Any]]
    'Parameters with their values.'

    allowed_parameters: ClassVar[Sequence[Parameter[Any]]]

    'All allowed parameters for this node class.'

    vectorised: ClassVar[bool] = False
    """
    Whether `compute()` gives the right result when its inputs hold sample vectors.

    In an `AllSamples` Monte Carlo run, a node that is not vectorised but reads sample vectors
    is computed once per sample, each time reading only that sample (`Context.sample_slice`),
    and the results are stacked. That is always right and as slow as a loop over samples; a
    class is marked vectorised once every operation it uses has been shown to handle vectors.

    The flag is not inherited: a subclass is vectorised only if it says so itself, because it
    may compute differently from its parent.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if 'vectorised' not in cls.__dict__:
            cls.vectorised = False

    _baseline_values: ppl.PathsDataFrame | None
    'Cached output for the node in the baseline scenario.'

    _last_historical_year: int | None
    "Cached last historical year for in the node's output."

    context: Context
    'Computation context.'

    hasher: NodeHasher
    'Cache helper for the node.'

    logger: loguru.Logger
    'Logger for the node.'

    debug: bool = False
    'If debug mode is enabled for the node. Will print extra debug information.'

    disable_cache: bool = False
    'If caching should be disabled for this node. Used for debugging.'

    config_location: ConfigLocation | None = None
    """Location of the node configuration in a YAML file"""

    DEFAULT_OPERATIONS = 'multiply,add'
    'Ordering of operations. Relevant for basket explanations.'

    def __post_init__(self): ...

    def finalize_init(self) -> None:
        """
        Customizate and validate the node spec after the node graph is fully configured.

        Nothing to do in the generic case, might be implemented by subclasses.
        """

    @property
    def single_metric_unit(self) -> Unit:
        if self.unit is None:
            raise NodeMissingDefaultUnitError(self)
        return self.unit

    def _init_metrics(  # noqa: C901, PLR0912
        self,
        unit: Unit | None,
        quantity: str | None,
        output_metrics: dict[str, NodeMetric] | None = None,
    ) -> None:
        if output_metrics is not None:
            self.output_metrics = {metric_id: metric.copy() for metric_id, metric in output_metrics.items()}
        else:
            self.output_metrics = self.__class__.output_metrics.copy()
        if self.output_metrics:
            for met_id, met in self.output_metrics.items():
                met.populate_unit(self.context)
                met.id = validate_identifier(met_id, mixed=True)

            if len(self.output_metrics) == 1:
                # Single-metric node
                metric = next(iter(self.output_metrics.values()))
                self.unit = metric.unit
                self.quantity = metric.quantity
                if not metric.column_id:
                    metric.column_id = VALUE_COLUMN
            else:
                self.unit = None
                self.quantity = None
                for met_id, met in self.output_metrics.items():
                    if not met.column_id:
                        met.column_id = met_id
        else:
            quantity = quantity or getattr(self, 'quantity', None)
            if quantity is None:
                raise NodeError(self, 'Must provide quantity')
            ensure_known_quantity(quantity)
            self.quantity = quantity
            self.unit = unit
            if unit is None:
                raise NodeError(self, 'Attempting to initialize node without a unit')
            # Create the default metric automatically for now
            self.output_metrics[DEFAULT_METRIC] = NodeMetric(
                unit,
                self.quantity,
                id=DEFAULT_METRIC,
                column_id=VALUE_COLUMN,
            )

        metric_cols = set()
        for metric in self.output_metrics.values():
            if metric.column_id in metric_cols:
                raise NodeError(self, 'Duplicate metric column IDs: %s' % metric.column_id)
            metric_cols.add(metric.column_id)

    def _init_dimensions(
        self,
        class_dims: dict[str, Dimension],
        arg_dims: list[str] | None,
        class_dim_ids: list[str],
    ) -> dict[str, Dimension]:
        dims = class_dims.copy()

        for dim_id, dim in dims.items():
            if not dim.is_internal and dim_id is not UNCERTAINTY_COLUMN:
                raise NodeError(self, 'Dimensions defined in class can only be internal ones')
            if dim_id in self.context.dimensions and dim_id is not UNCERTAINTY_COLUMN:
                raise NodeError(self, 'Internal dimension is also a global one')

        if arg_dims and class_dim_ids:
            if set(arg_dims) != set(class_dim_ids):
                raise NodeError(
                    self,
                    'Invalid dimensions supplied: %s; expecting: %s' % (', '.join(arg_dims), ', '.join(class_dim_ids)),
                )
        elif class_dim_ids:
            arg_dims = class_dim_ids

        if not arg_dims:
            return dims

        for dim_id in arg_dims:
            d = self.context.dimensions.get(dim_id)
            if not d:
                raise NodeError(self, 'Dimension %s not found' % dim_id)
            dims[dim_id] = d
        return dims

    def __init__(  # noqa: PLR0913, PLR0915, PLR0917
        self,
        id: str,
        context: Context,
        name: I18nStringInstance,
        short_name: I18nStringInstance | None = None,
        unit: Unit | None = None,
        quantity: str | None = None,
        minimum_year: int | None = None,
        description: I18nStringInstance | None = None,
        color: str | None = None,
        order: int | None = None,
        node_group: str | None = None,
        is_visible: bool = True,
        is_editable: bool | None = None,
        is_outcome: bool = False,
        target_year_goal: float | None = None,
        goals: dict[str, Any] | None = None,
        allow_nulls: bool = False,
        input_datasets: list[Dataset] | None = None,
        output_dimension_ids: list[str] | None = None,
        input_dimension_ids: list[str] | None = None,
        output_metrics: dict[str, NodeMetric] | None = None,
        config_location: ConfigLocation | None = None,
        spec: NodeSpec | None = None,
    ):
        self.id = validate_identifier(id)
        self.context = context

        self._init_metrics(unit, quantity, output_metrics)
        if input_datasets is None:
            input_datasets = []

        self.database_id = None
        self.db_obj = None
        self.source_snapshot = None
        self.name = name
        self.config_location = config_location
        self.node_group = node_group
        if self.name is None:  # pyright: ignore[reportUnnecessaryComparison]
            raise NodeError(self, 'Node has no name')
        self.short_name = short_name
        self.description = description
        self.color = color
        self.order = order
        self.is_visible = is_visible
        self.is_editable = is_editable
        self.is_outcome = is_outcome
        self.minimum_year = minimum_year
        self.default_operations = self.DEFAULT_OPERATIONS

        if goals is not None:
            self.goals = NodeGoals.model_validate(goals)
        elif target_year_goal is not None:
            is_main_goal = self.is_outcome
            self.goals = NodeGoals.model_validate(
                [dict(values=[dict(year=context.target_year, value=target_year_goal)], is_main_goal=is_main_goal)],
            )
        else:
            self.goals = None
        if self.goals is not None:
            self.goals.set_node(self)
        self.allow_nulls = allow_nulls

        self.input_dataset_instances = input_datasets
        self.edges = []
        self.hooks = []
        self.hook_targets = []
        self.runtime_input_bindings = ()
        self.runtime_node_meta = None
        self._baseline_values = None
        self.parameters = {}
        self.tags = set()
        self.status = None
        self.status_errors = []
        self.failure_origins = []

        kls = type(self)
        self.logger = context.log.bind(node=self.id, node_class='%s.%s' % (kls.__module__, kls.__qualname__))

        if not hasattr(self, 'global_parameters'):
            self.global_parameters = []
        else:
            # Copy the parameters so that the list can be mutated later
            self.global_parameters = list(self.global_parameters)

        if not hasattr(self, 'output_dimensions'):
            self.output_dimensions = {}
        self.output_dimensions = self._init_dimensions(
            self.output_dimensions,
            output_dimension_ids,
            self.output_dimension_ids,
        )

        if not hasattr(self, 'input_dimensions'):
            self.input_dimensions = {}
        self.input_dimensions = self._init_dimensions(
            self.input_dimensions,
            input_dimension_ids,
            self.input_dimension_ids,
        )

        self.hasher = NodeHasher(self)
        self._spec = spec

        # Call the subclass post-init method if it is defined
        if hasattr(self, '__post_init__'):
            self.__post_init__()

        super().__init__()

    @property
    def spec(self) -> NodeSpec:
        if self._spec is None:
            raise NodeError(self, 'Node has no spec')
        return self._spec

    @property
    def has_spec(self) -> bool:
        return self._spec is not None

    def _determine_kind(self) -> NodeKind:
        from nodes.actions.action import ActionNode
        from nodes.defs.node_defs import NodeKind
        from nodes.formula import FormulaNode

        if isinstance(self, ActionNode):
            return NodeKind.ACTION
        if isinstance(self, FormulaNode):
            return NodeKind.FORMULA
        return NodeKind.SIMPLE

    @classmethod
    def parameters_for_spec(cls, spec: NodeSpec) -> list[Parameter]:
        """Return authored parameters and any defaults the behavior synthesizes."""
        return list(spec.params)

    def add_parameter(self, param: Parameter[Any]) -> None:
        if param.local_id in self.parameters:
            msg = f'Local parameter {param.local_id} already defined for node {self.id}'
            raise Exception(msg)
        self.parameters[param.local_id] = param
        param.set_node(self)

    def notify_parameter_change(self, _param: Parameter[Any]):
        """Notify the node that an input parameter changed."""
        # Propagate change notification to downstream nodes
        self.hasher.mark_modified()

    def get_parameters(self):
        yield from self.parameters.values()

    @overload
    def get_parameter(self, local_id: str, *, required: Literal[True] = True) -> Parameter[Any]: ...

    @overload
    def get_parameter(self, local_id: str, *, required: Literal[False]) -> Parameter[Any] | None: ...

    @overload
    def get_parameter(self, local_id: str, *, required: bool) -> Parameter[Any] | None: ...

    def get_parameter(self, local_id: str, required: bool = True):
        """Get the parameter with the given local id from this node's parameters."""
        if local_id in self.parameters:
            return self.parameters[local_id]
        if required:
            raise NodeError(self, f'Local parameter {local_id} not found for node {self.id}')
        return None

    @overload
    def get_parameter_value(self, id: str, *, required: Literal[True] = True, units: Literal[True]) -> Quantity: ...

    @overload
    def get_parameter_value(self, id: str, *, required: Literal[False], units: Literal[True]) -> Quantity | None: ...

    @overload
    def get_parameter_value(self, id: str, *, required: Literal[False], units: Literal[False] = ...) -> object | None: ...

    @overload
    def get_parameter_value(self, id: str, *, required: bool = True, units: Literal[False] = False) -> object: ...

    @overload
    def get_parameter_value(self, id: str, *, required: bool, units: bool) -> object | None: ...

    def get_parameter_value(self, id: str, *, required: bool = True, units: bool = False) -> object | None:
        param = self.get_parameter(id, required=required)
        if param is None:
            return None
        if units:
            unit = param.get_unit()
            return param.value * unit
        return param.value

    @overload
    def get_typed_parameter_value[T](self, param_id: str, param_type: type[T], *, required: Literal[True] = True) -> T: ...

    @overload
    def get_typed_parameter_value[T](
        self,
        param_id: str,
        param_type: type[T],
        *,
        required: Literal[False] = False,
    ) -> T | None: ...

    @overload
    def get_typed_parameter_value[T](
        self,
        param_id: str,
        param_type: type[T],
        *,
        required: bool = True,
    ) -> T | None: ...

    def get_typed_parameter_value[T](self, param_id: str, param_type: type[T], *, required: bool = True) -> T | None:
        val = self.get_parameter_value(param_id, required=required)
        if val is not None:
            if type(val) is not param_type:
                raise NodeError(
                    self,
                    "Parameter '%s' is of invalid type (required %s, got %s)" % (param_id, param_type, type(val)),
                )
            assert isinstance(val, param_type)
        return val

    @overload
    def get_parameter_value_str(self, param_id: str, *, required: Literal[True] = True) -> str: ...

    @overload
    def get_parameter_value_str(self, param_id: str, *, required: Literal[False]) -> str | None: ...

    def get_parameter_value_str(self, param_id: str, *, required: bool = True) -> str | None:
        return self.get_typed_parameter_value(param_id, str, required=required)

    @overload
    def get_parameter_value_int(self, param_id: str, *, required: Literal[True] = True) -> int: ...
    @overload
    def get_parameter_value_int(self, param_id: str, *, required: Literal[False]) -> int | None: ...

    def get_parameter_value_int(self, param_id: str, *, required: bool = True) -> int | None:
        ret = self.get_parameter_value(param_id, required=required)
        if ret is None:
            return None
        if isinstance(ret, float):
            return int(ret)
        assert isinstance(ret, int)
        return ret

    @overload
    def get_parameter_value_float(self, param_id: str, *, required: bool = True, units: Literal[True]) -> Quantity: ...
    @overload
    def get_parameter_value_float(self, param_id: str, *, required: bool = True, units: Literal[False] = False) -> float: ...
    @overload
    def get_parameter_value_float(self, param_id: str, *, required: bool, units: bool) -> Quantity | float | None: ...

    def get_parameter_value_float(self, param_id: str, *, required: bool = True, units: bool = False) -> float | Quantity | None:
        ret = self.get_parameter_value(param_id, required=required, units=units)
        if ret is None:
            return None
        if isinstance(ret, Quantity):
            return ret
        if isinstance(ret, int):
            return float(ret)
        assert isinstance(ret, float)
        return ret

    @overload
    def get_global_parameter_value(self, id: str, *, required: Literal[True] = True, units: Literal[True]) -> Quantity: ...

    @overload
    def get_global_parameter_value(self, id: str, *, required: Literal[False], units: Literal[True]) -> Quantity | None: ...

    @overload
    def get_global_parameter_value(self, id: str, *, required: Literal[True] = True, units: Literal[False] = False) -> object: ...

    @overload
    def get_global_parameter_value(self, id: str, *, required: Literal[False], units: Literal[False] = ...) -> object | None: ...

    def get_global_parameter_value(self, id: str, *, required: bool = True, units: bool = False) -> object | None:
        if id not in self.global_parameters:
            if not required:
                return None
            raise NodeError(self, f'Attempting to access global parameter {id} which is not declared in the node definition')
        if units:
            param = self.context.get_parameter(id, required=required)
            if param is None:
                return None
            if not hasattr(param, 'unit'):
                raise NodeError(self, f'Parameter {id} does not support units')
            assert isinstance(param, ParameterWithUnit)
            assert param.unit is not None
            return param.value * param.unit
        return self.context.get_parameter_value(id, required=required)

    def set_parameter_value(self, local_id: str, value: object | None, _force: bool = False):
        # if force:  # FIXME if force, create this parameter
        #     self.parameters[local_id] = Parameter()
        if local_id not in self.parameters:
            raise NodeError(self, f'Local parameter {local_id} not found for node {self.id}')
        self.parameters[local_id].set(value)

    def get_input_datasets_pl(self, tag: str | None = None, exclude_tags: list[str] | None = None) -> list[ppl.PathsDataFrame]:
        dfs: list[ppl.PathsDataFrame] = []
        for ds in self.input_dataset_instances:
            if tag is not None and tag not in ds.tags:
                continue
            if exclude_tags is not None:
                exclude = False
                for etag in exclude_tags:
                    if etag in ds.tags:
                        exclude = True
                        break
                if exclude:
                    continue

            df = ds.get_copy()
            if df.paths.index_has_duplicates():
                print(df.paths.duplicated_index_rows())
                raise NodeError(self, 'Input dataset has duplicate index rows. See rows above.')
            assert isinstance(df, ppl.PathsDataFrame)
            dfs.append(df)

        return dfs

    def bind_runtime_inputs(self, bindings: Sequence[RuntimeInputBinding], *, node_meta: NodeMeta | None = None) -> None:
        """
        Attach the request-local projections of this node's graph bindings.

        A role's bindings go in the order the node declares their ports, and within a port by
        position. A position counts within its port only, and a binding's uuid is arbitrary,
        so neither may order bindings on different ports.
        """
        declared = {port.id: idx for idx, port in enumerate(node_meta.spec.input_ports)} if node_meta is not None else {}
        self.runtime_input_bindings = tuple(
            sorted(
                bindings,
                key=lambda binding: (
                    declared.get(binding.target_port_id, len(declared)) if binding.target_port_id is not None else len(declared),
                    binding.position,
                    str(binding.id),
                ),
            )
        )
        self.runtime_node_meta = node_meta

    def _check_input_declaration(self, port: InputPortDeclaration) -> None:
        if not any(declaration is port for declaration in self.input_port_declarations):
            raise NodeError(self, f'Input port {port.role!r} is not declared by {type(self).__name__}')

    def iter_input_bindings(self, port: InputPortDeclaration) -> Iterator[RuntimeInputBinding]:
        """Yield the bindings for a semantic input role in stable position order."""
        self._check_input_declaration(port)
        return (binding for binding in self.runtime_input_bindings if binding.port_role == port.role)

    def iter_input_ports(self, declaration: InputPortDeclaration) -> Iterator[RuntimeInputPort]:
        """Yield instantiated ports without collapsing a repeatable role into anonymous values."""
        self._check_input_declaration(declaration)
        bindings_by_port: defaultdict[UUID, list[RuntimeInputBinding]] = defaultdict(list)
        unassigned: list[RuntimeInputBinding] = []
        for binding in self.iter_input_bindings(declaration):
            if binding.target_port_id is None:
                unassigned.append(binding)
            else:
                bindings_by_port[binding.target_port_id].append(binding)

        meta = self.runtime_node_meta
        if meta is None:
            for port_id, bindings in bindings_by_port.items():
                yield RuntimeInputPort(
                    id=port_id,
                    role=str(declaration.role),
                    definition=None,
                    bindings=tuple(bindings),
                )
            for binding in unassigned:
                yield RuntimeInputPort(
                    id=binding.id,
                    role=str(declaration.role),
                    definition=None,
                    bindings=(binding,),
                )
            return

        definitions = meta.input_ports_for_role(str(declaration.role))
        if len(definitions) == 1 and unassigned:
            bindings_by_port[definitions[0].id].extend(unassigned)
            unassigned = []
        for definition in definitions:
            output = (
                meta.spec.output_port_by_id.get(definition.paired_output_port_id)
                if definition.paired_output_port_id is not None
                else None
            )
            yield RuntimeInputPort(
                id=definition.id,
                role=str(declaration.role),
                definition=definition,
                bindings=tuple(bindings_by_port.pop(definition.id, ())),
                paired_output=output,
            )
        for binding in unassigned:
            yield RuntimeInputPort(
                id=binding.id,
                role=str(declaration.role),
                definition=None,
                bindings=(binding,),
            )

    def require_input_port(self, port: RuntimeInputPort) -> ppl.PathsDataFrame:
        """Resolve one instantiated single-binding input port."""
        if not port.bindings:
            raise NodeError(self, f'Required input port {port.id} for role {port.role!r} has no binding')
        if len(port.bindings) != 1:
            raise NodeError(self, f'Input port {port.id} for role {port.role!r} has {len(port.bindings)} bindings, expected one')
        return self.resolve_input_binding(port.bindings[0])

    def resolve_input_binding(self, binding: RuntimeInputBinding) -> ppl.PathsDataFrame:
        """Resolve one runtime binding and attribute any failure to that binding."""
        if binding not in self.runtime_input_bindings:
            raise NodeError(self, f'Input binding {binding.id} is not attached to this node')
        try:
            return binding.get_value()
        except Exception as error:
            wrapped = NodeError(
                self,
                f'Input binding {binding.id} for role {binding.port_role!r} failed: {error}',
            )
            if isinstance(error, NodeError):
                wrapped.event_chain = [*error.event_chain, *wrapped.event_chain]
            raise wrapped from error

    def _note_unmatched_filters(self) -> None:
        """
        Record in the node's status each input that a filter allowed to match nothing left empty.

        The node computes on with the input empty, and the editor shows why it is empty. This
        runs after the computation rather than where inputs are read, because node classes read
        their datasets by several routes.
        """
        for binding in self.runtime_input_bindings:
            dataset = binding.source
            if not isinstance(dataset, Dataset):
                continue
            permissive = [op for op in dataset.transformations if isinstance(op, FilterColumnOp) and op.allow_no_match]
            if not permissive or not dataset.get_copy().is_empty():
                continue
            criteria = ' and '.join(f"'{op.column}' = {filter_column_criterion(op, self.context)}" for op in permissive)
            message = f"Dataset '{dataset.id}' has no rows for {criteria}, so this input is empty and counts as zero."
            if any(error.message == message for error in self.status_errors):
                continue
            self.mark_status(NodeStatus.DEGRADED, NodeStatusError(phase=NodeErrorPhase.COMPUTATION, message=message))

    def iter_inputs(self, port: InputPortDeclaration) -> Iterator[ppl.PathsDataFrame]:
        """Yield every value bound to a semantic input role in stable binding order."""
        self._check_input_declaration(port)
        bindings = tuple(self.iter_input_bindings(port))
        if not bindings and port.required:
            raise NodeError(self, f'Required input role {port.role!r} has no bindings')

        values = [self.resolve_input_binding(binding) for binding in bindings]
        return iter(values)

    def get_input(self, port: InputPortDeclaration) -> ppl.PathsDataFrame | None:
        """Resolve one semantic input, applying only its declared aggregation."""
        if (port.multi or port.repeatable) and port.aggregation is None:
            raise NodeError(self, f'Input role {port.role!r} delivers multiple values; use iter_inputs()')
        values = list(self.iter_inputs(port))
        if not values:
            return None
        if port.aggregation == 'sum':
            result = values[0]
            bindings = tuple(binding for binding in self.runtime_input_bindings if binding.port_role == port.role)
            for binding, value in zip(bindings[1:], values[1:], strict=True):
                try:
                    result = result.paths.add_with_dims(value, how='outer')
                except Exception as error:
                    raise NodeError(
                        self,
                        f'Could not sum binding {binding.id} for input role {port.role!r}: {error}',
                    ) from error
            return result
        if len(values) != 1:
            raise NodeError(self, f'Input role {port.role!r} has {len(values)} bindings, expected one')
        return values[0]

    def require_input(self, port: InputPortDeclaration) -> ppl.PathsDataFrame:
        """Resolve an input that is required by the current computation branch."""
        value = self.get_input(port)
        if value is None:
            raise NodeError(self, f'Input role {port.role!r} is required in this configuration')
        return value

    def get_input_datasets(self) -> list[pd.DataFrame]:
        dfs = self.get_input_datasets_pl()
        return [df.to_pandas() for df in dfs]

    @overload
    def get_input_dataset_pl(self, tag: str | None = None, *, required: Literal[False]) -> ppl.PathsDataFrame | None: ...

    @overload
    def get_input_dataset_pl(self, tag: str | None = None, required: Literal[True] = True) -> ppl.PathsDataFrame: ...

    @overload
    def get_input_dataset_pl(self, tag: str | None = None, required: bool = ...) -> ppl.PathsDataFrame | None: ...

    def get_input_dataset_pl(self, tag: str | None = None, required: bool = True) -> ppl.PathsDataFrame | None:
        """Get the first (and only) dataset if it exists."""
        datasets = self.get_input_datasets_pl(tag=tag)
        if not datasets:
            if required:
                raise NodeError(self, 'No input datasets, but node requires one')
            return None
        if len(datasets) != 1:
            raise NodeError(self, 'Expected only 1 input dataset, got %d' % len(datasets))
        df = datasets[0]
        assert isinstance(df, ppl.PathsDataFrame)
        return df

    @overload
    def get_input_dataset(self, required: Literal[True] = True) -> pd.DataFrame: ...

    @overload
    def get_input_dataset(self, required: Literal[False]) -> pd.DataFrame | None: ...

    def get_input_dataset(self, required: bool = True) -> pd.DataFrame | None:
        df = self.get_input_dataset_pl(required=required)
        if df is None:
            return None
        return df.to_pandas()

    # TODO Is this redundant to GenericDataset.load?
    def get_cleaned_dataset(self, tag: str | None = None, required: bool = True) -> ppl.PathsDataFrame | None:
        df = self.get_input_dataset_pl(tag=tag, required=required)
        if df is None:
            return None
        context = self.context
        if len(df.metric_cols) == 1:
            df = df.rename({df.metric_cols[0]: VALUE_COLUMN})
        df = df.paths._drop_unnecessary_levels(df, context)
        df = df.paths.get_operation('add_missing_years')(df, context)
        df = df.paths.get_operation('extend_values')(df, context)
        return df

    def get_input_nodes(self, tag: str | None = None, quantity: str | None = None) -> list[Node]:
        matching_nodes = []
        for edge in self.edges:
            if edge.output_node != self:
                continue
            node = edge.input_node
            if tag is not None and tag not in edge.tags and tag not in node.tags:
                continue
            if quantity is not None and node.quantity != quantity:
                # FIXME: Multi-metric support
                continue
            matching_nodes.append(node)
        return matching_nodes

    @overload
    def get_input_node(self, tag: str | None = None, quantity: str | None = None, *, required: Literal[False]) -> Node | None: ...

    @overload
    def get_input_node(self, tag: str | None = None, quantity: str | None = None, required: Literal[True] = True) -> Node: ...

    def get_input_node(self, tag: str | None = None, quantity: str | None = None, required: bool = True) -> Node | None:
        matching_nodes = self.get_input_nodes(tag=tag, quantity=quantity)
        if len(matching_nodes) == 0 and not required:
            return None
        if len(matching_nodes) != 1:
            tag_str = (' with tag %s' % tag) if tag is not None else ''
            raise NodeError(self, 'Found %d input nodes%s' % (len(matching_nodes), tag_str))
        return matching_nodes[0]

    @property
    def input_nodes(self) -> list[Node]:
        return [edge.input_node for edge in self.edges if edge.output_node == self]

    @property
    def output_nodes(self) -> list[Node]:
        return [edge.output_node for edge in self.edges if edge.input_node == self]

    @overload
    def get_default_output_metric(self, required: Literal[True] = True) -> NodeMetric: ...

    @overload
    def get_default_output_metric(self, required: Literal[False]) -> NodeMetric | None: ...

    def get_default_output_metric(self, required: bool = True) -> NodeMetric | None:
        if DEFAULT_METRIC in self.output_metrics:
            return self.output_metrics[DEFAULT_METRIC]
        if len(self.output_metrics) > 1:
            if required:
                raise NodeError(self, 'Node outputs multiple output metrics, but none of them is set as default')
            return None
        return next(iter(self.output_metrics.values()))

    def _get_output_for_node(self, df: ppl.PathsDataFrame, edge: Edge) -> ppl.PathsDataFrame:  # noqa: C901, PLR0912
        """
        Filter and select the dataframe.

        It performs the following steps:

        * Choose rows that are specific to the target node.
        * Choose the column that is defined in edge.metrics.
        * Choose the only metric column.
        * Remove rows where there are only nulls.
        * Choose the column that has the name of the target node.
        * Choose the column that has the name of the target node quantity.
        """
        target_node = edge.output_node
        # If target node is given, check first if there is a level in the df's
        # multi-index called 'node'.
        if NODE_COLUMN in df.columns:
            return df.filter(pl.col(NODE_COLUMN) == target_node.id).drop(NODE_COLUMN)

        if edge.metrics:
            drop_cols = list(df.metric_cols)
            remain_cols = []
            for m_id in edge.metrics:
                m = self.output_metrics.get(m_id)
                if m is None:
                    # FIXME: Remove this fallback
                    for m in self.output_metrics.values():
                        if m.column_id == m_id:
                            break
                    else:
                        raise NodeError(self, "Metric '%s' defined at the edge but not present in output_metrics" % m_id)
                if m.column_id not in drop_cols:
                    raise NodeError(self, "Metric column '%s' defined at the edge but not present in DF" % m)
                drop_cols.remove(m.column_id)
                remain_cols.append(m.column_id)
            if drop_cols:
                df = df.drop(drop_cols)
            # FIXME: Should we look at target node's input metrics? Maybe define the
            # edge's metric selection as a mapping instead of a flat list?
            if len(edge.metrics) == 1 and edge.metrics[0] != VALUE_COLUMN:
                df = df.rename({edge.metrics[0]: VALUE_COLUMN})
                remain_cols = [VALUE_COLUMN]
            # Drop rows where all metric cols are null
            df = df.filter(~pl.all_horizontal(pl.col(col).is_null() for col in remain_cols))
            return df

        col_name: str | None = None

        # Other possibility is that the node id is one of the columns.
        if target_node.id in df.columns:
            col_name = target_node.id
        elif self.unit is None:
            # multi-metric node
            if target_node.quantity in self.output_metrics:
                col_name = target_node.quantity
            # FIXME Add functionality that the target node is a simple one-metric node (to be further adjusted by to_dimensions)
            #            elif len(df.get_meta().metric_cols) == 1:
            #                print('pitäisi toimia', self.id)
            #                return df
            else:
                raise NodeError(self, "Quantity '%s' for node %s not found metrics" % (target_node.quantity, target_node))

        if col_name:
            cols = [YEAR_COLUMN, col_name]
            if FORECAST_COLUMN in df.columns:
                cols.append(FORECAST_COLUMN)
            df = df.select(cols)
            df = df.rename({col_name: VALUE_COLUMN})

        return df

    def _get_output_for_target(
        self,
        df: ppl.PathsDataFrame,
        target_node: Node,
        skip_dim_test: bool = False,  # pyright: ignore[reportUnusedParameter]
    ) -> ppl.PathsDataFrame:
        for edge in self.edges:
            if edge.output_node == target_node:
                break
        else:
            raise NodeError(self, 'No connection to target node %s' % target_node.id)

        df = self._get_output_for_node(df, edge)
        return self._apply_edge_transforms(df, edge)

    def _apply_edge_transforms(self, df: ppl.PathsDataFrame, edge: Edge) -> ppl.PathsDataFrame:
        """Run an edge's dimension pipeline on this node's output and check the resulting dimensions."""
        target_node = edge.output_node
        # Drop dim columns that are entirely null before the edge pipeline runs.
        # Multi-metric nodes with different dimensional spans use null to mark
        # dimensions not applicable to a given metric; those must be pruned so
        # dimension filtering and the output-dimension assertion see the correct
        # (narrowed) dimension set. An empty frame is not all-null, it has no rows: pruning would
        # strip every dimension and fail the target node's dimension check.
        for dim_col in list(df.dim_ids):
            if df.height and df[dim_col].null_count() == df.height:
                df = df.drop(dim_col)

        try:
            ops = edge.to_transforms()
        except ValueError as e:
            raise NodeError(self, str(e)) from e
        # `flatten` ops are port shape declarations, not executable operations;
        # they only contribute to the output-dimension assertion below.
        exec_ops = [op for op in ops if not isinstance(op, FlattenTransformation)]
        if exec_ops:
            env = PipelineEnv(context=self.context, node=self)
            df = apply_port_transformations(df, exec_ops, env)

        if edge.to_dimensions is not None:
            output_dimensions = set(edge.to_dimensions.keys())
            if set(df.dim_ids) != output_dimensions:
                raise NodeError(
                    self,
                    'Dimensions (%s) do not match in output for %s (expecting %s)'
                    % (
                        set(df.dim_ids),
                        target_node,
                        output_dimensions,
                    ),
                )

        return df

    def validate_output(self, df: ppl.PathsDataFrame) -> None:  # noqa: C901, PLR0912
        meta = df.get_meta()

        if YEAR_COLUMN not in meta.primary_keys:
            raise NodeError(self, "'%s' column missing" % YEAR_COLUMN)

        if df.schema[YEAR_COLUMN] not in INTEGER_DTYPES:
            raise NodeError(self, "Invalid dtype for 'Year': %s" % df.schema[YEAR_COLUMN])

        ldf = df.lazy()
        dupe_rows = ldf.group_by(meta.primary_keys).agg(pl.len().alias('count')).filter(pl.col('count') > 1).sort(YEAR_COLUMN)
        has_dupes = bool(len(dupe_rows.limit(1).collect()))
        if has_dupes:
            print(dupe_rows.collect())
            print(df)
            raise NodeError(self, 'Node output has duplicate index rows')

        if FORECAST_COLUMN in df.columns:
            if df[FORECAST_COLUMN].dtype != pl.Boolean:
                raise NodeError(self, 'Forecast column is not a boolean')
        else:
            raise NodeError(self, 'Forecast column missing')

        for metric in self.output_metrics.values():
            if metric.column_id not in df.columns:
                raise NodeError(self, "Output does not have a column '%s'" % metric.column_id)
            if metric.column_id not in df.columns:
                continue
            if not df.has_unit(metric.column_id):
                raise NodeError(self, "Output column '%s' does not have units" % metric.column_id)
            unit = df.get_unit(metric.column_id)
            if unit != metric.unit:
                raise NodeError(self, "Expecting unit '%s' in column '%s'; got '%s'" % (metric.unit, metric.column_id, unit))

            dt = df.schema[metric.column_id]
            if isinstance(dt, pl.Array) and isinstance(self.context.active_sample, AllSamples):
                continue
            if dt not in NUMERIC_DTYPES:
                raise NodeError(self, "Output column '%s' is of wrong type (%s)" % (metric.column_id, dt))
            continue
            # all_hsy_emissions still has nulls
            col = df[metric.column_id]
            if (col.is_nan() | col.is_null()).sum() > 0:
                self.print(df)
                raise NodeError(self, "Output column '%s' has NaN or null values" % metric.column_id)

        if NODE_COLUMN in meta.primary_keys:
            # FIXME
            return

        self.validate_dims(df)

    def validate_dims(self, df: ppl.PathsDataFrame) -> None:
        meta = df.get_meta()

        for dim_id, dim in self.output_dimensions.items():
            if dim_id not in meta.primary_keys:
                raise NodeError(self, "Dimension column '%s' not included in index" % dim_id)
            dt = df[dim_id].dtype
            if dt not in (pl.Utf8, pl.Categorical):  # pyright: ignore[reportUnnecessaryContains]
                raise NodeError(self, "Dimension column '%s' is of wrong type (%s)" % (dim_id, dt))

            if dim.is_internal or dim_id == UNCERTAINTY_COLUMN:
                # Skip validation for internal dimensions and uncertainty column
                continue

            cats = set(df[dim_id].cast(pl.Utf8).unique())
            if getattr(self, 'allow_null_categories', None):
                cats -= {'', None}

            dim_cats = dim.get_cat_ids()
            diff = cats - dim_cats
            if diff:
                diff_strs = [c if c is not None else '(null)' for c in diff]
                raise NodeError(self, "Unknown categories in dimension column '%s': %s" % (dim_id, ', '.join(diff_strs)))

        dim_ids = set(meta.dim_ids)
        node_dims = set(self.output_dimensions.keys())
        if dim_ids != node_dims and not getattr(self, 'allow_unknown_dimensions', None):
            raise NodeError(self, 'Output has unknown dimensions: %s (expecting %s)' % (', '.join(dim_ids), ', '.join(node_dims)))

    def _failed_earlier_error(self, target_node: Node | None = None) -> NodeError:
        """Report a memoized failure with the reason it was recorded with, whichever consumer asks first."""
        msg = 'This node failed earlier in this computation run'
        if self.status_errors:
            msg += ' (%s)' % self.status_errors[0].message.removeprefix(f'Node {self.id}: ')
        return NodeError(self, msg, event='compute', target_node=target_node)

    def mark_status(self, status: NodeStatus, error: NodeStatusError | None = None) -> None:
        """
        Record the node's status, only ever moving toward failure.

        Status is monotonic within the node's (per-request) lifetime: a more
        severe status replaces a less severe one, never the reverse. An optional
        structured error is appended. See ``docs/architecture/fault-tolerance.md``.
        """
        if error is not None:
            self.status_errors.append(error)
        if self.status is None or _NODE_STATUS_SEVERITY[status] > _NODE_STATUS_SEVERITY[self.status]:
            self.status = status

    def note_failure_origin(self, error: NodeError) -> None:
        """Record the node an upstream failure started at, so the editor can name it."""
        if not error.event_chain:
            return
        # A memoized failure is re-raised from the node asked, which may itself only have
        # inherited it; follow such nodes back to the ones that failed on their own.
        pending = [error.event_chain[0].node]
        while pending:
            origin = pending.pop(0)
            if origin is self or origin in self.failure_origins:
                continue
            if origin.failure_origins and not origin.status_errors:
                pending.extend(origin.failure_origins)
            else:
                self.failure_origins.append(origin)

    def get_output(self, target_node: Node | None = None, metric: str | None = None) -> pd.DataFrame:
        df = self.get_output_pl(target_node, metric)
        return df.to_pandas()

    def _process_edge_output(self, df: ppl.PathsDataFrame, target_node: Node) -> ppl.PathsDataFrame:
        for edge in self.edges:
            if edge.output_node == target_node:
                break
        else:
            raise NodeError(self, 'No connection to target node %s' % target_node.id)
        for tag in edge.tags:
            if tag == 'ignore_content':
                df = df.paths._ignore_content(df, target_node)
            elif df.paths.has_operation(tag):
                df = df.paths.get_operation(tag)(df, self.context)
        return df

    def get_output_pl(
        self,
        target_node: Node | None = None,
        metric: str | None = None,
        extra_span_desc: str | None = None,
        skip_dim_test: bool = False,
    ) -> ppl.PathsDataFrame:
        perf_cm = self.context.perf_context
        span_ctx: AbstractContextManager[Span | None]
        if self.hasher.is_cached(run=True, local=True):
            span_ctx = nullcontext()
        else:
            if extra_span_desc:
                span_name = '%s:get (%s)' % (self.id, extra_span_desc)
            else:
                span_name = '%s:get' % self.id
            span_ctx = self.context.start_span(
                span_name,
                op=NODE_CALC_OP,
                attributes=dict(node_id=self.id, node_class=self.__class__.__name__),
            )
        with span_ctx as span, perf_cm.exec_node(self) as node_run:
            try:
                df, cache_res = self._get_output_pl(target_node=target_node, metric=metric, skip_dim_test=skip_dim_test)
            except Exception as e:
                first_failure = self.status is not NodeStatus.FAILED
                if isinstance(e, NodeError):
                    # Record an own-error only if this node is where the error originated; an
                    # inherited cascade leaves the error on the upstream node (event_chain[0]).
                    own_error = first_failure and bool(e.event_chain) and e.event_chain[0].node is self
                    self.mark_status(
                        NodeStatus.FAILED,
                        NodeStatusError(phase=NodeErrorPhase.COMPUTATION, message=_failure_message(e)) if own_error else None,
                    )
                    self.note_failure_origin(e)
                    e.add_node_event(self, event='get_output', target_node=target_node)
                    raise
                self.mark_status(
                    NodeStatus.FAILED,
                    NodeStatusError(phase=NodeErrorPhase.COMPUTATION, message=_failure_message(e)) if first_failure else None,
                )
                raise NodeComputationError(self, 'Error getting output', event='get_output', target_node=target_node) from e

            if span is not None:
                if cache_res is None or not cache_res.is_hit:
                    span.set_attribute('cache', 'miss')
                else:
                    span.set_attribute('cache', cache_res.kind.name)
            if node_run is not None and cache_res is not None:
                node_run.mark_cache(cache_res)

            if target_node is not None:
                df = self._process_edge_output(df, target_node)

        if self.context.compare_pipeline_compatibility:
            self.check_pipeline_compatibility(df, target_node=target_node, metric=metric)

        return df

    def _compute_validated(self, target_node: Node | None = None) -> ppl.PathsDataFrame:
        active = self.context.active_sample
        if not isinstance(active, AllSamples) or self.context.sample_slice is not None:
            return self._compute_validated_once(target_node)
        # A parameter is read as one number, so a node reading an uncertain one computes each
        # sample with that sample's value; see `nodes.uncertainty.parameters`.
        params = uncertain_parameters_read_by(self)
        if not params and (self.takes_sample_vectors() or not self._reads_samples()):
            return self._compute_validated_once(target_node)
        factors = parameter_factors(self.context, params, active.design)
        frames = []
        for index in range(active.design.size):
            with self.context.slicing_samples(index), sample_parameter_values(params, factors, index, notify=False):
                frames.append(self._compute_validated_once(target_node))
        df = stack_samples(frames)
        self.validate_output(df)
        return df

    def per_sample(
        self, step: Callable[[ppl.PathsDataFrame | None], ppl.PathsDataFrame | None], df: ppl.PathsDataFrame | None
    ) -> ppl.PathsDataFrame | None:
        """
        Apply one step of this node's computation, sample by sample in a run of every sample at once.

        For a step not shown to handle sample vectors. In an `AllSamples` run where ``df`` or
        an input of this node holds sample vectors, the step is applied once per sample to that
        sample of ``df``, reading only that sample of every input (`Context.sample_slice`), and
        the results are stacked. Otherwise it is applied once.
        """
        active = self.context.active_sample
        if not isinstance(active, AllSamples) or self.context.sample_slice is not None:
            return step(df)
        if not (df is not None and sample_columns(df)) and not self._reads_samples():
            return step(df)
        results = []
        for index in range(active.design.size):
            with self.context.slicing_samples(index):
                results.append(step(slice_samples(df, index) if df is not None else None))
        frames = [result for result in results if result is not None]
        if not frames:
            return None
        if len(frames) != len(results):
            raise NodeError(self, 'A computation step gave a result for some samples and none for others')
        return stack_samples(frames)

    def takes_sample_vectors(self) -> bool:
        """Whether this node computes right with sample vectors; by default, whether its class is `vectorised`."""
        return self.vectorised

    def _reads_samples(self) -> bool:
        """Return whether any input of this node, in the current `AllSamples` run, holds sample vectors."""
        if any(dataset.uncertain_columns() for dataset in self.input_dataset_instances):
            return True
        if any(sample_columns(node.get_output_pl()) for node in self.input_nodes):
            return True
        return any(sample_columns(hook.target.get_base_output_pl()) for hook in self.hook_targets if hook.reads_base)

    def _compute_validated_once(self, target_node: Node | None = None) -> ppl.PathsDataFrame:
        try:
            df = self.compute_output()
        except Exception as e:
            post_mortem_possibly(e)
            if not isinstance(e, NodeError):
                self.context.log.error('Exception when computing node %s: %s' % (str(self), str(e)))
                raise NodeComputationError(self, 'Error computing node', event='compute') from e
            raise

        if df is None:  # pyright: ignore[reportUnnecessaryComparison]
            raise NodeError(self, 'Node returned no output', event='compute', target_node=target_node)

        if isinstance(df, pd.DataFrame):
            df = ppl.from_pandas(df)

        self.validate_output(df)
        self._check_kept_categories(df)
        return df

    def _kept_inputs(self) -> list[tuple[str, ppl.PathsDataFrame]]:
        """
        Return each input tagged ``keep_categories`` as this node received it, with the name of its source.

        Graph bindings carry the tags of node edges and dataset bindings alike. A node built from
        edges alone (tests, legacy load paths) has none, so its edges are read instead.
        """
        if self.runtime_input_bindings:
            return [
                (binding.source_id or str(binding.id), self.resolve_input_binding(binding))
                for binding in self.runtime_input_bindings
                if binding.definition is not None and KEEP_CATEGORIES_TAG in binding.definition.tags
            ]
        return [
            (edge.input_node.id, edge.input_node.get_output_pl(target_node=self))
            for edge in self.edges
            if edge.output_node is self and KEEP_CATEGORIES_TAG in edge.tags
        ]

    def _check_kept_categories(self, df: ppl.PathsDataFrame) -> None:
        """
        Fail if the result drops rows of an input tagged ``keep_categories``.

        A product keeps only the rows its operands share, so an activity without a factor would
        vanish from the result with no error. See `nodes.kept_categories`.
        """
        for source, kept in self._kept_inputs():
            rows = dropped_rows(kept, df)
            if rows.height:
                raise NodeError(
                    self,
                    "The result drops values of input '%s', which is tagged %s: %s. "
                    'A factor or other operand is probably missing for them.'
                    % (source, KEEP_CATEGORIES_TAG, describe_dropped(rows)),
                    event='compute',
                )

    def referenced_global_parameters(self) -> list[str]:
        """Return global parameters this node's configuration refers to, beyond the class's `global_parameters`."""
        return []

    def get_base_output_pl(self) -> ppl.PathsDataFrame:
        """
        Return this node's output without the actions acting on it.

        This is the node's own value that every hook on it sees, e.g. what a
        relative action multiplies. Equal to the output for an un-hooked node.
        """
        if not self.hooks:
            return self.get_output_pl()
        if (index := self.context.sample_slice) is not None:
            # Computed for every sample, outside the slice, then cut; see `Context.sample_slice`.
            with self.context.slicing_samples(None):
                df = self.get_base_output_pl()
            return slice_samples(df, index)
        if self.status is NodeStatus.FAILED:
            raise self._failed_earlier_error()
        use_cache = not (self.disable_cache or self.context.skip_cache)
        cache_res = self.hasher.get_cached_base_output() if use_cache else None
        if cache_res is not None and cache_res.is_hit and cache_res.obj is not None:
            return cache_res.obj
        df = self._compute_validated()
        self._note_unmatched_filters()
        if cache_res is not None and self.status in (None, NodeStatus.OK):
            self.hasher.cache_output(cache_res, df)
        return df

    def _get_output_pl(
        self,
        target_node: Node | None = None,
        metric: str | None = None,
        skip_dim_test: bool = False,
    ) -> tuple[ppl.PathsDataFrame, CacheResult[ppl.PathsDataFrame] | None]:
        if self.status is NodeStatus.FAILED:
            # Memoized failure: a node that already failed in this run is not recomputed.
            raise self._failed_earlier_error(target_node)

        if (index := self.context.sample_slice) is not None:
            # Computed for every sample, outside the slice, then cut; see `Context.sample_slice`.
            with self.context.slicing_samples(None):
                df, cache_res = self._get_full_output(target_node)
            df = slice_samples(df, index)
        else:
            df, cache_res = self._get_full_output(target_node)
        return self._shape_output(df, cache_res, target_node=target_node, metric=metric, skip_dim_test=skip_dim_test)

    def _apply_hooks(self, base: ppl.PathsDataFrame) -> ppl.PathsDataFrame:
        """Apply the actions acting on this node; in an `AllSamples` run with sample vectors, once per sample."""
        active = self.context.active_sample
        if not isinstance(active, AllSamples) or not (
            sample_columns(base)
            or any(sample_columns(hook.action.get_output_pl()) for hook in self.hooks if hook.action.is_enabled())
        ):
            return apply_hooks(self, base)
        frames = []
        for index in range(active.design.size):
            with self.context.slicing_samples(index):
                frames.append(apply_hooks(self, slice_samples(base, index)))
        return stack_samples(frames)

    def _get_full_output(self, target_node: Node | None) -> tuple[ppl.PathsDataFrame, CacheResult[ppl.PathsDataFrame] | None]:
        use_cache = not (self.disable_cache or self.context.skip_cache)
        cache_res = None
        if use_cache:
            cache_res = self.hasher.get_cached_output()

        if cache_res is None or not cache_res.is_hit:
            if self.hooks:
                df = self._apply_hooks(self.get_base_output_pl())
            else:
                df = self._compute_validated(target_node)
            self._note_unmatched_filters()
            # mark_status keeps any DEGRADED/INCOMPLETE a tolerant node set during compute().
            self.mark_status(NodeStatus.OK)
            # Cache only clean results: a cross-request cache hit must never read back as OK
            # a node that actually computed DEGRADED/INCOMPLETE (those are deliberately not cached).
            if cache_res is not None and self.status is NodeStatus.OK:
                self.hasher.cache_output(cache_res, df)
        else:
            assert cache_res.obj is not None
            df = cache_res.obj
            # Only OK results are cached, so a hit means the node was healthy.
            self.mark_status(NodeStatus.OK)

        assert isinstance(df, ppl.PathsDataFrame)
        return df, cache_res

    def _shape_output(
        self,
        df: ppl.PathsDataFrame,
        cache_res: CacheResult[ppl.PathsDataFrame] | None,
        *,
        target_node: Node | None,
        metric: str | None,
        skip_dim_test: bool,
    ) -> tuple[ppl.PathsDataFrame, CacheResult[ppl.PathsDataFrame] | None]:
        """Cut the full output to what ``target_node`` or ``metric`` asks for."""
        meta = df.get_meta()

        if self.minimum_year is not None:
            df = df.filter(pl.col(YEAR_COLUMN) >= self.minimum_year)

        # If a node has multiple outputs, we can specify only one series
        # to include.
        if metric is not None:
            assert metric in df.columns  # If target_node has metric, self MUST have that also.
            cols = meta.primary_keys.copy()
            cols.append(metric)
            if FORECAST_COLUMN in df.columns:
                cols.append(FORECAST_COLUMN)
            df = df.select(cols)
            df = df.rename({metric: VALUE_COLUMN})
            return (df, cache_res)  # FIXME I'd like to comment this out because if metric, to_dimensions is ignored.

        if target_node is not None:
            df = self._get_output_for_target(df, target_node, skip_dim_test=skip_dim_test)

        return (df, cache_res)

    def print_output(self, only_years: list[int] | None = None, filters: list[str] | None = None):
        print_node_output(self, only_years=only_years, filters=filters)

    def plot_output(self, filters: list[str] | None = None):
        plot_node_output(self, filters=filters)

    def print_pint_df(self, df: pd.DataFrame | pd.Series):
        if isinstance(df, pd.Series):
            df = pd.DataFrame(df)

        pint_cols = [col for col in df.columns if hasattr(df[col], 'pint')]
        if not pint_cols:
            pprint(df)
            return

        out = df[pint_cols].pint.dequantify()
        for col in df.columns:
            if col in pint_cols:
                continue
            out[col] = df[col]
        pprint(out)

    def print(self, obj: Any):
        if isinstance(obj, pd.DataFrame | pd.Series):
            self.print_pint_df(obj)
            return
        # if isinstance(obj, ppl.PathsDataFrame):
        #    obj.print()
        #    return
        if isinstance(obj, ppl.PathsDataFrame):
            pprint(str(obj))
            return
        pprint(obj)

    def print_outline(self, df):
        if YEAR_COLUMN in df.index.names:
            pick_rows = df.index.get_level_values(YEAR_COLUMN).isin([2017, 2021, 2022])
            self.print_pint_df(df.iloc[pick_rows])
        elif len(df) > 6:
            self.print_pint_df(df.iloc[[0, 1, 2, -3, -2, -1]])
        else:
            self.print_pint_df(df)

    def get_target_year(self) -> int:
        return self.context.target_year

    def get_end_year(self) -> int:
        return self.context.model_end_year

    def compute(self) -> pd.DataFrame | ppl.PathsDataFrame:
        raise Exception('Implement in subclass')

    def compute_output(self) -> pd.DataFrame | ppl.PathsDataFrame:
        """
        Compute the node's output as the rest of the graph sees it.

        This is `compute()` plus any post-processing a base class applies to every
        subclass, such as the time shift of a delayed action. Subclasses implement
        `compute()`; override this only to add such cross-cutting behaviour.
        """
        return self.compute()

    def input_port_multiplicity_hint(
        self,
        *,
        edge: Edge | None = None,  # pyright: ignore[reportUnusedParameter]
        metric: NodeMetric | None = None,  # pyright: ignore[reportUnusedParameter]
        dataset: Dataset | None = None,  # pyright: ignore[reportUnusedParameter]
    ) -> InputPortMultiplicityHint:
        return InputPortMultiplicityHint()

    @classmethod
    def additive_multiport_declaration(cls, tags: Collection[str] = ()) -> InputPortDeclaration | None:  # noqa: ARG003
        """
        Return this class's additive multiport for an input carrying ``tags``, if there is one.

        A node with an additive multiport lets any number of compatible inputs land on one
        port, and the editor draws it that way. Classes that work like this answer here
        instead of being named in a list somewhere else: the parser mirrors port layout from
        class metadata, and it must not have to know which concrete classes those are. Tags
        are passed in because a class may exclude some inputs from the pool.
        """
        return None

    @classmethod
    def data_entry_dependencies(cls, meta: NodeMeta, output_id: UUID) -> tuple[UUID, ...] | None:  # noqa: ARG003
        """Declare inputs preserving output category coordinates, or None for unknown mapping."""
        return None

    @classmethod
    def shape_rules(cls, meta: NodeMeta) -> tuple[AnyShapeRule, ...]:  # pyright: ignore[reportUnusedParameter]  # noqa: ARG003
        """
        Declare how this class's port shapes relate, resolved for one node.

        Role selectors are resolved against ``meta`` (which owns its graph
        reference); the returned rules contain UUIDs only. The default is no
        rules: the solver leaves undeclared relations unconstrained rather
        than guessing. Raise nothing here for per-node incompleteness —
        ``NodeMeta.require_input_port()`` and friends already raise
        ``MissingPortRoleError``, which compilation records as a diagnostic.
        """
        return ()

    @classmethod
    def declares_legacy_role_map(cls) -> bool:
        """
        Whether this class has told the declarative hook how to classify its legacy ports.

        Subclasses that override ``infer_legacy_port_roles`` with an algebra of their own
        consult this to decide whether to defer to the declarative base instead. Keeping
        it in one place means adding a new ``legacy_`` map does not silently skip those
        overrides.
        """
        return bool(
            cls.legacy_input_port_roles_by_tag
            or cls.legacy_input_port_roles_by_quantity
            or cls.legacy_input_port_roles_by_source_metric
            or cls.legacy_untagged_dataset_input_role is not None
            or cls.legacy_untagged_input_role is not None
        )

    @classmethod
    def infer_legacy_port_roles(
        cls,
        meta: NodeMeta,
        candidates: Sequence[InputPortDef],
    ) -> PortRoleInferenceResult:
        """
        Classify legacy anonymous ports into this class's declared input roles.

        Migration-only: specs synced before explicit roles carry one anonymous
        port per binding; the class that knows its input algebra maps them onto
        its roles here. Implementing this for a *new* node class is always
        wrong — new classes declare roles at port creation — and the hook dies
        once persisted ports carry explicit roles.

        ``candidates`` holds only ports without an authored role or a
        declaration-identifier match, so an authored role can never be
        overridden. Implementations may navigate ``meta.bindings_for_port()``
        and the *output* role helpers, but must not call the input role
        helpers (``input_ports_for_role()`` and friends) — role resolution is
        what this hook computes, and re-entering it is a class bug.
        """
        result = PortRoleInferenceResult()
        for port in candidates:
            bindings = meta.bindings_for_port(port.id)
            tags = {str(tag) for binding in bindings for tag in binding.tags}
            tagged_roles = {cls.legacy_input_port_roles_by_tag[tag] for tag in tags if tag in cls.legacy_input_port_roles_by_tag}
            if len(tagged_roles) == 1:
                role = tagged_roles.pop()
                matching_tags = sorted(tag for tag in tags if cls.legacy_input_port_roles_by_tag.get(tag) == role)
                result.classify(port, role, f'binding tag {matching_tags[0]!r}')
                continue
            if len(tagged_roles) > 1:
                result.refuse(port, f'binding tags select several roles: {sorted(tagged_roles)}')
                continue

            if cls._infer_legacy_source_metric_role(port, bindings, result):
                continue

            quantity = str(port.quantity) if port.quantity is not None else None
            if quantity is not None and quantity in cls.legacy_input_port_roles_by_quantity:
                result.classify(port, cls.legacy_input_port_roles_by_quantity[quantity], f'port quantity {quantity!r}')
                continue

            if bindings and all(isinstance(binding, DatasetBindingDef) for binding in bindings):
                role = cls.legacy_untagged_dataset_input_role
                if role is not None:
                    result.classify(port, role, 'an untagged dataset binding')
                    continue

            if cls.legacy_untagged_input_role is not None:
                result.classify(port, cls.legacy_untagged_input_role, 'the class fallback for an untagged input')
                continue
            result.refuse(port, 'no class-declared tag, quantity, or fallback mapping matched')
        return result

    @classmethod
    def _infer_legacy_source_metric_role(
        cls,
        port: InputPortDef,
        bindings: Sequence[AnyPortBindingDef],
        result: PortRoleInferenceResult,
    ) -> bool:
        """Return whether source metrics classified or rejected this legacy port."""
        if not cls.legacy_input_port_roles_by_source_metric:
            return False
        columns = {str(binding.source_port.column_id) for binding in bindings if isinstance(binding, EdgeBindingDef)}
        if len(columns) > 1:
            result.refuse(port, f'port mixes source metrics {sorted(columns)}')
            return True
        if len(columns) == 1:
            column = columns.pop()
            role = cls.legacy_input_port_roles_by_source_metric.get(column)
            if role is not None:
                result.classify(port, role, f'source metric {column!r}')
                return True
        return False

    def is_compatible_unit(self, unit_a: str | Unit | None, unit_b: str | Unit | None):
        assert unit_a is not None, f'Unit is missing in node {self.id}. Is it multimetric?'
        assert unit_b is not None, f'Unit {unit_b} is missing when comparing to node {self.id}'
        if isinstance(unit_a, str):
            unit_a = self.context.unit_registry.parse_units(unit_a)
        if isinstance(unit_b, str):
            unit_b = self.context.unit_registry.parse_units(unit_b)
        if unit_a.dimensionality != unit_b.dimensionality:
            return False
        return True

    def strip_units(self, s: pd.Series) -> pd.Series:
        if not hasattr(s, 'pint'):
            return s
        return s.pint.m

    def convert_to_unit(self, s: pd.Series, unit: Unit) -> pd.Series:
        if not s.pint.units.is_compatible_with(unit):
            raise NodeError(
                self,
                'Series with type %s is not compatible with %s'
                % (
                    s.pint.units,
                    unit,
                ),
            )
        return s.astype(pint_pandas.PintType(unit))

    def ensure_output_unit(self, s: pd.Series, input_node: Node | None = None):
        if self.unit is None:
            raise NodeError(self, 'Does currently not work on multi-metric nodes')

        metric = self.output_metrics.get(DEFAULT_METRIC)
        if metric is None:
            assert len(self.output_metrics) == 1
            metric = next(iter(self.output_metrics.values()))
        return metric.ensure_output_unit(self, s, input_node)

    def get_downstream_nodes(
        self, *, max_depth: int | None = None, only_outcome: bool = False, until_node: Node | None = None
    ) -> list[Node]:
        node_ids = set[str]()
        if until_node is not None:
            simple_paths = nx.all_simple_paths(G=self.context.node_graph, source=self.id, target=until_node.id, cutoff=max_depth)
            for path in simple_paths:
                node_ids.update(path)
        else:
            successors = nx.bfs_successors(G=self.context.node_graph, source=self.id, depth_limit=max_depth)
            for __, children in successors:
                node_ids.update(children)
        nodes: list[Node] = []
        if self.id in node_ids:
            node_ids.remove(self.id)
        for node_id in node_ids:
            node = self.context.get_node(node_id)
            if only_outcome and not node.is_outcome:
                continue
            nodes.append(node)
        return nodes

    def get_upstream_nodes(self, filter_func: 'Callable[[Node], bool] | None' = None) -> list[Node]:  # noqa: UP037
        from nodes.actions.action import ActionNode
        from nodes.actions.parent import ParentActionNode

        result = []
        closed = set()
        open_nodes = [*self.input_nodes, *(hook.action for hook in self.hooks)]
        while open_nodes:
            current = open_nodes.pop()
            if current in closed:
                continue
            closed.add(current)
            if filter_func is None or filter_func(current):
                result.append(current)
            if isinstance(current, ActionNode) and current.parent_action is not None:
                open_nodes.append(current.parent_action)
            if isinstance(current, ParentActionNode):
                open_nodes += current.subactions
            open_nodes += current.input_nodes
            open_nodes += [hook.action for hook in current.hooks]
        return result

    def on_scenario_created(self, _scenario: Scenario):
        """Called when a scenario is created with this node among the nodes to be notified."""  # noqa: D401
        pass

    def get_icon(self) -> str | None:
        from nodes.actions.action import ActionNode

        if isinstance(self, ActionNode):
            return '⚒'

        icons = []
        for metric in self.output_metrics.values():
            icon = get_quantity_icon(metric.quantity)
            if icon:
                icons.append(icon)
        if not icons:
            return None
        return '+'.join(icons)

    def __str__(self):
        cls = type(self)
        return '%s(id=%s)' % (cls.__name__, self.id)

    def __repr__(self):
        return self.__str__()

    def add_input_node(self, node: Node, tags: list[str] | None = None):
        if tags is None:
            tags = []
        if node in self.input_nodes:
            msg = f'Node {node} already added to input nodes for {self.id}'
            raise Exception(msg)
        self.edges.append(Edge(input_node=node, output_node=self, tags=tags))

    def add_output_node(self, node: Node, tags: list[str] | None = None):
        if tags is None:
            tags = []
        if node in self.output_nodes:
            msg = f'Node {node} already added to input nodes for {self.id}'
            raise Exception(msg)
        self.edges.append(Edge(output_node=node, input_node=self, tags=tags))

    def add_edge(self, edge: Edge):
        if edge.input_node == self:
            if edge.output_node in self.output_nodes:
                raise NodeError(self, f'Node {edge.output_node} already added to output nodes')
        elif edge.output_node == self:
            if edge.input_node in self.input_nodes:
                raise NodeError(self, f'Node {edge.input_node} already added to input nodes')
        else:
            raise NodeError(self, f'Attempting to add edge: {edge.input_node} -> {edge.output_node}')
        self.edges.append(edge)

    def is_connected_to(self, other: Node):
        return nx.has_path(self.context.node_graph, self.id, other.id)

    def require_baseline_scenario(self) -> Scenario:
        """Return the baseline scenario, failing this node when the instance has none."""
        baseline = self.context.baseline_scenario
        if baseline is None:
            raise NodeError(self, 'The instance has no baseline scenario')
        return baseline

    def get_baseline_values(self) -> ppl.PathsDataFrame:
        if self._baseline_values is not None:
            return self._baseline_values
        baseline = self.require_baseline_scenario()
        if self.context.active_scenario is not baseline:
            with baseline.override():
                df = self.get_output_pl()
        else:
            df = self.get_output_pl()
        self._baseline_values = df
        return df

    def get_baseline_output_pl(
        self,
        target_node: Node | None = None,
        metric: str | None = None,
        extra_span_desc: str | None = None,
        skip_dim_test: bool = False,
    ) -> ppl.PathsDataFrame:
        """
        Node output as under the baseline scenario (same options as :meth:`get_output_pl`).

        For a consumer that needs the baseline while another scenario is active. Unlike
        :meth:`get_baseline_values` it applies the edge to `target_node`, and so does not
        use the baseline-values cache, which holds the untransformed output.
        """
        baseline = self.require_baseline_scenario()
        if self.context.active_scenario is baseline:
            return self.get_output_pl(target_node, metric, extra_span_desc, skip_dim_test)
        with baseline.override():
            return self.get_output_pl(target_node, metric, extra_span_desc, skip_dim_test)

    def baseline_values_calculated(self) -> bool:
        return self._baseline_values is not None

    def generate_baseline_values(self):
        if self._baseline_values is not None:
            self.logger.error('Baseline values already calculated')
        assert self.context.active_scenario is self.context.baseline_scenario
        self._baseline_values = self.get_output_pl()

    def serialize_input_data(self):
        if len(self.input_dataset_instances) != 1:
            datasets = [x.id for x in self.input_dataset_instances]
            raise NodeError(self, 'Too many input datasets: %s' % ', '.join(datasets))
        ds = self.input_dataset_instances[0]
        df = ds.get_copy()
        if not isinstance(df, ppl.PathsDataFrame) or FORECAST_COLUMN not in df.columns:
            msg = f'Dataset {ds.id} is not suitable for serialization'
            raise Exception(msg)

        out = JSONDataset.serialize_df(df)
        return out

    def as_node_config_attributes(self):
        """Return a dict that can be used to set corresponding fields of NodeConfig."""
        attributes: dict[str, str | int | bool | dict[str, str] | None] = {
            'identifier': self.id,
            'order': self.order,
            'is_visible': self.is_visible,
        }
        if self.is_editable is not None:
            attributes['is_editable'] = self.is_editable

        i18n = {}
        default_lang = self.context.instance.default_language

        def set_from_translated_str(s: str | TranslatedString | None, field_name: str, strict: bool = True) -> None:
            if s is None:
                return

            val, tr = get_modeltrans_attrs_from_str(s, field_name, default_lang, strict=strict)
            i18n.update(tr)
            attributes[field_name] = val

        set_from_translated_str(self.name, 'name')
        set_from_translated_str(self.short_name, 'short_name')
        # Node's description is called `short_description` in NodeConfig and there is no equivalent for
        # NodeConfig's `long_description` in Node
        set_from_translated_str(self.description, 'short_description', strict=False)

        attributes['i18n'] = i18n

        if self.color:
            attributes['color'] = self.color

        return attributes

    def warning(self, msg: str, depth: int = 0, **kwargs):
        ctx = {'node.id': self.id}
        self.context.warning('%s %s' % (str(self), msg), depth=depth + 1, **ctx, **kwargs)

    def _add_nodes_impl(  # noqa: C901, PLR0912, PLR0915
        self,
        df: ppl.PathsDataFrame | None,
        nodes: list[Node],
        metric: str | None = None,
        keep_nodes: bool = False,
        node_multipliers: list[float] | None = None,
        unit: Unit | None = None,
        start_from_year: int | None = None,
        ignore_unit: bool = False,
        *,
        tolerate_failures: bool = False,
    ) -> tuple[ppl.PathsDataFrame | None, int]:
        """
        Sum the outputs of ``nodes`` (plus an optional input ``df``) together.

        Shared implementation behind ``add_nodes_pl`` and ``add_nodes_tolerant``.
        When ``tolerate_failures`` is set, inputs whose upstream node failed or is
        INCOMPLETE are skipped (treated as a zero contribution) and counted; the
        returned df is ``None`` only when nothing at all could be produced (no
        dataset and every input unavailable). See
        ``docs/architecture/fault-tolerance.md``.
        """
        # Pair each multiplier with its node up front, so skipping a node keeps the rest aligned.
        apply_mult = bool(node_multipliers)
        mults = node_multipliers if node_multipliers is not None else [1.0] * len(nodes)

        if not nodes:
            if df is None:
                if tolerate_failures:
                    return None, 0
                raise NodeError(self, 'No input dataset and no input nodes')
            return df, 0
        if self.debug:
            print('%s: input dataset:' % str(self.id))
            if df is not None:
                print(self.print(df))
            else:
                print('\tNo input dataset')

        node_outputs: list[tuple[Node, ppl.PathsDataFrame, float]] = []
        skipped = 0
        for node, mult in zip(nodes, mults, strict=True):
            try:
                node_df = node.get_output_pl(self, metric=metric)
            except NodeError as e:
                if not tolerate_failures:
                    raise
                self.note_failure_origin(e)
                skipped += 1
                continue
            if tolerate_failures and node.status is NodeStatus.INCOMPLETE:
                # An INCOMPLETE upstream produces an empty self-report only; treat it as absent.
                skipped += 1
                continue
            if start_from_year is not None:
                node_df = node_df.filter(pl.col(YEAR_COLUMN) >= start_from_year)
            if node_df.paths.index_has_duplicates():
                raise NodeError(self, "Input from node '%s' has duplicate index rows" % node.id)
            if keep_nodes:
                node_df = node_df.with_columns(pl.lit(node.id).alias(NODE_COLUMN)).add_to_index(NODE_COLUMN)
            node_outputs.append((node, node_df, mult))

        if df is None and not node_outputs:
            # No input dataset and every input node was unavailable (tolerant mode only).
            return None, skipped

        if df is None:
            node, df, first_mult = node_outputs.pop(0)
            if self.debug:
                print('%s: adding output from node %s' % (self.id, node.id))
                self.print(df)
            if apply_mult:
                df = df.with_columns(pl.col(VALUE_COLUMN) * first_mult)
        elif keep_nodes:
            df = df.with_columns(pl.lit('').alias(NODE_COLUMN)).add_to_index(NODE_COLUMN)

        cols = df.columns
        if VALUE_COLUMN not in cols:
            raise NodeError(self, 'Value column missing in data')
        if FORECAST_COLUMN not in cols:
            raise NodeError(self, 'Forecast column missing in data')
        if not ignore_unit:
            if unit is None:
                unit = self.unit
                assert unit is not None

            df = df.ensure_unit(VALUE_COLUMN, unit)

        meta = df.get_meta()
        for node, node_df, mult in node_outputs:
            if self.debug:
                print('%s: adding output from node %s' % (self.id, node.id))
                self.print(node_df)

            if VALUE_COLUMN not in node_df.columns:
                raise NodeError(self, 'Value column missing in output of %s' % node.id)

            if apply_mult:
                node_df = node_df.with_columns(pl.col(VALUE_COLUMN) * mult)  # noqa: PLW2901

            ndf_meta = node_df.get_meta()
            if set(ndf_meta.dim_ids) != set(meta.dim_ids):
                raise NodeError(self, 'Dimensions do not match with %s (%s vs. %s)' % (node.id, ndf_meta.dim_ids, meta.dim_ids))
            df = df.paths.add_with_dims(node_df, how='outer')

        df = df.select(df.qualified([YEAR_COLUMN, *meta.dim_ids, VALUE_COLUMN, FORECAST_COLUMN]))
        return df, skipped

    def add_nodes_pl(
        self,
        df: ppl.PathsDataFrame | None,
        nodes: list[Node],
        metric: str | None = None,
        keep_nodes: bool = False,
        node_multipliers: list[float] | None = None,
        unit: Unit | None = None,
        start_from_year: int | None = None,
        ignore_unit: bool = False,
    ) -> ppl.PathsDataFrame:
        out, _ = self._add_nodes_impl(
            df,
            nodes,
            metric=metric,
            keep_nodes=keep_nodes,
            node_multipliers=node_multipliers,
            unit=unit,
            start_from_year=start_from_year,
            ignore_unit=ignore_unit,
            tolerate_failures=False,
        )
        assert out is not None  # the non-tolerant path raises rather than returning None
        return out

    def impute_nodes_pl(self, df: ppl.PathsDataFrame, nodes: list[Node]) -> ppl.PathsDataFrame:
        """
        Overlay ``nodes``' outputs onto ``df``, in order, each one taking priority over what came before.

        An outer join keyed on dimensions, with values coalesced: each node's own value wins
        wherever it has one, and ``df``'s existing value survives only where the node has none.
        """
        for node in nodes:
            node_df = node.get_output_pl(self)
            if set(df.dim_ids) != set(node_df.dim_ids):
                raise NodeError(
                    self, "Dimensions must match for imputing: %s vs %s (node '%s')." % (df.dim_ids, node_df.dim_ids, node.id)
                )
            df = node_df.paths.coalesce_df(df, how='outer')
        return df

    def add_nodes_tolerant(
        self,
        df: ppl.PathsDataFrame | None,
        nodes: list[Node],
        metric: str | None = None,
        keep_nodes: bool = False,
        node_multipliers: list[float] | None = None,
        unit: Unit | None = None,
        start_from_year: int | None = None,
        ignore_unit: bool = False,
    ) -> tuple[ppl.PathsDataFrame | None, int]:
        """
        Like ``add_nodes_pl``, but skip inputs whose upstream node failed or is INCOMPLETE.

        Returns ``(df, skip_count)``; ``df`` is ``None`` if nothing could be produced (no
        dataset and every input node unavailable). See ``docs/architecture/fault-tolerance.md``.
        """
        return self._add_nodes_impl(
            df,
            nodes,
            metric=metric,
            keep_nodes=keep_nodes,
            node_multipliers=node_multipliers,
            unit=unit,
            start_from_year=start_from_year,
            ignore_unit=ignore_unit,
            tolerate_failures=True,
        )

    def multiply_nodes_pl(
        self,
        df: ppl.PathsDataFrame | None,
        nodes: list[Node],
        metric: str | None = None,
        unit: Unit | None = None,
        start_from_year: int | None = None,
        partial_ids: Container[str] = frozenset(),
    ) -> ppl.PathsDataFrame | None:
        """
        Multiply outputs from the given nodes using inner join and union of dimensions.

        A node named in ``partial_ids`` (tagged ``partial_factor``) is complemented with unity
        over the categories it does not carry first, so it scales part of the table instead of
        deleting the rest of it.
        """
        # Imported here, not at module scope: `nodes.operands` reaches back into this module.
        from .operands import Operand, complement_partial_factor

        if len(nodes) == 0:
            if df is None:
                return None
            return df

        result_df = df

        for node in nodes:
            node_df = node.get_output_pl(self, metric=metric)
            if start_from_year is not None:
                node_df = node_df.filter(pl.col(YEAR_COLUMN) >= start_from_year)

            if self.debug:
                print('%s: multiplying with output from node %s' % (self.id, node.id))
                self.print(node_df)

            if VALUE_COLUMN not in node_df.columns:
                raise NodeError(self, f'Value column missing in output of {node.id}')

            if result_df is None:
                result_df = node_df
            else:
                if node.id in partial_ids:
                    node_df = complement_partial_factor(
                        self, result_df, Operand(df=node_df, role='factor', source_id=node.id, kind='node', partial=True)
                    )
                result_df = result_df.paths.multiply_with_dims(node_df)

        if unit is not None and result_df is not None:
            result_df = result_df.ensure_unit(VALUE_COLUMN, unit)

        return result_df

    def check(self):  # noqa: C901
        df = self.get_output_pl()
        for m in self.output_metrics.values():
            # Nulls are valid outputs; NaN and infinity are not.
            nans = df.filter(pl.col(m.column_id).is_nan())
            if len(nans):
                raise NodeError(self, 'Output has NaNs in column %s' % m.column_id)
            if df[m.column_id].is_infinite().any():
                raise NodeError(self, 'Output has infinite values in column %s' % m.column_id)

        if self._baseline_values is not None:
            bdf = self._baseline_values
            for m in self.output_metrics.values():
                nulls = bdf.filter(pl.col(m.column_id).is_null() | pl.col(m.column_id).is_nan())
                if len(nulls):
                    raise NodeError(self, 'Baseline output has nulls or NaNs in column %s' % m.column_id)
                if bdf[m.column_id].is_infinite().any():
                    raise NodeError(self, 'Baseline output has infinite values in column %s' % m.column_id)

        try:
            dm = DimensionalMetric.from_node(self)
        except Exception as e:
            raise NodeError(self, f'Error creating DimensionalMetric: {e}') from e
        if dm is not None:
            for v in dm.values:
                if math.isnan(v):
                    raise NodeError(self, 'Output metric has NaNs')
                if math.isinf(v):
                    raise NodeError(self, 'Output metric has infinite values')

    def _filter_measure_datapoint_years(self, df: ppl.PathsDataFrame, dims: list[VisualizationNodeDimension]) -> list[int]:
        for dim in dims:
            if dim.categories is not None:
                df = df.filter(pl.col(dim.id).is_in(dim.categories))
            if dim.flatten:
                df = df.paths.sum_over_dims(dim.id)
        return df[YEAR_COLUMN].unique().sort().to_list()

    def _get_measure_datapoint_years(self, n: DatasetNode, dims: list[VisualizationNodeDimension]) -> list[int]:
        data_col = 'ObservedDataPoint'

        df = n.get_filtered_dataset_df()
        if data_col in df.columns:
            df = df.filter(pl.col(data_col)).drop(data_col)
            df = n.drop_unnecessary_levels(df, droplist=['Description', 'FromMeasureDataPoint'])
            df = n.rename_dimensions(df)
            df = n.convert_names_to_ids(df)
            return self._filter_measure_datapoint_years(df, dims)
        return []

    def get_measure_datapoint_years(self, dims: list[VisualizationNodeDimension]) -> list[int]:
        """Get the years with measure data points from this node or its input nodes."""
        # FIXME: This should probably be in the future "datapoint metadata" column instead.
        from nodes.actions.action import ActionNode
        from nodes.gpc import DatasetNode

        if isinstance(self, DatasetNode):
            return self._get_measure_datapoint_years(self, dims)

        years = set[int]([])
        if self.input_dataset_instances:
            for ds in self.input_dataset_instances:
                if 'framework_measure_data' in ds.tags or 'city_data' in ds.tags:
                    get_obs_years = getattr(ds, 'get_observation_years', None)
                    if get_obs_years is not None:
                        years.update(get_obs_years())
                    else:
                        data_col = 'ObservedDataPoint'
                        df = ds.get_copy()
                        if data_col in df.columns:
                            df = df.filter(pl.col(data_col))
                            years.update(self._filter_measure_datapoint_years(df, dims))

        for n in self.input_nodes:
            if issubclass(type(n), ActionNode):
                continue
            if n.id in ['energy_use_intensity_change_new', 'relative_transport_mode_switches']:
                continue  # Last resort to get rid of non-observed data
            years.update(n.get_measure_datapoint_years(dims))
        return sorted(years)

    def get_explanation(self) -> str:
        """
        Get combined explanations: static (from config) and runtime (from computation).

        Static explanations are generated from node configurations on first use.
        Runtime explanations are collected during node computation.
        Both are merged when this method is called.
        """
        from .explanations import explanation_to_html

        parts = []
        nes = self.context.get_node_explanation_system()
        if nes is not None:
            # Get static explanations (from node config)
            static_exp = nes.explanations.get(self.id)
            if static_exp:
                parts.extend(explanation_to_html(static_exp))

        # Get runtime explanations (from DataFrame operations during computation)
        warnings = self.context.instance.features.show_category_warnings
        if warnings:
            try:
                runtime_explanations = self.get_output_pl()._explanation
            except NodeError:
                # get_output_pl has already recorded the failure on the node. In tolerant
                # mode the editor must still be able to render its static explanation and
                # inspect that status/error instead of losing the whole GraphQL field.
                if not self.context.tolerate_node_failures:
                    raise
                runtime_explanations = None
            if runtime_explanations:
                cat = _('Category warnings')
                parts.append(f'<p><strong>{cat}:</strong></p><ul>')
                dim = _('Dimension')
                parts.extend(f'<li>{dim}: {exp}</li>' for exp in runtime_explanations)
                parts.append('</ul>')

        return ''.join(parts)

    def check_pipeline_compatibility(
        self,
        df: ppl.PathsDataFrame,
        target_node: Node | None,
        metric: str | None,
    ) -> None:
        """Compare legacy node execution against execution through lowered pipeline IR."""

        from nodes.pipeline.compat import PipelineCompatibleNode

        if not isinstance(self, PipelineCompatibleNode):
            return

        comparison = compare_node_with_lowered_pipeline(self, df, target_node=target_node, metric=metric)
        if not comparison.success:
            raise NodeError(self, 'Pipeline compatibility check failed')
