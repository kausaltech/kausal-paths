from __future__ import annotations

from enum import StrEnum
from functools import cached_property
from typing import TYPE_CHECKING, Annotated, Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from kausal_common.i18n.pydantic import I18nBaseModel, I18nString

from paths.identifiers import DatasetIdentifier, MetricIdentifier, MixedCaseIdentifier
from paths.refs import ActionGroupRef, NodeRef, PortRef, QuantityKindRef

from nodes.constants import DecisionLevel
from nodes.goals import NodeGoals
from nodes.pipeline.ir import PipelineSpec
from nodes.units import Unit
from nodes.visualizations import NodeVisualizations
from params.discover import AnyParameter

from .port_def import InputPortDef, OutputPortDef
from .transform_def import (
    AssignDimensionOp,
    BackfillOp,
    DropNullsOp,
    EdgeTransformOp,
    EnsureUnitOp,
    ExtendFutureOp,
    ExtendHistoryOp,
    ExtendOp,
    FilterColumnOp,
    FilterDimensionOp,
    FilterTemporalOp,
    IndexTemporalOp,
    InterpolateOp,
    PortTransformOp,
    RemapLegacyYearsOp,
    RenameColumnOp,
    RenameItemOp,
    SelectMetricOp,
    SetForecastFromOp,
    TagOperationOp,
    forecast_from_transformations,
    unit_from_transformations,
    without_transformations,
)

if TYPE_CHECKING:
    from uuid import UUID


class ColumnDatasetFilterDef(BaseModel):
    model_config = ConfigDict(extra='forbid')

    column: str
    value: str | None = None
    values: list[str] = Field(default_factory=list)
    ref: str | None = None
    drop_col: bool = True
    exclude: bool = False
    flatten: bool = False
    allow_no_match: bool = False

    @model_validator(mode='after')
    def validate_model(self) -> ColumnDatasetFilterDef:
        if sum([bool(self.value), bool(self.values), bool(self.ref)]) > 1:
            raise ValueError('Cannot specify multiple filter criteria for the same column')
        return self


class DimensionDatasetFilterDef(BaseModel):
    model_config = ConfigDict(extra='forbid')

    dimension: str
    groups: list[str] = Field(default_factory=list)
    categories: list[str] = Field(default_factory=list)
    assign_category: str | None = None
    flatten: bool = False


class RenameItemDatasetFilterDef(BaseModel):
    model_config = ConfigDict(extra='forbid')

    rename_item: str
    value: str
    allow_missing: bool = False


class RenameColumnDatasetFilterDef(BaseModel):
    model_config = ConfigDict(extra='forbid')

    rename_col: str
    value: str | None = None


type InputDatasetFilterDef = (
    ColumnDatasetFilterDef | DimensionDatasetFilterDef | RenameItemDatasetFilterDef | RenameColumnDatasetFilterDef
)


def input_dataset_filter_to_ops(filter_def: InputDatasetFilterDef) -> list[PortTransformOp]:
    """
    Convert one legacy input-dataset filter into port transformations.

    A legacy dimension filter conflates filtering and assignment, so it can
    expand into two ops. The runtime applies the branches in the order
    reproduced here: filter (by group or category) or assign, then flatten.
    """
    if isinstance(filter_def, ColumnDatasetFilterDef):
        return [FilterColumnOp(**filter_def.model_dump())]
    if isinstance(filter_def, DimensionDatasetFilterDef):
        ops: list[PortTransformOp] = []
        if filter_def.assign_category is not None and not filter_def.groups and not filter_def.categories:
            ops.append(AssignDimensionOp(dimension=filter_def.dimension, category=filter_def.assign_category))
            if filter_def.flatten:
                ops.append(FilterDimensionOp(dimension=filter_def.dimension, flatten=True))
            return ops
        if filter_def.assign_category is not None:
            raise ValueError(
                f'Dimension filter for {filter_def.dimension!r} both selects and assigns categories;'
                + ' the runtime ignores the assignment, so the intent is unclear'
            )
        return [
            FilterDimensionOp(
                dimension=filter_def.dimension,
                groups=filter_def.groups,
                categories=filter_def.categories,
                flatten=filter_def.flatten,
            )
        ]
    if isinstance(filter_def, RenameColumnDatasetFilterDef):
        return [RenameColumnOp(column=filter_def.rename_col, new_name=filter_def.value)]
    assert isinstance(filter_def, RenameItemDatasetFilterDef)
    col, old_item = filter_def.rename_item.split('|', 1)
    return [RenameItemOp(column=col, old_item=old_item, new_item=filter_def.value, allow_missing=filter_def.allow_missing)]


class InputDatasetDef(I18nBaseModel):
    """Definition of an input dataset attached to a node."""

    model_config = ConfigDict(extra='forbid')

    id: DatasetIdentifier
    binding_owner: Literal['framework', 'instance'] = 'framework'
    """Ownership of the input port's bindings, independent of the dataset schema."""
    tags: list[str] = Field(default_factory=list)
    interpolate: bool | None = None
    """
    Materialize interior years and fill each metric series linearly.

    Tri-state on purpose. ``None`` means the author said nothing, so the consuming node
    class decides via ``interpolates_input_datasets_by_default``; ``True`` and ``False`` are
    both authored answers and neither yields to the class. A plain ``bool`` cannot express
    this: ``False`` would be the field default, so "turned off" and "not mentioned" would be
    the same value -- and they behave oppositely on ``AdditiveNode2``, whose default is on.

    The distinction has to survive ``DatasetPortSpec``, which keeps only the compiled
    pipeline. It does, because an unauthored flag stays ``None`` there instead of decaying
    into ``False``. It did not when this was a ``bool``: ``interpolate: false`` was dropped
    from ``model_fields_set`` on the way back and the class default silently reinstated the
    op -- so the flag could not be turned off at all on the rebuilt node classes.

    ``backfill``, ``extend_history``, ``extend_future`` and ``extend`` need no such state: no node class defaults
    them on, so "not mentioned" and "off" mean the same thing for them.
    """
    backfill: bool = False
    """Copy each category's first known value backwards over the nulls that precede it."""
    extend_history: bool = False
    """Carry each series' first value back to the minimum historical year, creating the years."""
    extend_future: bool = False
    """
    Carry each series' last value into the forecast years only (after ``maximum_historical_year``).

    For a declared state that business as usual keeps, such as a BISKO route. Unlike ``extend``,
    it fills no balance year, and ``DataAvailabilityNode2`` keeps it.
    """
    extend: bool = False
    """Carry the last historical value forward to the model end year."""
    input_dataset: str | None = None
    """DVC dataset identifier override (when different from ``id``)."""
    column: str | None = None
    forecast_from: int | None = None
    filters: list[InputDatasetFilterDef] = Field(default_factory=list)
    dropna: bool | None = None
    min_year: int | None = None
    max_year: int | None = None
    unit: Unit | None = None
    transformations: list[PortTransformOp] | None = None
    """
    The transform pipeline, when the definition came from the DB.

    Authoritative when set: the flat fields above are the YAML-era shape, and
    ``to_transformations()`` converts them into this. Keeping both would mean
    two sources of truth for the same semantics, so only one is ever read —
    see ``DatasetWithFilters.kwargs_from_def``.
    """

    def to_transformations(self) -> list[PortTransformOp]:  # noqa: C901
        """
        Convert the legacy flat fields into the complete ordered pipeline.

        The order reproduces exactly what ``DatasetWithFilters`` used to do in
        hardcoded sequence, so that executing the pipeline literally is
        equivalent to the previous behaviour:

        1. ``rename_column`` — before anything else looks at columns; renames
           can be what makes the selected column (or ``Year``) addressable
        2. ``select_metric`` — alias the bound column to ``Value``, drop its
           nulls, narrow the frame
        3. ``index_temporal`` — put ``Year`` in the index
        4. ``remap_legacy_years`` — placeholder year numbers to real years
        5. ``set_forecast_from`` — forecast synthesis, before the other filters
        6. the remaining filters, in their declared order
        7. ``tag_operation`` — registered dataframe operations, in tag order
        8. ``filter_temporal``, ``drop_nulls``, ``ensure_unit``

        9. ``interpolate``, ``backfill``, ``extend_history``, ``extend_future``,
           ``extend`` — interior gaps, leading nulls, the years back to the
           minimum historical year, the forecast years only, then the trailing
           edge. Together they do what the
           ``extend_all`` operation does, except that ``extend`` marks the
           years it creates as forecast.

        An explicitly supplied pipeline is already authoritative for the flat
        filtering fields. The three booleans remain accepted as YAML and old
        stored-spec shorthands, and are appended to that pipeline here.
        """
        if self.transformations is not None:
            transformations = list(self.transformations)
        else:
            transformations = []
            rename_cols = [f for f in self.filters if isinstance(f, RenameColumnDatasetFilterDef)]
            other_filters = [f for f in self.filters if not isinstance(f, RenameColumnDatasetFilterDef)]
            for filter_def in rename_cols:
                transformations.extend(input_dataset_filter_to_ops(filter_def))
            if self.column is not None:
                transformations.append(SelectMetricOp())
            transformations.append(IndexTemporalOp())
            transformations.append(RemapLegacyYearsOp())
            if self.forecast_from is not None:
                transformations.append(SetForecastFromOp(year=self.forecast_from))
            for filter_def in other_filters:
                transformations.extend(input_dataset_filter_to_ops(filter_def))
            transformations.extend(TagOperationOp(tag=tag) for tag in self.tags)
            if self.min_year is not None or self.max_year is not None:
                transformations.append(FilterTemporalOp(min_year=self.min_year, max_year=self.max_year))
            if self.dropna:
                transformations.append(DropNullsOp())
            if self.unit is not None:
                transformations.append(EnsureUnitOp(unit=self.unit))
        kinds = {op.kind for op in transformations}
        for enabled, op in (
            (self.interpolate, InterpolateOp()),
            (self.backfill, BackfillOp()),
            (self.extend_history, ExtendHistoryOp()),
            (self.extend_future, ExtendFutureOp()),
            (self.extend, ExtendOp()),
        ):
            if enabled and op.kind not in kinds:
                transformations.append(op)
        return transformations


LEGACY_DATASET_SPEC_FIELDS = ('column', 'filters', 'forecast_from', 'dropna', 'min_year', 'max_year', 'unit')
"""The flat fields ``DatasetPortSpec`` used to store before it stored a pipeline."""


def legacy_dataset_spec_to_transformations(data: dict[str, Any]) -> dict[str, Any]:
    """
    Rewrite a stored spec that still has the flat filter fields into a pipeline.

    The migration normalizes storage, but this also runs on read so that rows
    written before it — or by a replica still running older code — convert
    correctly instead of failing validation or silently losing their filters.
    """
    ds_def = InputDatasetDef.model_validate({
        'id': 'placeholder',  # the binding's dataset supplies the real id
        **{key: value for key, value in data.items() if key in LEGACY_DATASET_SPEC_FIELDS and value is not None},
        'tags': data.get('tags') or [],
        'interpolate': data.get('interpolate'),
        'extend': data.get('extend', False),
        'backfill': data.get('backfill', False),
        'extend_history': data.get('extend_history', False),
        'extend_future': data.get('extend_future', False),
        'input_dataset': data.get('input_dataset'),
    })
    return {
        'transformations': [op.model_dump(mode='json') for op in ds_def.to_transformations()],
        'column': ds_def.column,
        'tags': ds_def.tags,
        'input_dataset': ds_def.input_dataset,
    }


class DatasetPortSpec(I18nBaseModel):
    """Computation semantics for a dataset-to-input-port binding."""

    model_config = ConfigDict(extra='forbid')

    transformations: list[PortTransformOp] = Field(default_factory=list)
    """
    The transform pipeline, in execution order.

    This is the whole of what the binding does to its data. The YAML-era flat
    fields (``column``, ``filters``, ``forecast_from``, ``dropna``,
    ``min_year``, ``max_year``, ``unit``, ``interpolate``, ``backfill``,
    ``extend_history``, ``extend_future``, ``extend``) are deliberately absent: they said the
    same things less precisely, and keeping both would leave two sources of
    truth. ``InputDatasetDef`` still has them, because that is where YAML
    enters.
    """

    column: str | None = None
    """
    The metric column this binding selects, or None when it consumes the frame whole.

    Where the selection happens is the ``select_metric`` operation; *what* is
    selected is this, which the bound ``DatasetMetric`` will replace once a port
    carries exactly one metric. Unconstrained ``str`` because legacy wide DVC
    datasets use human-readable labels with spaces (e.g. "Trucks and lorries").
    """

    tags: list[str] = Field(default_factory=list)
    """
    Tags, which pick this dataset out at runtime (``get_input_dataset_pl(tag=...)``).

    Only selection now: the transforming half of the tag mechanism is explicit
    as ``tag_operation`` entries in ``transformations``. A tag can legitimately be
    both, so the list keeps every tag and the pipeline carries the ones that
    name a registered dataframe operation.
    """

    input_dataset: str | None = None
    """DVC dataset identifier override (when different from the bound dataset)."""

    @model_validator(mode='before')
    @classmethod
    def _convert_legacy_shapes(cls, data: Any) -> Any:
        """
        Accept the two spec shapes this field has had before.

        First it stored flat filter fields; then it stored the pipeline under
        ``operations``, before that name was reserved for a node's own
        computation. Rows in either shape convert on read, so deploy order never
        matters; both conversions go away when bindings move to their own table.
        """
        if not isinstance(data, dict):
            return data
        data = dict(data)
        # Retired 2026-08: rows written before removal still carry the key.
        data.pop('output_dimensions', None)
        if 'operations' in data:
            renamed = {key: value for key, value in data.items() if key != 'operations'}
            renamed['transformations'] = data['operations']
            data = renamed
        if 'transformations' not in data and any(key in data for key in LEGACY_DATASET_SPEC_FIELDS):
            return legacy_dataset_spec_to_transformations(cast('dict[str, Any]', data))
        transformations = list(data.get('transformations') or [])
        kinds = {entry.get('kind') if isinstance(entry, dict) else getattr(entry, 'kind', None) for entry in transformations}
        transformations.extend(
            {'kind': field_name}
            for field_name in ('interpolate', 'backfill', 'extend_history', 'extend_future', 'extend')
            if data.pop(field_name, False) and field_name not in kinds
        )
        data['transformations'] = transformations
        return data

    @property
    def forecast_from(self) -> int | None:
        """The year the pipeline starts marking values as forecast. Derived, not stored."""
        return forecast_from_transformations(self.transformations)

    @property
    def unit(self) -> Unit | None:
        """The unit the pipeline coerces to. Derived, not stored."""
        return unit_from_transformations(self.transformations)

    def without_forecast_from(self) -> DatasetPortSpec:
        """Return a copy with forecast synthesis removed, so the dataset default applies."""
        return self.model_copy(update={'transformations': without_transformations(self.transformations, 'set_forecast_from')})

    @classmethod
    def from_input_dataset(cls, ds_def: InputDatasetDef) -> DatasetPortSpec:
        return cls(
            transformations=ds_def.to_transformations(),
            column=ds_def.column,
            tags=list(ds_def.tags),
            input_dataset=ds_def.input_dataset,
        )

    def to_input_dataset(self, *, id: DatasetIdentifier) -> InputDatasetDef:
        """
        Decompile the stored spec back into a definition.

        The three temporal flags are read back off the pipeline rather than left at their
        defaults. They have to be *decided* here: a stored spec is the compiled form, so
        whatever the author said and whatever the node class contributed were both settled
        when ``from_input_dataset`` built it. Returning ``interpolate=None`` would say "nobody
        has decided yet" and invite the loader to apply the class default a second time --
        which is how ``interpolate: false`` came to be silently ignored on every
        ``AdditiveNode2`` binding. Re-deriving them changes nothing downstream, because
        ``to_transformations`` only appends a flag whose op the pipeline does not already have.
        """
        kinds = {op.kind for op in self.transformations}
        return InputDatasetDef(
            id=id,
            transformations=list(self.transformations),
            column=self.column,
            tags=self.tags,
            input_dataset=self.input_dataset,
            interpolate='interpolate' in kinds,
            backfill='backfill' in kinds,
            extend_history='extend_history' in kinds,
            extend_future='extend_future' in kinds,
            extend='extend' in kinds,
        )


class OutputMetricDef(I18nBaseModel):
    """A single output metric produced by a node."""

    id: MetricIdentifier
    label: I18nString | None = None
    unit: Unit
    quantity: QuantityKindRef | None = None
    column_id: MixedCaseIdentifier | None = None
    """DataFrame column name. When None, the loader infers it from context."""


class NodeKind(StrEnum):
    FORMULA = 'formula'
    PIPELINE = 'pipeline'
    ACTION = 'action'
    SIMPLE = 'simple'


class FormulaConfig(BaseModel):
    """Type-specific config for formula nodes."""

    kind: Literal[NodeKind.FORMULA] = NodeKind.FORMULA
    formula: str
    declares_parameters: bool = False
    """
    Whether the node may declare parameters of its own, beside those `FormulaNode` defines.

    Each declared parameter names its `type` (and a category choice its `dimension`); the
    formula reads it by name, or through `select_category(x, dimension=parameter)`. Its id is
    `<node>.<parameter>`, so an outcome page's parameter panel can show it without making it
    global. Off by default, and set per node, while the feature is new.
    """


class PipelineConfig(PipelineSpec):
    """
    Type-specific config for pipeline nodes: the node's own computation.

    Not to be confused with a binding's transformations. A formula is a text
    view of the same config, see ``nodes.pipeline.formula``.
    """

    kind: Literal[NodeKind.PIPELINE] = NodeKind.PIPELINE


class ActionHookMode(StrEnum):
    """What the action's output is, for the node it acts on."""

    ABSOLUTE = 'absolute'
    """An amount in the target's unit, added as it is."""
    RELATIVE = 'relative'
    """A dimensionless share of the target's un-hooked value: -0.3 removes 30 % of it."""


class ActionHookDef(BaseModel):
    """
    An action's contribution added to another node's output.

    The action *acts on* the target: the target computes as it always does, and
    the action's output is added to that result before it is propagated to the
    target's consumers. Contributions only affect years after the last
    historical year, so a hook can never move a historical balance. Hooks never
    feed the target's own calculation; every hook on a port sees the same
    un-hooked value, so their effects add up and each action's effect is
    exactly its own output.

    The hook belongs to the action, so an instance can attach its own actions to
    nodes it inherits from a framework template without owning those nodes.
    """

    node: NodeRef
    """The target node."""
    port: PortRef | None = None
    """The target's output port; may be omitted when the target has a single output."""
    from_port: PortRef | None = None
    """The action's output port; may be omitted when the action has a single output."""
    transformations: list[EdgeTransformOp] = Field(default_factory=list)
    """Dimension operations applied to the action's output, as on an ordinary edge."""
    mode: ActionHookMode = ActionHookMode.ABSOLUTE
    """
    Whether the action gives an amount or a share of the target's un-hooked value.

    A share is turned into an amount where the hook is applied, against the same
    un-hooked value every hook on the port sees, so relative effects add up like
    absolute ones: two shares of -0.2 remove 40 %, not 36 %.
    """

    @property
    def is_relative(self) -> bool:
        return self.mode == ActionHookMode.RELATIVE


class ActionConfig(BaseModel):
    """Type-specific config for action nodes."""

    kind: Literal[NodeKind.ACTION] = NodeKind.ACTION
    formula: str | None = None
    node_class: str
    decision_level: DecisionLevel | None = None
    group: ActionGroupRef | None = None
    parent: NodeRef | None = None
    no_effect_value: float | None = None
    hooks: list[ActionHookDef] = Field(default_factory=list)


class SimpleConfig(BaseModel):
    """Type-specific config for nodes that are fully defined by their Python class."""

    kind: Literal[NodeKind.SIMPLE] = NodeKind.SIMPLE
    node_class: str


TypeConfig = Annotated[
    FormulaConfig | ActionConfig | SimpleConfig | PipelineConfig,
    Field(discriminator='kind'),
]


class NodeSpecExtra(BaseModel):
    """
    Attic for legacy node config fields.

    These fields are passed through to the InstanceLoader config dict
    but are not part of the long-term NodeSpec schema. Each field here
    is a candidate for removal once we stop relying on the corresponding
    YAML-era feature. Durable node semantics should be modeled directly on
    NodeSpec; the desired end state is for this class to be empty.
    """

    historical_values: list[tuple[int, float]] | None = None
    forecast_values: list[tuple[int, float]] | None = None
    input_dataset_processors: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class NodeSpec(I18nBaseModel):
    """
    Computation schema for a node, stored as a SchemaField on NodeConfig.

    Identity and display metadata lives on ``NodeConfig`` and is projected via
    ``NodeSnapshot``. The node kind is encoded by the discriminated
    ``type_config`` union rather than stored separately.
    """

    model_config = ConfigDict(extra='forbid')

    type_config: TypeConfig = Field(default_factory=lambda: SimpleConfig(node_class='simple.AdditiveNode'))

    @property
    def kind(self) -> NodeKind:
        """The node kind, derived from the type-config discriminator."""
        return self.type_config.kind

    # Inputs
    input_ports: list[InputPortDef] = Field(default_factory=list)

    # Outputs
    output_ports: list[OutputPortDef] = Field(default_factory=list)

    # Dimensions. A node's output dimensions are a property of each output port
    # (`OutputPortDef.dimensions`); the node-level list was retired in snapshot v18.
    input_dimensions: list[str] = Field(default_factory=list)

    # Computation
    params: list[AnyParameter] = Field(default_factory=list)
    goals: NodeGoals = Field(default_factory=NodeGoals)
    visualizations: NodeVisualizations = Field(default_factory=NodeVisualizations)
    allow_nulls: bool = False
    node_group: str | None = None

    # Node behaviour flags
    is_outcome: bool = False
    # Show the graph broken down by input node, as a "Sectors" dimension. AdditiveNode always
    # does this; AdditiveNode2 only when this is set (nodes/metric_gen.py).
    show_inputs_as_sectors: bool = False
    # TODO: Replace with a pipeline operation that clips years.
    minimum_year: int | None = None
    action_hooks: bool = False
    """
    Whether an instance inheriting this node may let its own actions act on it (see `ActionHookDef`).

    A framework template has hundreds of nodes, and an action makes sense on few of them: not on
    an emission aggregate, a data-quality figure or a node that only reports. The template opts
    the others in. An instance's own nodes need no permission.
    """

    # Legacy fields — see NodeSpecExtra docstring
    extra: NodeSpecExtra = NodeSpecExtra()

    @cached_property
    def output_port_by_id(self) -> dict[UUID, OutputPortDef]:
        return {port.id: port for port in self.output_ports}

    @cached_property
    def input_port_by_id(self) -> dict[UUID, InputPortDef]:
        return {port.id: port for port in self.input_ports}

    @cached_property
    def input_port_by_identifier(self) -> dict[str, InputPortDef]:
        """Input ports that have a human-readable identifier, keyed by it."""
        return {port.identifier: port for port in self.input_ports if port.identifier is not None}

    @cached_property
    def output_port_by_identifier(self) -> dict[str, OutputPortDef]:
        """Output ports that have a human-readable identifier, keyed by it."""
        return {port.identifier: port for port in self.output_ports if port.identifier is not None}

    @model_validator(mode='after')
    def validate_input_requirements(self) -> NodeSpec:
        input_ids = {port.id for port in self.input_ports}
        for port in self.input_ports:
            if port.validation is not None:
                for dependency in (port.validation.required_if_positive, port.validation.combinations_from_positive):
                    if dependency is not None and dependency not in input_ids:
                        raise ValueError(f'Input port {port.id} validation references unknown input port {dependency}')
        return self

    @model_validator(mode='after')
    def validate_port_identifiers(self) -> NodeSpec:
        """Port identifiers must be unique within their direction, since they name the port."""
        for direction, ports in (('input', self.input_ports), ('output', self.output_ports)):
            seen: set[str] = set()
            for port in ports:
                if port.identifier is None:
                    continue
                if port.identifier in seen:
                    raise ValueError(f'Duplicate {direction} port identifier {port.identifier!r}')
                seen.add(port.identifier)

        output_ids = {port.id for port in self.output_ports}
        paired_output_ids: set[UUID] = set()
        for port in self.input_ports:
            output_id = port.paired_output_port_id
            if output_id is None:
                continue
            if output_id not in output_ids:
                raise ValueError(f'Input port {port.id} pairs with unknown output port {output_id}')
            if output_id in paired_output_ids:
                raise ValueError(f'Multiple input ports pair with output port {output_id}')
            paired_output_ids.add(output_id)
        return self
