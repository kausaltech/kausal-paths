"""
Transform transformations carried by a port binding.

This is the target vocabulary for reshaping data as it arrives at a node
input port, shared by dataset bindings and (eventually) edges. See
`docs/architecture/dimension-constraints.md`.

Two things deliberately absent:

* **Metric selection.** A binding names the single metric it carries (a
  ``DatasetMetric``, or the source's output port). Selecting a column is
  part of the binding's source reference, not an operation.
* **A separate "flatten" op.** Flattening is ``filter_dimension`` with
  ``flatten=True``. The legacy ``FlattenTransformation`` is a port shape
  declaration rather than an operation, and belongs on ``InputPortDef``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, SerializerFunctionWrapHandler, model_serializer

from paths.refs import DimensionCategoryIdentifierRef, DimensionIdentifierRef

from nodes.units import Unit

if TYPE_CHECKING:
    from collections.abc import Sequence

    from nodes.context import Context

type PortBindingKind = Literal['edge', 'dataset']

EDGE_AND_DATASET: frozenset[PortBindingKind] = frozenset({'edge', 'dataset'})
DATASET_ONLY: frozenset[PortBindingKind] = frozenset({'dataset'})
EDGE_ONLY: frozenset[PortBindingKind] = frozenset({'edge'})


class PortTransformOpBase(BaseModel):
    """Common base for port transformations."""

    model_config = ConfigDict(extra='forbid')

    persistent_cache_safe: ClassVar[bool] = False
    """Whether cache_hash_data declares every runtime dependency for durable reuse."""

    cache_version: ClassVar[int] = 1
    """Bump when this operation's implementation changes its materialized output."""

    applies_to: ClassVar[frozenset[PortBindingKind]] = EDGE_AND_DATASET
    """Binding kinds that may carry this operation."""

    @model_serializer(mode='wrap')
    def _serialize_with_kind(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """
        Keep the discriminator even under ``exclude_defaults``.

        ``kind`` always equals its default, so it is the first thing dropped —
        and without it the union cannot be deserialized. Parameterless ops would
        serialize to ``{}``.
        """
        data = handler(self)
        data['kind'] = getattr(self, 'kind')  # noqa: B009  (declared on the subclasses)
        return data

    def cache_hash_data(self, context: Context) -> dict[str, Any]:
        """Describe the authored operation and runtime inputs that determine its output."""
        return {
            'version': self.cache_version,
            'operation': self.model_dump(mode='json'),
        }

    def referenced_parameters(self) -> list[str]:
        """
        Ids of the parameters whose current value this operation's output depends on.

        Such an operation's `cache_hash_data` changes when the parameter does, so whoever
        stores a hash built from it must recompute it rather than keep the first one, and the
        node reading the binding has to hear of the change.
        """
        return []


class FilterDimensionOp(PortTransformOpBase):
    """
    Keep or exclude categories within a dimension, optionally flattening after.

    ``flatten`` sums over the dimension, so it is only valid for structural
    dimensions — ensemble and decomposition axes need explicit reducers.

    ``allow_empty`` declares that the selected categories may be absent from
    the source, so a filter that leaves nothing is a result, not a
    configuration error. Set it where the data is optional by definition.
    """

    persistent_cache_safe = True

    kind: Literal['filter_dimension'] = 'filter_dimension'
    dimension: DimensionIdentifierRef
    groups: list[str] = Field(default_factory=list)
    categories: list[DimensionCategoryIdentifierRef] = Field(default_factory=list)
    exclude: bool = False
    flatten: bool = False
    allow_empty: bool = False

    def cache_hash_data(self, context: Context) -> dict[str, Any]:
        data = super().cache_hash_data(context)
        if self.groups:
            dimension = context.dimensions[self.dimension]
            data['dimension'] = dimension.calculate_hash().hex()
        return data


class AssignDimensionOp(PortTransformOpBase):
    """Tag every row with a fixed category in a dimension the input doesn't have."""

    persistent_cache_safe = True

    kind: Literal['assign_dimension'] = 'assign_dimension'
    dimension: DimensionIdentifierRef
    category: DimensionCategoryIdentifierRef

    def cache_hash_data(self, context: Context) -> dict[str, Any]:
        data = super().cache_hash_data(context)
        dimension = context.dimensions.get(self.dimension)
        data['dimension'] = dimension.calculate_hash().hex() if dimension is not None else None
        return data


class DropNullsOp(PortTransformOpBase):
    """Drop rows with null values."""

    persistent_cache_safe = True

    kind: Literal['drop_nulls'] = 'drop_nulls'


class FilterTemporalOp(PortTransformOpBase):
    """
    Limit the temporal extent of the input.

    ``min_year`` / ``max_year`` are the yearly specialization; a resolution
    field is added when sub-yearly data appears.
    """

    persistent_cache_safe = True

    kind: Literal['filter_temporal'] = 'filter_temporal'
    min_year: int | None = None
    max_year: int | None = None


class FilterColumnOp(PortTransformOpBase):
    """
    Filter on a raw column that is not (yet) a modelled dimension.

    Selecting no row is an error: a raw column's values are not known before the data is,
    so a misspelt value is caught only when it runs. Excluding nothing is not, since an earlier
    filter may already have removed those rows.

    ``allow_no_match`` makes selecting no row an empty input instead. It is for a national
    table keyed by a municipality's own identifier, where a municipality the table does not
    cover cannot fix the miss itself. The node reading the binding records the miss in its
    status (``Node._note_unmatched_filters``), so it stays visible.

    Legacy: wide DVC datasets use human-readable column labels that never
    became dimensions. Prefer ``filter_dimension`` for anything modelled.
    """

    applies_to = DATASET_ONLY

    persistent_cache_safe = True

    kind: Literal['filter_column'] = 'filter_column'
    column: str
    value: str | None = None
    values: list[str] = Field(default_factory=list)
    ref: str | None = None
    drop_col: bool = True
    exclude: bool = False
    flatten: bool = False
    allow_no_match: bool = False

    @model_serializer(mode='wrap')
    def _serialize_with_kind(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data = handler(self)
        data['kind'] = self.kind
        # Added after templates were published: leaving it out when off keeps their content
        # hashes and the cache keys of every other filter unchanged.
        if not self.allow_no_match:
            data.pop('allow_no_match', None)
        return data

    def cache_hash_data(self, context: Context) -> dict[str, Any]:
        data = super().cache_hash_data(context)
        if self.ref is not None:
            parameter = context.get_parameter(self.ref, required=True)
            data['parameter'] = parameter.calculate_hash()
        return data

    def referenced_parameters(self) -> list[str]:
        return [self.ref] if self.ref is not None else []


class RenameColumnOp(PortTransformOpBase):
    """Rename a raw column before anything else looks at it. Legacy."""

    applies_to = DATASET_ONLY

    persistent_cache_safe = True

    kind: Literal['rename_column'] = 'rename_column'
    column: str
    new_name: str | None = None


class RenameItemOp(PortTransformOpBase):
    """Rename one whole value; require it to exist unless an optional compatibility rename is declared. Legacy."""

    applies_to = DATASET_ONLY

    persistent_cache_safe = True
    cache_version = 2
    """2: renames whole values, where 1 replaced substrings."""

    kind: Literal['rename_item'] = 'rename_item'
    column: str
    old_item: str
    new_item: str
    allow_missing: bool = False


class SetForecastFromOp(PortTransformOpBase):
    """
    Mark values from ``year`` onwards as forecast.

    This sets the metric's forecast *qualifier*; it does not add a column.
    See `docs/architecture/metric-dataframe.md`.
    """

    applies_to = DATASET_ONLY

    persistent_cache_safe = True

    kind: Literal['set_forecast_from'] = 'set_forecast_from'
    year: int
    hold_last_value: bool = False
    """
    Leave out the values from ``year`` onwards, so that an extension holds the last earlier value.

    A series with no earlier value keeps its first year only, as history: a
    reference table published for one recent year still reaches the model, and
    is as flat.
    Set by the instance feature ``hold_inputs_after_maximum_historical_year``.
    """


class EnsureUnitOp(PortTransformOpBase):
    """
    Coerce the metric columns to a unit.

    Positional: coercion before or after a flatten is not the same thing.
    Converts columns that already carry a unit and forces the unit on ones
    that don't — a distinction that disappears once a port carries exactly
    one metric and the frame states its unit.
    """

    persistent_cache_safe = True

    kind: Literal['ensure_unit'] = 'ensure_unit'
    unit: Unit


class InterpolateOp(PortTransformOpBase):
    """Linearly fill interior gaps in each metric's yearly series."""

    applies_to = DATASET_ONLY

    kind: Literal['interpolate'] = 'interpolate'


class BackfillOp(PortTransformOpBase):
    """Copy each category's first known value backwards over leading nulls."""

    applies_to = DATASET_ONLY

    kind: Literal['backfill'] = 'backfill'


class ExtendHistoryOp(PortTransformOpBase):
    """
    Carry each series' first value back to the instance's minimum historical year.

    The years it creates take the first year's value and Forecast flag, as the ``extend_all``
    operation does. ``backfill`` only fills nulls in years the frame already has.
    """

    applies_to = DATASET_ONLY

    kind: Literal['extend_history'] = 'extend_history'

    def cache_hash_data(self, context: Context) -> dict[str, Any]:
        data = super().cache_hash_data(context)
        data['minimum_historical_year'] = context.instance.minimum_historical_year
        return data


class ExtendFutureOp(PortTransformOpBase):
    """
    Carry each series' last value into the forecast years only, up to the model end year.

    Unlike ``extend``, it creates no year at or before the instance's last historical year
    (``maximum_historical_year``): a series whose last value is older than that stays empty in
    the balance years it does not reach, and holds that value from the first forecast year on.
    The years it creates are marked as forecast.

    It is the business-as-usual rule for a state the data declares, such as which BISKO route
    applies: in the balance years only what was entered counts, and the forecast keeps the latest
    declaration. So ``DataAvailabilityNode2`` keeps this op where it removes the other temporal
    fills: what it reports for the balance years is still what the source covers.
    """

    applies_to = DATASET_ONLY

    kind: Literal['extend_future'] = 'extend_future'

    def cache_hash_data(self, context: Context) -> dict[str, Any]:
        data = super().cache_hash_data(context)
        data['maximum_historical_year'] = context.instance.maximum_historical_year
        data['model_end_year'] = context.instance.model_end_year
        return data


class ExtendOp(PortTransformOpBase):
    """Carry the last historical value forward to the instance model end year."""

    applies_to = DATASET_ONLY

    kind: Literal['extend'] = 'extend'

    def cache_hash_data(self, context: Context) -> dict[str, Any]:
        data = super().cache_hash_data(context)
        data['model_end_year'] = context.instance.model_end_year
        return data


# --- Legacy stage markers ---------------------------------------------------
#
# These exist so the pipeline is the *complete* recipe and the executor can be
# a single literal pass over it. Each one marks where a stage of the old
# hardcoded loading sequence happened, and each is expected to disappear:
# `select_metric` and `index_temporal` once a port carries one metric over a
# frame that states its own temporal axis, `remap_legacy_years` with the DVC
# datasets that need it, `tag_operation` with the tag mechanism itself.


class SelectMetricOp(PortTransformOpBase):
    """
    Marker for where the binding's metric is picked out of a wide frame.

    Carries no parameters: which metric is selected is the binding's source
    reference, so there is exactly one place to edit it. This op only says
    *when* the selection happens relative to the other transformations, which
    matters because renames may have to run first to make the column
    addressable.
    """

    applies_to = DATASET_ONLY

    persistent_cache_safe = True

    kind: Literal['select_metric'] = 'select_metric'


class IndexTemporalOp(PortTransformOpBase):
    """Marker for adding the temporal column to the frame's index."""

    applies_to = DATASET_ONLY

    persistent_cache_safe = True

    kind: Literal['index_temporal'] = 'index_temporal'


class RemapLegacyYearsOp(PortTransformOpBase):
    """
    Marker for remapping placeholder year numbers to real years.

    Legacy DVC datasets encode the reference year as 0 or 1 and the target
    year as 100 or 101. Parameterless: the years come from the instance.
    """

    applies_to = DATASET_ONLY

    persistent_cache_safe = True

    kind: Literal['remap_legacy_years'] = 'remap_legacy_years'

    def cache_hash_data(self, context: Context) -> dict[str, Any]:
        data = super().cache_hash_data(context)
        instance = context.instance
        data['timeline'] = {
            'reference_year': instance.reference_year,
            'target_year': instance.target_year,
        }
        return data


class TagOperationOp(PortTransformOpBase):
    """
    Apply a named dataframe operation registered under a tag.

    Makes the operation half of the legacy ``tags`` mechanism explicit and
    ordered. Tags used to *select* a dataset rather than transform it stay
    on the binding.
    """

    applies_to = DATASET_ONLY

    kind: Literal['tag_operation'] = 'tag_operation'
    tag: str

    def cache_hash_data(self, context: Context) -> dict[str, Any]:
        """Hash the Context surface available to registered dataframe operations."""
        data = super().cache_hash_data(context)
        instance = context.instance
        data['timeline'] = {
            'reference_year': instance.reference_year,
            'target_year': instance.target_year,
            'model_end_year': instance.model_end_year,
            'minimum_historical_year': instance.minimum_historical_year,
            'maximum_historical_year': instance.maximum_historical_year,
        }
        data['dimensions'] = {
            dimension_id: dimension.calculate_hash().hex() for dimension_id, dimension in sorted(context.dimensions.items())
        }
        return data


# --- Legacy edge vocabulary -------------------------------------------------
#
# Edges said the same things in different words, and their stored rows still
# do. These are union members so that one column can hold either kind's
# transformations without converting data, and so that the applicability rules
# keep them apart. `select_categories` and `assign_category` are
# `filter_dimension` and `assign_dimension` under other names;
# `flatten` is not a transformation at all — see the note in
# `docs/architecture/dimension-constraints.md` — and moves onto `InputPortDef`
# when required dimensions become authored rather than observed.


class SelectCategoriesTransformation(PortTransformOpBase):
    """Filter or select categories within a dimension, optionally flattening afterward."""

    applies_to = EDGE_ONLY

    kind: Literal['select_categories'] = 'select_categories'
    dimension: DimensionIdentifierRef
    categories: list[DimensionCategoryIdentifierRef] = Field(default_factory=list)
    flatten: bool = False
    exclude: bool = False


class AssignCategoryTransformation(PortTransformOpBase):
    """Assign a fixed category to a (possibly new) dimension."""

    applies_to = EDGE_ONLY

    kind: Literal['assign_category'] = 'assign_category'
    dimension: DimensionIdentifierRef
    category: DimensionCategoryIdentifierRef


class FlattenTransformation(PortTransformOpBase):
    """
    Declares that the edge output must carry a dimension.

    Misnamed: it does not flatten. It only ever comes from a bare
    `to_dimensions` entry, and the runtime skips such entries, so its whole
    effect is that its dimension joins the set asserted against the output.
    """

    applies_to = EDGE_ONLY

    kind: Literal['flatten'] = 'flatten'
    dimension: DimensionIdentifierRef


type EdgeTransformation = SelectCategoriesTransformation | AssignCategoryTransformation | FlattenTransformation


EdgeTransformOp = (
    FilterDimensionOp
    | AssignDimensionOp
    | DropNullsOp
    | FilterTemporalOp
    | EnsureUnitOp
    | SelectCategoriesTransformation
    | AssignCategoryTransformation
    | FlattenTransformation
)
"""
What an edge binding may *store*: the edge-applicable current vocabulary plus
the legacy kinds that existing rows still carry. Narrower than what an edge can
currently *execute* — the runtime consumes only the dimension ops until
``_get_output_for_target()`` runs the shared executor — which the mutation
input types enforce.

A plain union assignment rather than a ``kind``-discriminated ``type`` alias
because Django's migration writer can serialize nothing else. In Python 3.14,
``type EdgeTransformOp = ...`` creates an iterable ``TypeAliasType`` that the
writer recursively expands as ``Unpack[EdgeTransformOp]``. The unique ``kind``
literals still select the member during validation.
"""


type PortTransformOp = Annotated[
    FilterDimensionOp
    | AssignDimensionOp
    | DropNullsOp
    | FilterTemporalOp
    | FilterColumnOp
    | RenameColumnOp
    | RenameItemOp
    | SetForecastFromOp
    | EnsureUnitOp
    | InterpolateOp
    | BackfillOp
    | ExtendHistoryOp
    | ExtendFutureOp
    | ExtendOp
    | SelectMetricOp
    | IndexTemporalOp
    | RemapLegacyYearsOp
    | TagOperationOp
    | SelectCategoriesTransformation
    | AssignCategoryTransformation
    | FlattenTransformation,
    Field(discriminator='kind'),
]


StoredPortTransformOp = (
    FilterDimensionOp
    | AssignDimensionOp
    | DropNullsOp
    | FilterTemporalOp
    | FilterColumnOp
    | RenameColumnOp
    | RenameItemOp
    | SetForecastFromOp
    | EnsureUnitOp
    | InterpolateOp
    | BackfillOp
    | ExtendHistoryOp
    | ExtendFutureOp
    | ExtendOp
    | SelectMetricOp
    | IndexTemporalOp
    | RemapLegacyYearsOp
    | TagOperationOp
    | SelectCategoriesTransformation
    | AssignCategoryTransformation
    | FlattenTransformation
)
"""
The members of ``PortTransformOp`` as a plain union assignment, for ORM
``SchemaField`` columns storing the full pipeline vocabulary. Like
``EdgeTransformOp``, this exists because Django's migration writer can
serialize a plain union but not a ``type`` alias; the unique ``kind``
literals still select the member during validation.
"""


def forecast_from_transformations(transformations: Sequence[PortTransformOp]) -> int | None:
    """Return the year the pipeline starts marking values as forecast, if any."""
    for op in transformations:
        if isinstance(op, SetForecastFromOp):
            return op.year
    return None


def unit_from_transformations(transformations: Sequence[PortTransformOp]) -> Unit | None:
    """Return the unit the pipeline ends up coercing to, if any."""
    for op in reversed(transformations):
        if isinstance(op, EnsureUnitOp):
            return op.unit
    return None


def resolve_metric_columns(
    metric_keys: list[str],
    transformations: Sequence[PortTransformOp],
) -> tuple[dict[str, str], list[str]]:
    """
    Trace each schema metric through the binding's pipeline to the column the node sees.

    Returns ``(metric_key -> delivered column name, metric keys the pipeline drops)``.

    The pipeline is what stands between the dataset's own column names and the
    node's: a wide DVC dataset is routinely renamed into the node's metric
    columns (``Suorite`` -> ``mileage``) and its unused columns dropped, so
    pairing on the raw schema names compares two things that were never meant
    to match. Ops are replayed in execution order, since a later op names the
    column as an earlier one left it.
    """
    delivered: dict[str, str] = {key: key for key in metric_keys}
    dropped: list[str] = []
    for op in transformations:
        if isinstance(op, RenameColumnOp):
            if op.new_name is None:
                continue
            for key, column in delivered.items():
                if column == op.column:
                    delivered[key] = op.new_name
        elif isinstance(op, FilterColumnOp) and op.drop_col:
            for key, column in list(delivered.items()):
                if column == op.column:
                    del delivered[key]
                    dropped.append(key)
    return delivered, dropped


TEMPORAL_FILL_KINDS = frozenset({'interpolate', 'backfill', 'extend_history', 'extend_future', 'extend'})
"""Pipeline kinds hidden temporarily from GraphQL for old model-editor compatibility."""


def visible_transformations(transformations: Sequence[PortTransformOp]) -> list[PortTransformOp]:
    """Return the transformations understood by independently deployed older UIs."""
    return [op for op in transformations if op.kind not in TEMPORAL_FILL_KINDS]


def preserve_temporal_fill_transformations(
    replacements: Sequence[PortTransformOp],
    previous: Sequence[PortTransformOp],
) -> list[PortTransformOp]:
    """Replace the GraphQL-visible recipe while retaining its hidden temporal tail."""
    return [*replacements, *(op for op in previous if op.kind in TEMPORAL_FILL_KINDS)]


def with_forecast_from(
    transformations: Sequence[PortTransformOp], year: int, *, hold_last_value: bool = False
) -> list[PortTransformOp]:
    """
    Insert forecast synthesis into a pipeline that has none.

    Placed where the converter puts it — after the temporal stages, before the
    other filters — so a default inherited from the dataset behaves exactly like
    one declared on the binding.
    """
    ops = list(transformations)
    if any(isinstance(op, SetForecastFromOp) for op in ops):
        return ops
    anchors = ('index_temporal', 'remap_legacy_years', 'select_metric')
    insert_at = 0
    for index, op in enumerate(ops):
        if op.kind in anchors:
            insert_at = index + 1
    ops.insert(insert_at, SetForecastFromOp(year=year, hold_last_value=hold_last_value))
    return ops


def modernized_transformations(transformations: Sequence[PortTransformOp]) -> list[PortTransformOp]:
    """
    Rewrite legacy edge kinds into the current vocabulary.

    ``select_categories`` and ``assign_category`` say exactly what
    ``filter_dimension`` and ``assign_dimension`` say. Legacy ``flatten``
    entries are declarations, not operations, so they are deliberately
    omitted. Snapshot/runtime adapters that still need their declared
    dimension must extract it before calling this function.
    """
    out: list[PortTransformOp] = []
    for op in transformations:
        match op:
            case SelectCategoriesTransformation():
                out.append(
                    FilterDimensionOp(
                        dimension=op.dimension,
                        categories=list(op.categories),
                        exclude=op.exclude,
                        flatten=op.flatten,
                    )
                )
            case AssignCategoryTransformation():
                out.append(AssignDimensionOp(dimension=op.dimension, category=op.category))
            case FlattenTransformation():
                continue
            case _:
                out.append(op)
    return out


def without_transformations(transformations: Sequence[PortTransformOp], *kinds: str) -> list[PortTransformOp]:
    """Return the pipeline with every operation of the given kinds removed."""
    return [op for op in transformations if op.kind not in kinds]


def unsupported_transformations_for_binding(
    transformations: Sequence[PortTransformOp],
    binding_kind: PortBindingKind,
) -> list[PortTransformOp]:
    """Return the transformations that the given binding kind may not carry."""
    return [op for op in transformations if binding_kind not in type(op).applies_to]
