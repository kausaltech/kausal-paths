"""
Find dataset bindings that leave dataset dimensions unaccounted for.

A multi-metric dataset carries every dimension that any of its metrics uses. A binding
that reads one metric must drop, select, sum over or use each of those dimensions; one it
leaves unaccounted for is a structural conflict with the node's declared input dimensions.

The YAML loader hides these conflicts. It trims from each binding the dimensions its
metric has no values in, learned from the DVC data (`absent_key_columns`), and it never
reports the structural check's conflicts anyway. A database-sourced instance is checked
against the dataset's whole schema instead, and the conflicts block publishing in the
model editor ("Dimensions {...} contradict {...}"). So a YAML instance looks clean until
it is synced to the database and someone tries to publish it.

`check_graph` runs the structural check the way publication does: it removes the
data-derived trimming, solves the graph, and reports two kinds of binding.

1. A binding whose structural output still has a column its metric leaves empty, whatever
   the node declares. Structure and runtime then disagree on the binding's shape, which
   matters most where nodes no longer declare their dimensions and the extra column would
   flow into the inferred ones.
2. Where a node does declare its input dimensions and is in conflict, any dimension
   beyond them.

Each extra dimension is classified from the data, so the author knows what to do:

* empty: the metric has no values in that column. `- column: <dim>` drops it and changes
  no output.
* partly filled: the metric has values in some rows only. Needs a decision.
* filled: the metric uses the dimension. Either the node should declare it, or the
  binding should select categories or sum over it (`flatten: true`).

Used by `tools/check_binding_dimensions.py` (the command line, `--fix` and the pre-push
hook) and by `manage.py test_instance`. Why the check exists and when to remove it:
`docs/binding-dimension-check.md`. In short, it is a stopgap for multi-metric datasets
with empty dimension columns: once every dataset has only dimensions all its metrics use,
the check finds nothing by construction and should be deleted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from common import polars as ppl
from nodes.constraints.values import BindingValue
from nodes.defs.binding_def import DatasetBindingDef
from nodes.instance_graph import InstanceGraph

if TYPE_CHECKING:
    from uuid import UUID

    from nodes.constraints.values import ConstraintConflict
    from nodes.context import Context
    from nodes.defs.graph import DatasetMeta, DatasetMetricMeta

type DimensionState = Literal['empty', 'partly filled', 'filled', 'no data']

PROBLEM_CODE = 'unaccounted_dataset_dimensions'


@dataclass
class BindingFinding:
    node_id: str
    dataset_id: str
    metric: str
    declared: list[str]
    extra: dict[str, DimensionState]

    @property
    def droppable(self) -> list[str]:
        return [dim for dim, state in self.extra.items() if state == 'empty']

    @property
    def message(self) -> str:
        dims = ', '.join(f'{dim} ({state})' for dim, state in self.extra.items())
        text = f'Binding {self.dataset_id}:{self.metric} of node {self.node_id} leaves dataset dimensions unaccounted for: {dims}'
        if self.droppable:
            text += '. Drop the empty ones with `filters: - column: <dimension>`'
        return text


@dataclass
class BindingDimensionReport:
    findings: list[BindingFinding] = field(default_factory=list)
    other_conflicts: list[str] = field(default_factory=list)
    unchecked: list[str] = field(default_factory=list)


def unshaped_dvc_datasets(graph: InstanceGraph) -> list[str]:
    """Return the bound DVC datasets whose columns the graph does not know."""
    bound = {b.dataset_uuid for b in graph.bindings if isinstance(b, DatasetBindingDef)}
    return sorted(
        dataset.identifier
        for dataset in graph.datasets
        if dataset.id in bound
        and dataset.identifier is not None
        and not dataset.is_external_placeholder
        and not dataset.declared_dimension_ids
        and dataset.dimensions_known is not True
    )


def structural_graph(graph: InstanceGraph) -> InstanceGraph:
    """Return the same graph without the dimension trimming learned from the DVC data."""
    data = graph.model_dump(mode='json')
    for dataset in data['datasets']:
        for metric in dataset['metrics']:
            metric.pop('absent_key_columns', None)
            metric.pop('partial_key_columns', None)
    return InstanceGraph.model_validate(data)


def _dimension_state(metric: DatasetMetricMeta, dim: str) -> DimensionState:
    if dim in metric.absent_key_columns:
        return 'empty'
    if dim in metric.partial_key_columns:
        return 'partly filled'
    return 'filled'


def _metric_has_values(context: Context, dataset_id: str, metric: str, cache: dict[tuple[str, str], bool]) -> bool:
    """
    Tell whether the metric has any value at all in the DVC dataset.

    The recorded shape lists the columns a metric has values in, which is empty both for a
    metric with no values and for a genuinely scalar one. A data-entry template's datasets
    are the common case of the first: every column then looks empty although the nodes use
    them, so a column is only called empty where the metric has values elsewhere.
    """
    key = (dataset_id, metric)
    if key not in cache:
        try:
            frame = ppl.from_dvc_dataset(context.load_dvc_dataset(dataset_id))
        except Exception:  # an unreadable dataset counts as one without values: suggest nothing
            cache[key] = False
        else:
            if metric not in frame.columns:
                cache[key] = False
            else:
                column = frame[metric]
                valued = column.is_not_null()
                if column.dtype.is_float():
                    valued &= ~column.is_nan()
                cache[key] = bool(valued.any())
    return cache[key]


def _conflict_node_ids(graph: InstanceGraph, conflict: ConstraintConflict) -> set[UUID]:
    """Return the nodes a conflict touches, through its value and its origins."""
    binding_nodes = {b.id: b.port_ref.node_uuid for b in graph.bindings}
    node_ids: set[UUID] = set()
    candidates: list[object] = [conflict.value, *conflict.origins]
    for item in candidates:
        node_id = getattr(item, 'node_id', None)
        if node_id is not None:
            node_ids.add(node_id)
        binding_id = getattr(item, 'binding_id', None)
        if binding_id is not None and (node_uuid := binding_nodes.get(binding_id)) is not None:
            node_ids.add(node_uuid)
    return node_ids


def extra_dimensions(
    metric: DatasetMetricMeta, produced: set[str], declared: list[str], *, in_conflict: bool, valued: bool
) -> dict[str, DimensionState]:
    """
    Return the binding's dimensions to report, each with its state.

    Two tests, so that the check keeps working as nodes stop declaring their dimensions: a
    column the metric leaves empty must be dropped explicitly whatever the node says, because
    otherwise structure and runtime disagree on the binding's shape; and where the node does
    declare dimensions and is in conflict, anything beyond them is reported.

    A metric with no values at all, as in a data-entry template's datasets, makes every
    column look empty, so the first test is skipped for it, and a column it reaches through
    the second is never offered for dropping.
    """
    empty = {dim for dim in produced if _dimension_state(metric, dim) == 'empty'} if valued else set()
    undeclared = produced - set(declared) if declared and in_conflict else set()
    states: dict[str, DimensionState] = {}
    for dim in sorted(empty | undeclared):
        state = _dimension_state(metric, dim)
        states[dim] = 'no data' if state == 'empty' and not valued else state
    return states


def check_graph(graph: InstanceGraph, context: Context) -> BindingDimensionReport:
    """
    Check every dataset binding of a YAML-loaded graph against the dataset's whole schema.

    The graph must come from the YAML loader, which records each metric's empty columns;
    a database-sourced graph has none recorded, and its conflicts are reported by the
    ordinary constraint solve already. DVC datasets whose shape is not recorded yet are
    reported as unchecked, not loaded here.
    """
    report = BindingDimensionReport(unchecked=[f'{identifier}: no recorded shape' for identifier in unshaped_dvc_datasets(graph)])

    structural = structural_graph(graph)
    result = structural.solve_constraints()

    conflicted: set[UUID] = set()
    for conflict in result.conflicts:
        conflicted |= _conflict_node_ids(structural, conflict)

    datasets: dict[UUID, DatasetMeta] = {dataset.id: dataset for dataset in graph.datasets}
    has_values: dict[tuple[str, str], bool] = {}
    dimension_ids = {dim.id: dim.identifier for dim in structural.dimensions}
    explained: set[UUID] = set()
    for binding in structural.bindings:
        node_uuid = binding.port_ref.node_uuid
        if not isinstance(binding, DatasetBindingDef) or node_uuid is None:
            continue
        if binding.dataset_uuid is None or binding.metric_uuid is None:
            continue
        shape = result.shapes.get(BindingValue(binding.id))
        node = structural.node_by_id[node_uuid]
        dataset = datasets[binding.dataset_uuid]
        metric = dataset.metric_by_id[binding.metric_uuid]
        if shape is None or shape.dimensions is None:
            report.unchecked.append(f'{node.identifier} <- {dataset.identifier}:{metric.identifier}: binding shape unknown')
            continue
        declared = list(node.spec.input_dimensions or [])
        produced = {dimension_ids[dim] for dim in shape.dimensions if dim in dimension_ids}
        has_empty = any(_dimension_state(metric, dim) == 'empty' for dim in produced)
        valued = not has_empty or (
            dataset.identifier is not None
            and metric.identifier is not None
            and _metric_has_values(context, dataset.identifier, metric.identifier, has_values)
        )
        if not valued:
            report.unchecked.append(f'{node.identifier} <- {dataset.identifier}:{metric.identifier}: metric has no values')
        states = extra_dimensions(metric, produced, declared, in_conflict=node_uuid in conflicted, valued=valued)
        if not states:
            continue
        explained.add(node_uuid)
        report.findings.append(
            BindingFinding(
                node_id=node.identifier or str(node_uuid),
                dataset_id=dataset.identifier or str(dataset.id),
                metric=metric.identifier or str(metric.id),
                declared=declared,
                extra=states,
            )
        )

    for conflict in result.conflicts:
        if not _conflict_node_ids(structural, conflict) & explained:
            report.other_conflicts.append(conflict.message)
    return report
