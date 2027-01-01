"""
Write half of the parse-only sync: apply a parsed ``InstanceSnapshot`` to the DB.

The parse half (``nodes/instance_parser.py``) is DB-free; everything that
requires database state — resolving dataset-metric bindings against the
dataset schemas, writing rows — lives here. The pairing itself is pure and
operates on ``DatasetSchemaInfo`` collected from the ORM, so it can also run
against captured schema state (the parse oracle does this).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, cast
from uuid import uuid3

from django.db import transaction

from loguru import logger

from kausal_common.datasets.models import Dataset, Dataset as DatasetModel, DatasetMetric, DatasetMetricValidationRule
from kausal_common.i18n.pydantic import TranslatedString, get_modeltrans_attrs_from_str, set_i18n_context

from datasets.catalogue import dataset_meta_from_model
from datasets.defs import UNCERTAIN_SPEC_KEY
from datasets.materialization import refresh_dataset_materialization
from datasets.models import DataPointDistribution
from datasets.placeholders import sync_dataset_placeholders_from_snapshot
from datasets.schema_labels import LABELS_DECLARED_SPEC_KEY, default_language, set_metric_label, set_schema_name
from datasets.shape_domain import SHAPE_SPEC_KEY
from datasets.snapshot import metric_column_id
from frameworks.evidence import DEFAULT_QUALITY_SPEC_KEY
from nodes.defs.transform_def import forecast_from_transformations, resolve_metric_columns, without_transformations
from nodes.dimensions import Dimension
from nodes.input_bindings import reconcile_input_bindings
from nodes.instance_loader import InstanceYAMLConfig
from nodes.instance_parser import parse_instance_snapshot
from nodes.instance_serialization import (
    DatasetMetricSource,
    InputBindingSnapshot,
    _dimension_catalog_for,
    dataset_port_match_keys,
    edge_match_keys,
    existing_dataset_port_identities,
    existing_edge_identities,
    group_dataset_bindings,
    match_preserved_uuids,
    ordered_unified_bindings,
    reconcile_snapshot_node_metadata,
)
from nodes.models import DatasetMaterialization, InstanceConfig, NodeConfig, NodeInputPortBinding
from nodes.yaml_port_refs import build_yaml_port_reference_catalog

if TYPE_CHECKING:
    from collections.abc import Hashable, Sequence
    from uuid import UUID

    from kausal_common.i18n.pydantic import I18nString

    from datasets.validation_rules import ValidationRule
    from nodes.defs.graph import DatasetMeta
    from nodes.defs.node_defs import NodeSpec
    from nodes.defs.transform_def import PortTransformOp
    from nodes.instance_serialization import InstanceSnapshot, NodeSnapshot
    from nodes.yaml_port_refs import YamlPortReferenceCatalog


@dataclass
class DatasetSchemaInfo:
    """The slice of a dataset's schema the binding resolution needs."""

    metric_keys: list[str] = field(default_factory=list)
    """Binding keys of the schema's metrics (name, else label, else uuid), in metric order."""

    metric_names: dict[str, str] = field(default_factory=dict)
    """Binding key → snapshot identity (metric name, else uuid) for each metric."""

    forecast_from: int | None = None
    """The dataset-level forecast default (``Dataset.spec.forecast_from``)."""


def collect_dataset_schema_info(ic: InstanceConfig) -> dict[str, DatasetSchemaInfo]:
    """Collect per-dataset schema info for an instance's datasets (by identifier)."""
    db_datasets = _get_db_datasets(ic)
    schema_pks = {ds.schema.pk for ds in db_datasets.values() if ds.schema is not None}
    metrics_by_schema: dict[int, list[DatasetMetric]] = {}
    for metric in DatasetMetric.objects.filter(schema__pk__in=schema_pks).order_by('order'):
        metrics_by_schema.setdefault(metric.schema.pk, []).append(metric)

    result: dict[str, DatasetSchemaInfo] = {}
    for identifier, ds in db_datasets.items():
        if ds.schema is None:
            continue
        info = DatasetSchemaInfo(forecast_from=(ds.spec or {}).get('forecast_from'))
        for metric in metrics_by_schema.get(ds.schema.pk, []):
            key = _dataset_metric_binding_key(metric)
            info.metric_keys.append(key)
            info.metric_names[key] = key
        result[identifier] = info
    return result


def _get_db_datasets(ic: InstanceConfig) -> dict[str, DatasetModel]:
    """Build a lookup of dataset identifier -> DB Dataset for an instance."""
    return {
        ds.identifier: ds
        for ds in DatasetModel.objects.get_queryset().for_instance_config(ic).select_related('schema')
        if ds.identifier
    }


def _dataset_metric_binding_key(metric: DatasetMetric) -> str:
    """Return the metric identifier used in dataset-port bindings: the column it deserializes to."""
    return metric_column_id(metric)


def pair_metrics_to_columns(
    columns: list[str],
    metric_keys: list[str],
    *,
    log_ctx: str,
    transformations: Sequence[PortTransformOp] = (),
) -> list[tuple[str, str]]:
    """
    Pair a column-less binding's dataset schema metrics with node columns.

    Returns ``(port_column, metric_key)`` pairs: which input port delivers
    which source metric. Matching runs on the column each metric is *delivered*
    as, after the binding's renames and drops (see ``resolve_metric_columns``) —
    the raw schema name is only the starting point, and a metric the pipeline
    drops is not missing but deliberately unused, so it pairs with nothing and
    is not warned about.

    Name matches pair first (case-insensitively, since schema metrics are
    lowercase identifiers while node columns are often TitleCase, e.g. ``fuel``
    feeding ``Fuel``); a lone leftover on both sides pairs too, since a single
    remaining metric can only feed the single remaining column. Anything still
    unmatched gets no binding — inventing a mapping would be worse than
    omitting it, and a dangling binding worse than a missing one.
    """
    delivered, dropped = resolve_metric_columns(metric_keys, transformations)
    if dropped:
        logger.debug('%s: schema metrics %s are dropped by the binding pipeline; no binding' % (log_ctx, dropped))
    pairs: list[tuple[str, str]] = []
    remaining_metrics = [key for key in metric_keys if key in delivered]
    remaining_columns = list(columns)
    for column in columns:
        match = next((metric for metric in remaining_metrics if delivered[metric].lower() == column.lower()), None)
        if match is not None:
            pairs.append((column, match))
            remaining_metrics.remove(match)
            remaining_columns.remove(column)
    if len(remaining_metrics) == 1 and len(remaining_columns) == 1:
        pairs.append((remaining_columns[0], remaining_metrics[0]))
        remaining_metrics.clear()
    if remaining_metrics:
        logger.warning('%s: no input port column for schema metrics %s; they get no binding' % (log_ctx, remaining_metrics))
    return pairs


def _promote_dataset_forecast_defaults(ic: InstanceConfig) -> int:
    """
    Promote binding-level forecast years to dataset defaults when unambiguous.

    YAML allows ``forecast_from`` per input-dataset binding. In the DB editor we
    want the common case to be dataset-scoped, with the binding pipeline's
    ``set_forecast_from`` op kept as an override. If all non-null binding years
    for an instance dataset agree, store that year on
    ``Dataset.spec.forecast_from`` and clear matching binding overrides so
    those bindings inherit the dataset default.
    """
    ports_by_dataset: dict[int, list[NodeInputPortBinding]] = defaultdict(list)
    ports = (
        NodeInputPortBinding.objects.filter(instance=ic, dataset__isnull=False).select_related('dataset').order_by('dataset_id')
    )
    for port in ports:
        assert port.dataset_id is not None
        ports_by_dataset[port.dataset_id].append(port)

    materializations = {
        materialization.dataset_id: materialization
        for materialization in DatasetMaterialization.objects.select_for_update().filter(
            dataset_id__in=ports_by_dataset,
        )
    }

    promoted = 0
    for dataset_ports in ports_by_dataset.values():
        dataset = dataset_ports[0].dataset
        assert dataset is not None
        # External placeholders (no real DB dataset content) are loaded via plain DVCDataset at
        # runtime, which has no fallback to Dataset.spec.forecast_from (only DBDataset.from_def
        # does). Promoting for these would clear the binding-level value with nothing left to
        # read it back, silently dropping forecast_from and breaking Forecast-column synthesis.
        if dataset.is_external_placeholder:
            continue
        years = {
            year for port in dataset_ports if (year := forecast_from_transformations(port.transformations or [])) is not None
        }
        if len(years) == 1:
            year = years.pop()
            spec = dict(dataset.spec or {})
            if spec.get('forecast_from') != year:
                spec['forecast_from'] = year
                dataset.spec = spec
                dataset.save(update_fields=['spec'])
                promoted += 1

            changed_ports: list[NodeInputPortBinding] = []
            for port in dataset_ports:
                if forecast_from_transformations(port.transformations or []) == year:
                    port.transformations = without_transformations(port.transformations or [], 'set_forecast_from')
                    changed_ports.append(port)
            if changed_ports:
                NodeInputPortBinding.objects.bulk_update(changed_ports, ['transformations'])

        forecast_from = (dataset.spec or {}).get('forecast_from')
        materialization = materializations.get(dataset.pk)
        if forecast_from is not None and (materialization is None or materialization.forecast_from != forecast_from):
            refresh_dataset_materialization(dataset)

    return promoted


def _binding_columns(spec_column: str | None, node_spec: NodeSpec) -> list[str]:
    """Columns a binding exposes: the selected column, or the node's output columns."""
    if spec_column is not None:
        return [spec_column]
    columns: list[str] = []
    seen: set[str] = set()
    for port in node_spec.output_ports:
        if port.column_id is None:
            continue
        column = str(port.column_id)
        if column not in seen:
            columns.append(column)
            seen.add(column)
    return columns


def resolve_dataset_port_snapshots(  # noqa: C901, PLR0912
    snapshot: InstanceSnapshot,
    schemas: dict[str, DatasetSchemaInfo],
    *,
    port_references: YamlPortReferenceCatalog | None = None,
) -> list[InputBindingSnapshot]:
    """
    Resolve the parse-side dataset bindings against the dataset schemas.

    The parser emits one entry per node-side column with the source metric set
    to the column name (it has no schema access). This reproduces the pairing
    the runtime export does in ``_binding_pairs_for_dataset``: name-match the
    schema's metrics to the columns, fall back to keeping schema-metric-keyed
    rows when nothing pairs, and drop entries whose metric doesn't exist.
    """
    node_specs: dict[UUID, NodeSpec] = {}
    for n in snapshot.nodes:
        assert n.spec is not None
        if n.identifier is None:
            raise ValueError(f'Node {n.uuid} has no identifier; dataset port IDs still require one')
        node_specs[n.uuid] = n.spec

    resolved: list[InputBindingSnapshot] = []
    for node_id, node_groups in group_dataset_bindings(snapshot).items():
        for ordinal, (group_spec, dataset_id, group) in enumerate(node_groups):
            schema = schemas.get(dataset_id)
            if schema is None:
                raise ValueError(f'No dataset object for {dataset_id} on node {node_id}')

            authored_column = group_spec.column
            columns = _binding_columns(authored_column, node_specs[node_id])
            log_ctx = f'Dataset {dataset_id} on node {node_id}'
            if authored_column is not None:
                pairs = [(authored_column, authored_column)]
            elif not schema.metric_keys:
                pairs = [(column, column) for column in columns]
            else:
                pairs = pair_metrics_to_columns(
                    columns,
                    schema.metric_keys,
                    log_ctx=log_ctx,
                    transformations=group_spec.transformations,
                )
                if not pairs:
                    logger.warning('%s: keeping bindings with unresolved port ids so the input dataset survives' % log_ctx)
                    pairs = [(name, name) for name in schema.metric_keys]

            for port_column, metric_key in pairs:
                metric_name = schema.metric_names.get(metric_key)
                if metric_name is None:
                    if authored_column is not None:
                        raise ValueError(f'No metric {metric_key} in dataset {dataset_id} for node {node_id}')
                    logger.debug('No metric %s in dataset %s for node %s; skipping binding' % (metric_key, dataset_id, node_id))
                    continue
                source_row = next(
                    (row for row in group if row.dataset_source is not None and row.dataset_source.metric == port_column),
                    None,
                )
                if source_row is not None:
                    port_id = source_row.port_id
                else:
                    node_identifier = next(node.identifier for node in snapshot.nodes if node.uuid == node_id)
                    assert node_identifier is not None
                    fallback_id = _dataset_port_uuid(snapshot.metadata.uuid, node_identifier, ordinal, port_column)
                    port_id = (
                        port_references.dataset_port_id(
                            node_id,
                            dataset_id,
                            ordinal,
                            port_column,
                            fallback_id,
                            allow_group_fallback=True,
                            fail_on_ambiguous=True,
                        )
                        if port_references is not None
                        else fallback_id
                    )
                resolved.append(
                    InputBindingSnapshot(
                        node_id=node_id,
                        port_id=port_id,
                        source=DatasetMetricSource(dataset=dataset_id, metric=metric_name),
                        transformations=list(group_spec.transformations),
                        tags=list(group_spec.tags),
                    )
                )
    return resolved


def _dataset_port_uuid(instance_uuid: UUID, node_id: str, dataset_index: int, column: str) -> UUID:
    return uuid3(instance_uuid, ':'.join([node_id, 'dataset', str(dataset_index), column]))


# ---------------------------------------------------------------------------
# Full parse-only sync: YAML → snapshot → DB rows (no runtime)
# ---------------------------------------------------------------------------


def _apply_metadata_columns(ic: InstanceConfig, snapshot: InstanceSnapshot) -> None:
    """Seed identity metadata while preserving values already authored in the DB."""
    meta = snapshot.metadata
    ic.update_identity_metadata(
        name=cast('str | TranslatedString', meta.name),
        owner=cast('str | TranslatedString | None', meta.owner),
        primary_language=meta.primary_language,
        other_languages=list(meta.other_languages),
    )


def _store_instance_spec(ic: InstanceConfig, snapshot: InstanceSnapshot) -> None:
    """
    Write the parsed spec and metadata to the instance row as its draft.

    Once an instance has been published, the public site serves its live
    revision, so changes from a sync stay hidden until the instance is
    published again. Mark the draft as having unpublished changes -- as
    ``save_revision`` does -- so that the model editor shows the Publish
    button rather than reporting the instance as up to date.

    An instance that has never been published has no live revision, and the
    public site serves its draft directly, so the flag is left unchanged.
    """
    _apply_metadata_columns(ic, snapshot)
    ic.spec = snapshot.spec
    ic.config_source = 'database'
    if ic.live_revision_id is not None:
        ic.has_unpublished_changes = True
    ic.invalidate_cache(save=False)
    ic.save()


def _sync_dimensions_from_snapshot(ic: InstanceConfig, snapshot: InstanceSnapshot) -> None:
    """Mirror ``InstanceConfig.sync_dimensions`` from the spec's dimension configs."""
    for dim_config in snapshot.spec.dimensions:
        dim = Dimension.model_validate(dim_config)
        ic.sync_dimension(dim, update_existing=True)


def _apply_declared_dataset_editability(
    dataset: DatasetModel,
    metadata: DatasetMeta,
    declarations: dict[int, tuple[str, bool]],
) -> None:
    """Apply one explicit schema lock, rejecting contradictory declarations for a shared schema."""
    if metadata.is_editable is None:
        return
    assert dataset.schema is not None
    assert dataset.schema_id is not None
    assert dataset.identifier is not None
    previous = declarations.get(dataset.schema_id)
    if previous is not None and previous[1] != metadata.is_editable:
        raise ValueError(
            f"datasets '{previous[0]}' and '{dataset.identifier}' share a schema but declare conflicting is_editable values"
        )
    declarations[dataset.schema_id] = (dataset.identifier, metadata.is_editable)
    if dataset.schema.is_editable != metadata.is_editable:
        dataset.schema.is_editable = metadata.is_editable
        dataset.schema.save(update_fields=['is_editable'])


def _apply_declared_default_quality(dataset: DatasetModel, metadata: DatasetMeta) -> None:
    """
    Store the dataset's declared default grade, or remove one the declaration no longer names.

    The module is authoritative for the datasets it declares, as for their editability; the
    difference is that there is no database default to fall back on, so an absent declaration
    means no default rather than whatever the row holds.
    """
    spec = dict(dataset.spec or {})
    declared = metadata.default_quality.model_dump() if metadata.default_quality is not None else None
    if spec.get(DEFAULT_QUALITY_SPEC_KEY) == declared:
        return
    if declared is None:
        spec.pop(DEFAULT_QUALITY_SPEC_KEY, None)
    else:
        spec[DEFAULT_QUALITY_SPEC_KEY] = declared
    dataset.spec = spec
    dataset.save(update_fields=['spec'])


def _declared_labels(text: I18nString, where: str) -> dict[str, str]:
    """Give a declared name or label as language -> text, refusing one without the default language."""
    labels = dict(text.i18n) if isinstance(text, TranslatedString) else {default_language(): str(text)}
    if default_language() not in labels:
        raise ValueError(f"{where} gives no text in '{default_language()}', the language the database column holds; add it")
    return labels


def _apply_declared_name(dataset: DatasetModel, metadata: DatasetMeta) -> None:
    """
    Store the dataset's declared display name on its schema, and flag the dataset as named by the module.

    The flag lets BISKO provisioning tell a declared name from one copied out of DVC metadata, which
    is the identifier when the upload gave no name. An entry that names nothing leaves the stored
    name alone and drops the flag, so DVC metadata names the dataset again.
    """
    assert dataset.schema is not None
    spec = dict(dataset.spec or {})
    if metadata.name is not None:
        set_schema_name(dataset.schema, _declared_labels(metadata.name, f"datasets entry '{dataset.identifier}'"))
        if spec.get(LABELS_DECLARED_SPEC_KEY) is True:
            return
        spec[LABELS_DECLARED_SPEC_KEY] = True
    elif LABELS_DECLARED_SPEC_KEY in spec:
        spec.pop(LABELS_DECLARED_SPEC_KEY)
    else:
        return
    dataset.spec = spec
    dataset.save(update_fields=['spec'])


def _apply_declared_shape(dataset: DatasetModel, metadata: DatasetMeta) -> bool:
    """
    Store the shape the dataset's entry form follows, or remove one the declaration no longer names.

    Only the reference is stored; the combinations are resolved in the dataset's instance on read.
    Return whether it changed, since the shape gives the dataset's combination rules their meaning.
    """
    spec = dict(dataset.spec or {})
    declared = str(metadata.shape_id) if metadata.shape_id is not None else None
    if spec.get(SHAPE_SPEC_KEY) == declared:
        return False
    if declared is None:
        spec.pop(SHAPE_SPEC_KEY, None)
    else:
        spec[SHAPE_SPEC_KEY] = declared
    dataset.spec = spec
    dataset.save(update_fields=['spec'])
    return True


def _sync_dataset_metadata_from_snapshot(ic: InstanceConfig, snapshot: InstanceSnapshot) -> None:
    """
    Reconcile schema editability, display names, metric labels and validation rules declared under ``datasets``.

    Only datasets named in the config are managed. Explicit ``is_editable``
    values update the shared schema; an absent value preserves its current DB
    state. Metric rule rows are replaced when the declared blob list differs
    (preserving rows — and thus rule uuids — when it does not). Datasets absent
    from the config are left untouched. Invalid or conflicting declarations
    fail the sync loudly.
    """
    declared_schema_editability: dict[int, tuple[str, bool]] = {}
    for ds_meta in snapshot.datasets:
        ds_id = ds_meta.identifier
        if not ds_id:
            raise ValueError('datasets entry is missing an identifier')
        try:
            dataset = Dataset.objects.get_queryset().for_instance_config(ic).get(identifier=ds_id)
        except Dataset.DoesNotExist:
            # A module declares ownership for every dataset it reads, but an including
            # instance legitimately uses only a subset: overriding a node drops the datasets
            # only that node read. Warn rather than raise, so one city's override cannot
            # break the sync for a declaration that is correct for the module. Enforcement is
            # unaffected — a dataset that is not there cannot be left wrongly editable.
            logger.warning(
                f"datasets entry '{ds_id}' matches no dataset of instance {ic.identifier}; "
                'skipping (check for a typo if the instance is meant to use it)'
            )
            continue
        if dataset.schema is None:
            raise ValueError(f"dataset '{ds_id}' has no schema")
        _apply_declared_dataset_editability(dataset, ds_meta, declared_schema_editability)
        _apply_declared_default_quality(dataset, ds_meta)
        _apply_declared_name(dataset, ds_meta)
        shape_changed = _apply_declared_shape(dataset, ds_meta)
        metrics_by_name = {metric.name: metric for metric in dataset.schema.metrics.all()}
        dataset_changed = shape_changed
        for metric_meta in ds_meta.metrics:
            metric = metrics_by_name.get(metric_meta.identifier) if metric_meta.identifier else None
            if metric is None:
                # Same reasoning as the missing-dataset case above, one level down: a module
                # declares rules for every metric it may read, and an including instance
                # legitimately carries only a subset. A `dataset_replacements` entry can swap in a
                # city dataset that omits a column the module declares rules for, when no node of
                # that instance binds it.
                #
                # Warning is safe because this declaration is an *edit constraint*, not a binding:
                # a rule with no metric constrains nothing and cannot leave a dataset wrongly
                # editable. A metric a node actually binds is still enforced, and still raises --
                # see `No metric ... for node ...` above.
                logger.warning(
                    f"datasets entry '{ds_id}' declares rules for metric "
                    f"'{metric_meta.identifier}', which the dataset of instance "
                    f'{ic.identifier} does not have; skipping those rules '
                    '(check for a typo if the metric is meant to be there)'
                )
                continue
            if metric_meta.label is not None:
                set_metric_label(metric, _declared_labels(metric_meta.label, f"datasets entry '{ds_id}' metric '{metric.name}'"))
            dataset_changed |= _apply_declared_metric_rules(metric, [item.rule for item in metric_meta.validation_rules])
            _apply_declared_metric_uncertainty(metric, declared=metric_meta.uncertain, where=f"datasets entry '{ds_id}'")
        if dataset_changed and not dataset.is_external_placeholder:
            # Rules ride in the materialized snapshot and their violations are
            # persisted there; re-evaluate under the new rule set.
            refresh_dataset_materialization(dataset, touch=False)


def _apply_declared_metric_uncertainty(metric: DatasetMetric, *, declared: bool, where: str) -> None:
    """
    Store whether the module declares the metric uncertain.

    The module is authoritative for the metrics it declares, as for their rules. Withdrawing
    the declaration is refused while data points still carry distributions: it would leave
    distributions on a metric that may not have them, or, if they were deleted, turn
    uncertain values into certain ones without anyone deciding so.
    """
    spec = dict(metric.spec or {})
    if bool(spec.get(UNCERTAIN_SPEC_KEY, False)) == declared:
        return
    if declared:
        spec[UNCERTAIN_SPEC_KEY] = True
    else:
        if DataPointDistribution.objects.filter(data_point__metric=metric).exists():
            raise ValueError(
                f"{where} no longer declares metric '{metric.name}' uncertain, but some of its data points have "
                'distributions; remove them first or keep the declaration'
            )
        spec.pop(UNCERTAIN_SPEC_KEY)
    # A queryset update, not save(): the metric is a ClusterableModel child, whose save() can revert fields.
    DatasetMetric.objects.filter(pk=metric.pk).update(spec=spec)
    metric.spec = spec


def _apply_declared_metric_rules(metric: DatasetMetric, declared: list[ValidationRule]) -> bool:
    """Replace the metric's rule rows when the declared rule list differs; returns whether it did."""
    blobs = [rule.model_dump(mode='json') for rule in declared]
    existing_rows = list(metric.validation_rules.order_by('order'))
    if [row.rule for row in existing_rows] == blobs:
        return False
    for row in existing_rows:
        row.delete()
    for order, blob in enumerate(blobs):
        DatasetMetricValidationRule.objects.create(metric=metric, rule=blob, order=order)
    return True


def _seed_node_metadata_from_snapshot(nc: NodeConfig, n: NodeSnapshot, primary_language: str) -> None:
    """
    Seed an uninitialized NodeConfig from snapshot metadata.

    This covers both new rows and legacy rows whose NULL computation spec
    proves that they have not yet adopted YAML metadata. Once initialized,
    existing ORM metadata is authoritative.
    """
    i18n: dict[str, str] = {}
    attributes: dict[str, object] = {
        'color': n.color,
        'order': n.order,
        'is_visible': n.is_visible,
    }
    if n.is_editable is not None:
        attributes['is_editable'] = n.is_editable
    for field_name, value in (
        ('name', n.name),
        ('short_name', n.short_name),
        ('short_description', n.short_description),
        ('description', n.description),
        ('goal', n.goal),
    ):
        if value is None:
            continue
        val, tr = get_modeltrans_attrs_from_str(value, field_name, primary_language, strict=False)
        i18n.update(tr)
        attributes[field_name] = val

    for key, value in attributes.items():
        setattr(nc, key, value)
    nc.i18n = i18n


def _write_bindings(
    ic: InstanceConfig,
    snapshot: InstanceSnapshot,
    node_configs: dict[UUID, NodeConfig],
    *,
    port_references: YamlPortReferenceCatalog,
) -> tuple[int, int]:
    """
    Resolve snapshot bindings and reconcile the ``NodeInputPortBinding`` rows.

    Returns (edge count, dataset-port count). The row UUID is the durable
    binding identity: authored UUIDs (stamped by the parser from the port
    reference catalog) win, and rows the catalog missed are matched to
    surviving structural identities so a re-sync never churns identity.
    """
    edges = snapshot.edge_bindings
    edge_keys: list[tuple[Hashable, ...]] = []
    for edge in edges:
        edge_source = edge.node_source
        assert edge_source is not None
        edge_keys.append(edge_match_keys(edge_source.node_id, edge_source.port_id, edge.node_id, edge.port_id))
    authored_uuids = {edge.uuid for edge in edges if edge.uuid is not None}
    existing_edges = [item for item in existing_edge_identities(ic) if item[1] not in authored_uuids]
    preserved_edge_uuids = match_preserved_uuids(existing_edges, edge_keys)

    schemas = collect_dataset_schema_info(ic)
    resolved = resolve_dataset_port_snapshots(snapshot, schemas, port_references=port_references)

    db_datasets = _get_db_datasets(ic)
    schema_pks = {ds.schema.pk for ds in db_datasets.values() if ds.schema is not None}
    metric_by_identity: dict[tuple[int, str], DatasetMetric] = {}
    for metric in DatasetMetric.objects.filter(schema__pk__in=schema_pks):
        identity = metric_column_id(metric)
        metric_by_identity[(metric.schema.pk, identity)] = metric

    triples: list[tuple[InputBindingSnapshot, DatasetModel, DatasetMetric]] = []
    match_keys: list[tuple[Hashable, ...]] = []
    for row in resolved:
        row_source = row.dataset_source
        assert row_source is not None
        dataset_obj = db_datasets[row_source.dataset]
        assert dataset_obj.schema is not None
        metric = metric_by_identity[(dataset_obj.schema.pk, row_source.metric)]
        triples.append((row, dataset_obj, metric))
        match_keys.append(dataset_port_match_keys(row.node_id, dataset_obj.pk, metric.pk, row.port_id))
    preserved_port_uuids = match_preserved_uuids(existing_dataset_port_identities(ic), match_keys)

    edge_uuid_by_id = {id(edge): edge.uuid or matched for edge, matched in zip(edges, preserved_edge_uuids, strict=True)}
    port_row_by_id = {
        id(row): (dataset_obj, metric, matched)
        for (row, dataset_obj, metric), matched in zip(triples, preserved_port_uuids, strict=True)
    }

    desired: list[NodeInputPortBinding] = []
    for item, position in ordered_unified_bindings(edges, [row for row, _ds, _m in triples]):
        if item.dataset_source is not None:
            dataset_obj, metric, matched_uuid = port_row_by_id[id(item)]
            identity_kwargs = {'uuid': matched_uuid} if matched_uuid is not None else {}
            desired.append(
                NodeInputPortBinding(
                    instance=ic,
                    node=node_configs[item.node_id],
                    port_id=item.port_id,
                    position=position,
                    dataset=dataset_obj,
                    metric=metric,
                    transformations=list(item.transformations),
                    tags=list(item.tags),
                    **identity_kwargs,
                )
            )
            continue
        item_source = item.node_source
        assert item_source is not None
        from_nc = node_configs.get(item_source.node_id)
        to_nc = node_configs.get(item.node_id)
        if from_nc is None or to_nc is None:
            raise ValueError(f'Edge references unknown node: {item_source.node_id} -> {item.node_id}')
        row_uuid = edge_uuid_by_id[id(item)]
        identity_kwargs = {'uuid': row_uuid} if row_uuid is not None else {}
        desired.append(
            NodeInputPortBinding(
                instance=ic,
                node=to_nc,
                port_id=item.port_id,
                position=position,
                source_node=from_nc,
                source_port_id=item_source.port_id,
                transformations=list(item.transformations),
                tags=list(item.tags),
                **identity_kwargs,
            )
        )

    reconcile_input_bindings(ic, desired)
    return len(edges), len(triples)


def _upsert_node_configs(
    ic: InstanceConfig,
    snapshot: InstanceSnapshot,
    existing_node_configs: list[NodeConfig] | None = None,
) -> dict[UUID, NodeConfig]:
    if existing_node_configs is None:
        existing_node_configs = list(
            NodeConfig.objects.with_spec().filter(instance=ic).select_related('indicator_node', 'copy_of', 'layout')
        )
    existing_by_uuid = {nc.uuid: nc for nc in existing_node_configs}
    existing_by_identifier = {nc.identifier: nc for nc in existing_node_configs}
    node_configs: dict[UUID, NodeConfig] = {}
    touched_pks: set[int] = set()
    for n in snapshot.nodes:
        if n.identifier is None:
            raise ValueError(f'Node {n.uuid} has no identifier; DB sync still requires one')
        nc = existing_by_uuid.get(n.uuid) or existing_by_identifier.get(n.identifier)
        if nc is None:
            nc = NodeConfig(instance=ic, uuid=n.uuid, identifier=n.identifier)
        _seed_node_metadata_from_snapshot(nc, n, snapshot.metadata.primary_language)
        assert n.spec is not None
        nc.is_stale = False
        nc.save()
        # Write spec via queryset.update() to bypass ClusterableModel.save()
        # which silently reverts SchemaField values.
        NodeConfig.objects.filter(pk=nc.pk).update(spec=n.spec)
        nc.spec = n.spec
        node_configs[n.uuid] = nc
        touched_pks.add(nc.pk)

    # Stale = existing rows the snapshot didn't touch. Keyed by pk, not
    # identifier: a snapshot node can match an existing row by uuid while
    # carrying a new identifier (authored-uuid rename), and the row keeps its
    # old identifier — which must not make the row it belongs to stale.
    stale_nodes = ic.nodes.exclude(pk__in=touched_pks).defer('spec')
    if stale_nodes.exists():
        logger.warning(f'Detected {len(stale_nodes)} stale nodes: {stale_nodes.values_list("identifier", flat=True)}')
        stale_nodes.update(is_stale=True)
        delete_nodes = stale_nodes.filter(pages__isnull=True, created_by__isnull=True)
        for stale_node in delete_nodes:
            logger.info(f'Stale node {stale_node.identifier} was automatically created, removing')
            stale_node.delete()
    return node_configs


class InheritedInstanceSyncError(ValueError):
    """A sync from YAML was asked for an instance that inherits its model from a template."""


def refuse_inherited_instance_sync(ic: InstanceConfig) -> None:
    """
    Refuse to sync an instance whose model comes from a published template, saying what to do instead.

    Such an instance's YAML is not where its model comes from: the template's published revision
    is, composed with the instance's own settings and data. A sync from YAML would treat it as a
    standalone model.
    """
    revision = ic.template_revision
    if revision is None:
        return
    template = InstanceConfig.objects.filter(pk=revision.object_id).first()
    template_id = template.identifier if template is not None else revision.object_id
    framework = ic.framework_config.framework.identifier if ic.has_framework_config() else None
    if framework == 'bisko':
        model_steps = (
            f'python -m tools.setup_bisko --sync-template, then python -m tools.setup_bisko --publish. '
            f'Publishing moves {ic.identifier} to the new revision.'
        )
    else:
        model_steps = "sync and publish the template with its framework's setup command."
    raise InheritedInstanceSyncError(
        f'{ic.identifier} inherits its model from the template {template_id} (revision {revision.pk}), so it is '
        'not synced from YAML.\n'
        f'- To change the model: edit {template_id} and its modules, then {model_steps}\n'
        f'- To change its data: use the data entry, or python manage.py load_dvc_dataset {ic.identifier} <dataset> --force.'
    )


def sync_parsed_instance_to_db(
    instance_id: str,
    yaml_path: str | Path | None = None,
    *,
    promote_forecast_defaults: bool = True,
) -> None:
    """
    Parse an instance's YAML into specs and sync them to the DB — no runtime init.

    The runtime-introspection exporter this replaced (``nodes/spec_export.py``)
    and the oracle that compared the two were retired on 2026-09-15, once the
    binding serialization they guarded had settled.
    """
    if yaml_path is None:
        yaml_path = Path(f'configs/{instance_id}.yaml').resolve()
    else:
        yaml_path = Path(yaml_path).resolve()
    if not yaml_path.exists():
        raise FileNotFoundError(f'YAML file not found: {yaml_path}')

    yaml_conf = InstanceYAMLConfig.load_for_entrypoint(yaml_path)
    data = yaml_conf.data
    assert data is not None

    existing = InstanceConfig.objects.filter(identifier=data['id']).first()
    if existing is not None:
        refuse_inherited_instance_sync(existing)

    with transaction.atomic():
        ic, _created = InstanceConfig.objects.get_or_create(identifier=data['id'])
        existing_node_configs = list(
            NodeConfig.objects.with_spec().filter(instance=ic).select_related('indicator_node', 'copy_of', 'layout')
        )
        node_uuids = {nc.identifier: nc.uuid for nc in existing_node_configs}
        port_references = build_yaml_port_reference_catalog(ic)
        snapshot = parse_instance_snapshot(
            data,
            instance_uuid=ic.uuid,
            node_uuids=node_uuids,
            port_references=port_references,
            data_entry_datasets=[
                dataset_meta_from_model(dataset, primary_language=ic.primary_language)
                for dataset in _get_db_datasets(ic).values()
            ],
        )
        snapshot.spec.features.use_datasets_from_db = True
        snapshot = reconcile_snapshot_node_metadata(snapshot, existing_node_configs)

        with set_i18n_context(snapshot.metadata.primary_language, list(snapshot.metadata.other_languages)):
            _store_instance_spec(ic, snapshot)

            _sync_dimensions_from_snapshot(ic, snapshot)
            node_configs = _upsert_node_configs(ic, snapshot, existing_node_configs)
            created_placeholder_ids = sync_dataset_placeholders_from_snapshot(ic, snapshot)
            _sync_dataset_metadata_from_snapshot(ic, snapshot)
            edge_count, dataset_port_count = _write_bindings(
                ic,
                snapshot,
                node_configs,
                port_references=port_references,
            )
            if data.get('data_entry'):
                # Dimension identities are assigned by the ORM sync. Resolve the YAML
                # layout once more against the now-persisted port/dimension catalog.
                resolved = parse_instance_snapshot(
                    data,
                    instance_uuid=ic.uuid,
                    node_uuids={node.identifier: node.uuid for node in node_configs.values()},
                    port_references=build_yaml_port_reference_catalog(ic),
                    data_entry_dimensions=_dimension_catalog_for(ic),
                    data_entry_datasets=[
                        dataset_meta_from_model(dataset, primary_language=ic.primary_language)
                        for dataset in _get_db_datasets(ic).values()
                    ],
                )
                assert ic.spec is not None
                ic.spec.data_entry = resolved.spec.data_entry
                ic.save(update_fields=['spec'])
            promoted = _promote_dataset_forecast_defaults(ic) if promote_forecast_defaults else 0

    logger.info(
        (
            'Synced {id} (parse-only): {nodes} nodes, {edges} edges, {placeholders} dataset placeholders created, '
            '{ports} dataset ports, {forecast_defaults} dataset forecast defaults promoted'
        ),
        id=instance_id,
        nodes=len(node_configs),
        edges=edge_count,
        placeholders=len(created_placeholder_ids),
        ports=dataset_port_count,
        forecast_defaults=promoted,
    )
