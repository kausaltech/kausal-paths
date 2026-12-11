"""Explicit migration from copied graphs to a framework release. Never runs on ordinary reads."""

import re
from collections import defaultdict
from typing import TYPE_CHECKING
from uuid import UUID, uuid4, uuid5

from django.contrib.contenttypes.models import ContentType
from django.db import transaction
from django.db.models import ProtectedError
from django.db.models.functions import ExtractYear
from wagtail.models import Revision

from kausal_common.datasets.models import (
    DataPoint,
    DataPointDimensionCategory,
    Dataset,
    DatasetSchema,
    DatasetSchemaDimension,
    DatasetSchemaScope,
    DimensionCategory,
    DimensionScope,
)
from kausal_common.i18n.pydantic import set_i18n_context

from datasets.materialization import ensure_dataset_materializations, refresh_dataset_materialization
from datasets.shape_domain import SHAPE_SPEC_KEY
from datasets.snapshot import DatasetSnapshot
from datasets.transfer import SourceDimensions, comparable_cells
from frameworks.models import FrameworkConfig
from nodes.defs.graph import DatasetExternalRef
from nodes.defs.port_def import InputPortDef
from nodes.instance_graph import build_instance_graph
from nodes.instance_serialization import InputBindingSnapshot, InstanceSnapshot, build_instance_snapshot
from nodes.legacy_specs import local_spec_from_template, migrate_inherited_node_settings
from nodes.models import InputPortBindingSet, NodeConfig, NodeInputPortBinding
from nodes.template_reference_data import remap_json
from nodes.template_settings import InheritedNodeSettings
from nodes.template_spec import ensure_instance_shapes
from nodes.units import unit_registry
from pages.models import OutcomePage
from params.base import ParameterOwner

if TYPE_CHECKING:
    from pydantic import JsonValue

    from frameworks.models import Framework
    from nodes.defs.graph import DatasetMeta
    from nodes.defs.instance_defs import DatasetRepoSpec, InstanceModelSpec
    from nodes.defs.port_def import OutputPortDef
    from nodes.instance_serialization import NodeSnapshot
    from nodes.models import InstanceConfig


def _port_key(port: InputPortDef | OutputPortDef) -> tuple[str | None, str | None, str | None]:
    return port.identifier, port.role, str(port.unit) if port.unit is not None else None


def _node_identities(base: InstanceSnapshot, local: InstanceSnapshot) -> dict[str, str]:
    identities, errors = _match_nodes(base, local)
    if errors:
        raise ValueError('\n'.join(errors))
    return identities


def _match_nodes(base: InstanceSnapshot, local: InstanceSnapshot) -> tuple[dict[str, str], list[str]]:
    """Map the instance's copies of template nodes, and their ports, to the template's; report every port that differs."""
    identities: dict[str, str] = {}
    errors: list[str] = []
    by_name = {node.identifier: node for node in base.nodes}
    for node in local.nodes:
        shared = by_name.get(node.identifier)
        if shared is None:
            continue
        identities[str(node.uuid)] = str(shared.uuid)
        assert node.spec is not None
        assert shared.spec is not None
        for attribute in ('input_ports', 'output_ports'):
            available = list(getattr(shared.spec, attribute))
            for port in getattr(node.spec, attribute):
                match = next((candidate for candidate in available if _port_key(candidate) == _port_key(port)), None)
                if match is None:
                    errors.append(f'{node.identifier} has an undeclared framework port: {_port_key(port)}')
                    continue
                if attribute == 'output_ports' and port.model_dump(
                    mode='json', exclude={'id', 'label', 'is_editable'}
                ) != match.model_dump(mode='json', exclude={'id', 'label', 'is_editable'}):
                    errors.append(f'{node.identifier} changes a framework output contract')
                identities[str(port.id)] = str(match.id)
                available.remove(match)
    return identities, errors


def normalize_legacy_dataset_ports(instance: InstanceConfig) -> None:
    """Give legacy dataset bindings an explicit, named input-port definition before migration."""

    for node in instance.nodes.all():
        if node.spec is None:
            continue
        ports = {port.id: port for port in node.spec.input_ports}
        for binding in node.input_bindings.filter(dataset__isnull=False).select_related('metric'):
            assert binding.metric is not None
            port = ports.get(binding.port_id)
            if port is None:
                port = InputPortDef(
                    id=binding.port_id,
                    identifier=re.sub(r'[^A-Za-z0-9_]', '_', binding.metric.name or 'value'),
                    unit=unit_registry.parse_units(binding.metric.unit),
                )
                node.spec.input_ports.append(port)
                ports[port.id] = port
        NodeConfig.objects.filter(pk=node.pk).update(spec=node.spec)


def _extend_category_vocabulary(template: InstanceConfig, examples: list[InstanceConfig], report: list[str]) -> None:
    template_dimensions = {scope.identifier: scope.dimension for scope in DimensionScope.objects.for_instance_config(template)}
    for example in examples:
        for scope in DimensionScope.objects.for_instance_config(example):
            target = template_dimensions.get(scope.identifier)
            if target is None:
                continue
            for category in scope.dimension.categories.all():
                if target.categories.filter(identifier=category.identifier).exists():
                    continue
                DimensionCategory.objects.create(
                    dimension=target,
                    identifier=category.identifier,
                    label=category.label,
                    i18n=category.i18n,
                    spec=category.spec,
                    order=target.categories.count(),
                )
                report.append(f'Added framework category {scope.identifier}/{category.identifier}')


def _extend_input_ports(
    template: InstanceConfig,
    base: InstanceSnapshot,
    local: InstanceSnapshot,
    report: list[str],
) -> None:
    shared_by_name = {node.identifier: node for node in base.nodes}
    for node in local.nodes:
        shared = shared_by_name.get(node.identifier)
        if shared is None or node.spec is None or shared.spec is None:
            continue
        available = list(shared.spec.input_ports)
        for port in node.spec.input_ports:
            match = next((candidate for candidate in available if _port_key(candidate) == _port_key(port)), None)
            if match is not None:
                available.remove(match)
                continue
            added = port.model_copy(deep=True)
            added.id = uuid5(shared.uuid, f'extension:{port.id}')
            added.binding_owner = 'instance'
            shared.spec.input_ports.append(added)
            report.append(f'Added local input {node.identifier}/{added.identifier or added.id}')
        NodeConfig.objects.filter(instance=template, uuid=shared.uuid).update(spec=shared.spec)


def _expose_changed_inputs(
    template: InstanceConfig,
    base: InstanceSnapshot,
    local: InstanceSnapshot,
    report: list[str],
) -> None:
    identities = _node_identities(base, local)
    local_nodes = {node.uuid: node for node in base.nodes}
    grouped = defaultdict(list)
    for binding in local.bindings:
        mapped = InputBindingSnapshot.model_validate(remap_json(binding.model_dump(mode='json'), identities))
        grouped[(mapped.node_id, mapped.port_id)].append(mapped)
    base_groups = defaultdict(list)
    for binding in base.bindings:
        base_groups[(binding.node_id, binding.port_id)].append(binding)
    for node_id, port_id in grouped.keys() | base_groups.keys():
        bindings = grouped[(node_id, port_id)]
        shared = local_nodes.get(node_id)
        if shared is None or shared.spec is None:
            continue

        def signature(binding: InputBindingSnapshot) -> JsonValue:
            data = binding.model_dump(mode='json', exclude={'uuid'})
            source = data['source']
            for field in ('dataset_uuid', 'metric_uuid', 'dataset_revision'):
                source.pop(field, None)
            return data

        local = any(
            b.dataset_source is not None and b.dataset_source.dataset.startswith('kommune/')
            for b in base_groups[(node_id, port_id)]
        )
        if not local and [signature(b) for b in bindings] == [signature(b) for b in base_groups[(node_id, port_id)]]:
            continue
        port = next((port for port in shared.spec.input_ports if port.id == port_id), None)
        if port is None:
            raise ValueError(
                f'Port mapping failed for {shared.identifier}: {port_id}, expected {[p.id for p in shared.spec.input_ports]}'
            )
        if port.binding_owner != 'instance':
            port.binding_owner = 'instance'
            report.append(f'Exposed local input {shared.identifier}/{port.identifier or port.id}')
            NodeConfig.objects.filter(instance=template, uuid=node_id).update(spec=shared.spec)


LOCAL_DATA_SLOT_PREFIX = 'kommune/'


@transaction.atomic
def declare_local_data_slots(framework: Framework) -> list[str]:
    """
    Give the municipality the inputs the template reads from its `kommune/*` data slots.

    A `kommune/` dataset is, by the template's convention, the placeholder for
    data the municipality supplies itself; cities replace it via
    `dataset_replacements`. Every template input bound only to such datasets is
    therefore instance-owned. This is a rule over the template, not an inference
    from example instances, and stands in until the YAML declares ownership on
    the port itself.
    """
    template = framework.template_instance
    if template is None:
        raise ValueError('Framework has no template')
    normalize_legacy_dataset_ports(template)
    snapshot = build_instance_snapshot(template)
    sources = defaultdict(list)
    for binding in snapshot.bindings:
        sources[(binding.node_id, binding.port_id)].append(binding.dataset_source)
    report: list[str] = []
    for node in snapshot.nodes:
        if node.spec is None:
            continue
        changed = False
        for port in node.spec.input_ports:
            bound = sources.get((node.uuid, port.id), [])
            is_slot = bool(bound) and all(
                source is not None and source.dataset.startswith(LOCAL_DATA_SLOT_PREFIX) for source in bound
            )
            if is_slot and port.binding_owner != 'instance':
                port.binding_owner = 'instance'
                changed = True
                report.append(f'Local data slot {node.identifier}/{port.identifier or port.id}')
        if changed:
            NodeConfig.objects.filter(instance=template, uuid=node.uuid).update(spec=node.spec)
    template.invalidate_cache()
    return report


@transaction.atomic
def prepare_template_inputs(framework: Framework, examples: list[InstanceConfig]) -> list[str]:
    """
    Prepare declarations from explicitly selected migration examples, before publishing a release.

    Adds missing optional input ports and exposes input selections that differ in
    the examples. It never alters a calculation class, formula, or output port.
    The returned report records every newly exposed port for method review.
    """
    template = framework.template_instance
    if template is None:
        raise ValueError('Framework has no template')
    report: list[str] = []
    _extend_category_vocabulary(template, examples, report)
    normalize_legacy_dataset_ports(template)
    for example in examples:
        normalize_legacy_dataset_ports(example)
    for example in examples:
        local = build_instance_snapshot(example)
        base = build_instance_snapshot(template)
        _extend_input_ports(template, base, local, report)
        base = build_instance_snapshot(template)
        _expose_changed_inputs(template, base, local, report)
    template.invalidate_cache()
    return report


@transaction.atomic
def share_template_catalogue(framework: Framework) -> None:
    template = framework.template_instance
    if template is None:
        raise ValueError('Framework has no template')
    framework_ct = ContentType.objects.get_for_model(framework)
    for scope in DimensionScope.objects.for_instance_config(template):
        DimensionScope.objects.get_or_create(
            scope_content_type=framework_ct,
            scope_id=framework.pk,
            identifier=scope.identifier,
            defaults={'dimension': scope.dimension, 'order': scope.order},
        )
    for dataset in Dataset.objects.for_instance_config(template):
        DatasetSchemaScope.objects.get_or_create(schema=dataset.schema, scope_content_type=framework_ct, scope_id=framework.pk)


type _CategoryPairs = list[tuple[DimensionCategory, DimensionCategory]]
type _DimensionPlan = list[tuple[DimensionScope, DimensionScope, _CategoryPairs]]


def _plan_dimensions(instance: InstanceConfig, framework: Framework) -> tuple[_DimensionPlan, list[str]]:
    """Pair each of the instance's dimensions with the framework's, without writing; report every one that cannot be."""
    framework_ct = ContentType.objects.get_for_model(framework)
    shared = {
        scope.identifier: scope for scope in DimensionScope.objects.filter(scope_content_type=framework_ct, scope_id=framework.pk)
    }
    plan: _DimensionPlan = []
    errors: list[str] = []
    for local in DimensionScope.objects.for_instance_config(instance).select_related('dimension'):
        target = shared.get(local.identifier)
        if target is None or target.dimension.pk == local.dimension.pk:
            continue
        pairs, problems = _category_replacements(local, target)
        plan.append((local, target, pairs))
        errors.extend(problems)
    return plan, errors


def _adopt_dimensions(instance: InstanceConfig, plan: _DimensionPlan) -> dict[str, str]:
    identities: dict[str, str] = {}
    datasets = Dataset.objects.governed_by_instance(instance)
    for local, target, replacements in plan:
        identities[str(local.dimension.uuid)] = str(target.dimension.uuid)
        for category, replacement in replacements:
            identities[str(category.uuid)] = str(replacement.uuid)
            DataPointDimensionCategory.objects.filter(data_point__dataset__in=datasets, dimension_category=category).update(
                dimension_category=replacement,
            )
        DatasetSchemaDimension.objects.filter(schema__datasets__in=datasets, dimension=local.dimension).update(
            dimension=target.dimension
        )
        local.delete()
    for schema in DatasetSchema.objects.filter(datasets__in=datasets).distinct():
        DatasetSchema.objects.filter(pk=schema.pk).update(
            category_domain=remap_json(schema.category_domain.model_dump(mode='json'), identities),
        )
    return identities


def _category_replacements(local: DimensionScope, target: DimensionScope) -> tuple[_CategoryPairs, list[str]]:
    """
    Pair each category of an instance's dimension with the framework category that replaces it.

    A category matches by identifier, or else by an alias the framework category declares: an
    instance set up before a category was renamed still has the old identifier, and its data
    moves to the new one (`geothermatl` became `geothermal`). A category that matches neither and
    that no data point uses is left behind, because nothing is lost with it: a database dimension
    keeps every category it ever had, including ones its model no longer declares. One that some
    data point uses is refused, as is an alias whose data would land on a data point the
    instance already has under the framework's identifier. Both are returned as problems rather
    than raised, so that a conversion can report all of them at once.
    """
    by_identifier = {cat.identifier: cat for cat in target.dimension.categories.all()}
    by_alias = {
        alias: cat
        for cat in by_identifier.values()
        for alias in (cat.spec or {}).get('aliases', [])
        if isinstance(alias, str) and alias not in by_identifier
    }
    local_categories = list(local.dimension.categories.all())
    local_ids = {category.identifier: category for category in local_categories}
    pairs: _CategoryPairs = []
    problems: list[str] = []
    unmatched: list[str] = []
    for category in local_categories:
        identifier = category.identifier or str(category.uuid)
        replacement = by_identifier.get(identifier) or by_alias.get(identifier)
        if replacement is None:
            if DataPointDimensionCategory.objects.filter(dimension_category=category).exists():
                unmatched.append(identifier)
            continue
        twin = local_ids.get(replacement.identifier)
        if twin is not None and twin != category and _data_points_collide(category, twin):
            problems.append(
                f'Category vocabulary differs for {local.identifier}: data under {identifier} would '
                f'duplicate data already under {replacement.identifier}'
            )
            continue
        pairs.append((category, replacement))
    if unmatched:
        problems.append(
            f'Category vocabulary differs for {local.identifier}: {", ".join(sorted(unmatched))} carry data '
            'and have no counterpart in the framework'
        )
    return pairs, problems


def _data_points_collide(alias: DimensionCategory, twin: DimensionCategory) -> bool:
    """Whether a data point under ``alias`` has a twin under ``twin`` with the same dataset, metric, date and other categories."""

    def keys(category: DimensionCategory) -> set[tuple[object, ...]]:
        points = DataPoint.objects.filter(dimension_categories=category)
        others: dict[int, set[int]] = defaultdict(set)
        for point_pk, category_pk in DataPointDimensionCategory.objects.filter(data_point__in=points).values_list(
            'data_point_id', 'dimension_category_id'
        ):
            if category_pk != category.pk:
                others[point_pk].add(category_pk)
        return {
            (dataset, metric, date, frozenset(others[point_pk]))
            for point_pk, dataset, metric, date in points.values_list('pk', 'dataset_id', 'metric_id', 'date')
        }

    return bool(keys(alias) & keys(twin))


def _metric_contract(schema: DatasetSchema) -> dict[str, tuple[str, dict[str, object]]]:
    """
    Each metric's unit and meaning, by name.

    ``quality_of`` names the graded metric by UUID, which differs in every schema, so it is
    compared by the graded metric's name.
    """
    metrics = list(schema.metrics.all())
    names = {str(metric.uuid): metric.name for metric in metrics}
    contract: dict[str, tuple[str, dict[str, object]]] = {}
    for metric in metrics:
        if metric.name is None:
            continue
        spec = dict(metric.spec or {})
        if 'quality_of' in spec:
            spec['quality_of'] = names.get(str(spec['quality_of']), spec['quality_of'])
        contract[metric.name] = (metric.unit, spec)
    return contract


def _schema_shape(schema: DatasetSchema) -> tuple[object, ...]:
    return (
        schema.time_resolution,
        frozenset(schema.dimensions.values_list('dimension_id', 'column_name')),
        _metric_contract(schema),
    )


def _schema_fit_problems(dataset: Dataset, schema: DatasetSchema, target: DatasetSchema) -> list[str]:
    """
    Say why the dataset's data would not fit the target schema; empty when it fits.

    The data fits when it has the same dimensions and time resolution, and every metric that
    holds data points or bindings is in the target with the same unit and meaning. The order of
    the metrics, their validation rules and labels, and the schema's category combinations do not
    matter: those are the template's to define, which is the point of adopting its schema.
    """
    name = dataset.identifier or str(dataset.uuid)
    problems: list[str] = []
    if schema.time_resolution != target.time_resolution:
        problems.append(f'{name}: time resolution {schema.time_resolution}, the template has {target.time_resolution}')
    own_dims = set(schema.dimensions.values_list('dimension_id', 'column_name'))
    target_dims = set(target.dimensions.values_list('dimension_id', 'column_name'))
    if own_dims != target_dims:
        problems.append(f"{name}: its dimensions differ from the template dataset's")
    own, theirs = _metric_contract(schema), _metric_contract(target)
    used = set(DataPoint.objects.filter(dataset=dataset).values_list('metric__name', flat=True).distinct()) | set(
        NodeInputPortBinding.objects.filter(dataset=dataset).values_list('metric__name', flat=True).distinct()
    )
    if None in used:
        problems.append(f'{name}: a metric without a name holds data or bindings')
    for metric in sorted(m for m in used if m is not None):
        if metric not in theirs:
            problems.append(f"{name}: metric '{metric}' holds data or bindings, and the template dataset has no such metric")
        elif own[metric][0] != theirs[metric][0]:
            problems.append(f"{name}: metric '{metric}' is in {own[metric][0]}, the template's in {theirs[metric][0]}")
        elif own[metric][1] != theirs[metric][1]:
            problems.append(f"{name}: metric '{metric}' means something else in the template dataset")
    return problems


def _plan_schema_adoption(
    instance: InstanceConfig, template: InstanceConfig
) -> tuple[list[tuple[Dataset, DatasetSchema]], list[str]]:
    """
    Pair each of the instance's datasets with the template schema it should use.

    A dataset takes the schema of the template dataset of the same identifier. A dataset the
    template has no namesake for (a city's replacement for a template input) takes a template
    schema only when exactly one has its shape. A dataset that keeps a schema of its own would never
    receive the template's later changes to it, such as a new validation rule, so one whose data
    does not fit is reported rather than left behind.

    A scope holds at most one dataset per schema. A dataset of the same identifier claims its
    template schema first; one that matches a schema only by shape takes it only if nothing in the
    scope has it or has claimed it.
    """
    template_schemas: list[tuple[str | None, DatasetSchema]] = [
        (ds.identifier, ds.schema)
        for ds in Dataset.objects.for_instance_config(template).select_related('schema')
        if ds.schema is not None
    ]
    by_identifier = {identifier: schema for identifier, schema in template_schemas if identifier}
    shapes = {schema.pk: (schema, _schema_shape(schema)) for _identifier, schema in template_schemas}
    pairs: list[tuple[Dataset, DatasetSchema]] = []
    problems: list[str] = []
    claimed: set[int] = set()
    datasets = sorted(
        Dataset.objects.for_instance_config(instance).select_related('schema'),
        key=lambda ds: ds.identifier not in by_identifier,
    )
    for dataset in datasets:
        schema = dataset.schema
        assert schema is not None
        target = by_identifier.get(dataset.identifier) if dataset.identifier else None
        if target is None:
            own_shape = _schema_shape(schema)
            candidates = [candidate for candidate, shape in shapes.values() if shape == own_shape]
            if len(candidates) != 1:
                continue
            [target] = candidates
        if target.pk == schema.pk:
            continue
        occupied = target.pk in claimed or (
            Dataset.objects
            .filter(schema=target, scope_content_type_id=dataset.scope_content_type_id, scope_id=dataset.scope_id)
            .exclude(pk=dataset.pk)
            .exists()
        )
        if occupied:
            # The dataset already there, or the one that claimed the schema first, keeps it.
            continue
        fit = _schema_fit_problems(dataset, schema, target)
        if fit:
            problems.extend(fit)
            continue
        claimed.add(target.pk)
        pairs.append((dataset, target))
    return pairs, problems


def _move_to_schema(instance: InstanceConfig, dataset: Dataset, target: DatasetSchema, identities: dict[str, str]) -> None:
    """Point the dataset, its data points and the instance's bindings at the target schema's metrics."""
    schema = dataset.schema
    assert schema is not None
    targets = {metric.name: metric for metric in target.metrics.all()}
    for metric in schema.metrics.all():
        replacement = targets.get(metric.name)
        if replacement is None:
            # The fit check has made sure nothing refers to it.
            continue
        identities[str(metric.uuid)] = str(replacement.uuid)
        DataPoint.objects.filter(dataset=dataset, metric=metric).update(metric=replacement)
        NodeInputPortBinding.objects.filter(instance=instance, dataset=dataset, metric=metric).update(metric=replacement)
    identities[str(schema.uuid)] = str(target.uuid)
    Dataset.objects.filter(pk=dataset.pk).update(schema=target)


def _delete_unused_schema(instance: InstanceConfig, schema: DatasetSchema) -> bool:
    """Delete a schema no dataset uses any more and no other scope shares; say whether it went."""
    shared_elsewhere = (
        DatasetSchemaScope.objects
        .filter(schema=schema)
        .exclude(scope_content_type=ContentType.objects.get_for_model(instance), scope_id=instance.pk)
        .exists()
    )
    if schema.datasets.exists() or shared_elsewhere:
        return False
    try:
        with transaction.atomic():
            schema.delete()
    except ProtectedError:
        return False
    return True


def _adopt_schemas(instance: InstanceConfig, framework: Framework, identities: dict[str, str]) -> None:
    template = framework.template_instance
    assert template is not None
    pairs, problems = _plan_schema_adoption(instance, template)
    if problems:
        raise ValueError(
            f'{instance.identifier} cannot be converted to this template revision:\n' + '\n'.join(f'- {e}' for e in problems)
        )
    for dataset, target in pairs:
        _move_to_schema(instance, dataset, target, identities)


def _remap_member_references(instance: InstanceConfig, identities: dict[str, str]) -> None:
    """Point a member's binding overrides and local node specs at the remapped identities."""
    for override in instance.binding_overrides.all():
        remapped = [
            InputBindingSnapshot.model_validate(remap_json(binding.model_dump(mode='json'), identities))
            for binding in override.bindings
        ]
        if remapped != override.bindings:
            override.bindings = remapped
            override.save()
    for node in instance.nodes.all():
        if node.spec is not None:
            spec = node.spec.model_dump(mode='json')
            remapped_spec = remap_json(spec, identities)
            if remapped_spec != spec:
                type(node).objects.filter(pk=node.pk).update(spec=remapped_spec)


@transaction.atomic
def adopt_framework_schemas(instance: InstanceConfig) -> list[str]:
    """
    Move an existing member's datasets onto the template's schemas; return the identifiers moved.

    The repair for a member converted while conversion still required a schema to match the
    template's exactly, which kept a city's own copy of most graded datasets. The bindings that
    refer to the old metrics are remapped, binding overrides included, and the old schemas go once
    nothing uses them. Refuses, changing nothing, when a dataset's data does not fit its template
    schema.
    """
    if not instance.has_framework_config():
        raise ValueError(f'{instance.identifier} is not a framework member; convert it instead')
    template = instance.framework_config.framework.template_instance
    assert template is not None
    pairs, problems = _plan_schema_adoption(instance, template)
    if problems:
        raise ValueError(
            f'{instance.identifier}: datasets that do not fit their template schema:\n' + '\n'.join(f'- {e}' for e in problems)
        )
    identities: dict[str, str] = {}
    old_schemas = []
    for dataset, target in pairs:
        assert dataset.schema is not None
        old_schemas.append(dataset.schema)
        _move_to_schema(instance, dataset, target, identities)
    if not identities:
        return []
    _remap_member_references(instance, identities)
    for schema in old_schemas:
        _delete_unused_schema(instance, schema)
    for dataset, _target in pairs:
        refresh_dataset_materialization(Dataset.objects.get(pk=dataset.pk), touch=False)
    instance.invalidate_cache()
    return [dataset.identifier or str(dataset.uuid) for dataset, _target in pairs]


def _node_settings(original: NodeSnapshot, shared: NodeSnapshot) -> InheritedNodeSettings:
    assert original.spec is not None
    assert shared.spec is not None
    settings = InheritedNodeSettings(node_uuid=shared.uuid, goals=original.spec.goals, layout=original.layout)
    parameters = {parameter.local_id: parameter for parameter in shared.spec.params}
    for parameter in original.spec.params:
        base = parameters.get(parameter.local_id)
        if base is None:
            raise ValueError(f'Unknown shared parameter {original.identifier}/{parameter.local_id}')
        if parameter.type == 'reference' and base.type != 'reference':
            if base.owner == ParameterOwner.FRAMEWORK:
                raise ValueError('Cannot override a fixed framework parameter')
            settings.parameter_sources[parameter.local_id] = parameter.target_id
        elif parameter.model_dump().get('value') != base.model_dump().get('value'):
            if base.owner == ParameterOwner.FRAMEWORK:
                raise ValueError('Cannot override a fixed framework parameter')
            settings.parameter_values[parameter.local_id] = parameter.model_dump().get('value')
    return settings


def _same_dataset_repo(left: DatasetRepoSpec | None, right: DatasetRepoSpec | None) -> bool:
    if left is None or right is None:
        return left is right
    return (left.url, left.commit) == (right.url, right.commit)


def _same_external_dataset(left: DatasetExternalRef | None, right: DatasetExternalRef | None) -> bool:
    """
    Whether two placeholders name the same external dataset.

    A placeholder is read at its instance's dataset-repo pin, so its own
    ``commit`` is only the provenance stamp of when the row was created and
    must not decide equality; the caller compares the pins instead.
    """
    if left is None or right is None:
        return False
    return (left.repo_url, left.dataset_id) == (right.repo_url, right.dataset_id)


def _superseded_datasets(instance: InstanceConfig, base: InstanceSnapshot) -> list[tuple[Dataset, DatasetMeta]]:
    """
    Return the instance's datasets that the template supplies identically, each with its template dataset.

    Defaults are reused only when their actual input payloads agree; otherwise the local data is retained.
    """
    defaults = {dataset.identifier: dataset for dataset in base.datasets}
    revisions = {pin.dataset_uuid: pin.revision_id for pin in base.dataset_revisions}
    same_pin = _same_dataset_repo(instance.ensure_spec().dataset_repo, base.spec.dataset_repo)
    superseded: list[tuple[Dataset, DatasetMeta]] = []
    for dataset in Dataset.objects.for_instance_config(instance).select_related('schema'):
        target = defaults.get(dataset.identifier)
        if target is None or dataset.schema is None:
            continue
        if dataset.identifier and dataset.identifier.startswith(LOCAL_DATA_SLOT_PREFIX):
            # The municipality's own data, even while it still equals the template's
            # placeholder values: it must stay the dataset its inputs read, or edits
            # to it would have no effect.
            continue
        if dataset.is_external_placeholder:
            equal = (
                target.is_external_placeholder
                and same_pin
                and _same_external_dataset(
                    DatasetExternalRef.model_validate(dataset.external_ref) if dataset.external_ref else None,
                    target.external_ref,
                )
            )
        elif target.id in revisions:
            materialization = ensure_dataset_materializations([dataset])[dataset.pk]
            current = DatasetSnapshot.model_validate(materialization.content)
            pinned = DatasetSnapshot.model_validate(Revision.objects.get(pk=revisions[target.id]).content)
            source = SourceDimensions()
            source.resolve([current, pinned])
            equal = comparable_cells(current, source) == comparable_cells(pinned, source)
        else:
            equal = False
        if not equal:
            continue
        target_metrics = {metric.identifier for metric in target.metrics}
        if set(dataset.schema.metrics.values_list('name', flat=True)) != target_metrics:
            continue
        superseded.append((dataset, target))
    return superseded


def _shape_identities(local: InstanceModelSpec, base: InstanceModelSpec) -> dict[str, str]:
    """
    Map an instance's copies of the template's shapes, and their combinations and groups, to the template's.

    A YAML instance mints shape UUIDs from its own identity, so its copy of a template shape has
    another UUID than the template's. `local_spec_from_template` drops such copies by identifier;
    whatever refers to them must follow. A combination matches by its categories, a required
    group by its identifier or else by the combinations it names.
    """
    template = {shape.identifier: shape for shape in base.shapes if shape.identifier}
    identities: dict[str, str] = {}
    for shape in local.shapes:
        target = template.get(shape.identifier) if shape.identifier else None
        if target is None:
            continue
        identities[str(shape.uuid)] = str(target.uuid)
        combinations = {frozenset(item.categories.items()): item.uuid for item in target.combinations}
        for combination in shape.combinations:
            match = combinations.get(frozenset(combination.categories.items()))
            if match is not None:
                identities[str(combination.uuid)] = str(match)
        groups = {group.identifier: group.uuid for group in target.required if group.identifier}
        by_members = {frozenset(str(ref) for ref in group.combinations): group.uuid for group in target.required}
        for group in shape.required:
            members = frozenset(identities.get(str(ref), str(ref)) for ref in group.combinations)
            match = groups.get(group.identifier) if group.identifier else None
            match = match or by_members.get(members)
            if match is not None:
                identities[str(group.uuid)] = str(match)
    return identities


def _remap_dataset_shapes(instance: InstanceConfig, identities: dict[str, str]) -> None:
    """Point the instance's datasets at the template's shapes rather than at the copies they replace."""
    for dataset in Dataset.objects.governed_by_instance(instance):
        shape = (dataset.spec or {}).get(SHAPE_SPEC_KEY)
        if shape is not None and str(shape) in identities:
            Dataset.objects.filter(pk=dataset.pk).update(spec={**dataset.spec, SHAPE_SPEC_KEY: identities[str(shape)]})


def _dataset_identities(superseded: list[tuple[Dataset, DatasetMeta]]) -> dict[str, str]:
    identities: dict[str, str] = {}
    for dataset, target in superseded:
        assert dataset.schema is not None
        target_metrics = {metric.identifier: metric for metric in target.metrics}
        identities[str(dataset.uuid)] = str(target.id)
        for metric in dataset.schema.metrics.all():
            identities[str(metric.uuid)] = str(target_metrics[metric.name].id)
    return identities


def _delete_datasets(instance: InstanceConfig, datasets: list[Dataset]) -> list[str]:
    """
    Delete local copies the instance no longer reads, with schemas nothing else uses.

    Refuses a dataset any effective binding still references, so only true
    leftovers go: after conversion the instance reads the template's copy.
    """
    import json

    referenced = json.dumps([b.model_dump(mode='json') for b in build_instance_snapshot(instance).bindings])
    removed: list[str] = []
    for dataset in datasets:
        if str(dataset.uuid) in referenced:
            continue
        schema = dataset.schema
        identifier = dataset.identifier or str(dataset.uuid)
        dataset.delete()
        if (
            schema is not None
            and not schema.datasets.exists()
            and not DatasetSchemaScope.objects
            .filter(schema=schema)
            .exclude(scope_content_type=ContentType.objects.get_for_model(instance), scope_id=instance.pk)
            .exists()
        ):
            schema.delete()
        removed.append(identifier)
    return removed


def _bind_local_data_slots(instance: InstanceConfig) -> int:
    """
    Make every input that reads a `kommune/*` slot read the instance's own copy of it, where it has one.

    The template may read a slot from more ports than the instance's copied
    graph did (availability and data-quality siblings); those would otherwise
    fall back to the template's placeholder copy, so one slot would be read
    from two datasets. Returns the number of ports redirected.
    """
    own = {
        dataset.identifier: dataset
        for dataset in Dataset.objects.for_instance_config(instance).select_related('schema')
        if dataset.identifier and dataset.identifier.startswith(LOCAL_DATA_SLOT_PREFIX)
    }

    def is_foreign_copy(binding: InputBindingSnapshot) -> bool:
        source = binding.dataset_source
        return source is not None and source.dataset in own and source.dataset_uuid != own[source.dataset].uuid

    by_port: dict[tuple[UUID, UUID], list[InputBindingSnapshot]] = defaultdict(list)
    for binding in build_instance_snapshot(instance).bindings:
        by_port[(binding.node_id, binding.port_id)].append(binding)
    redirected = 0
    for (node_uuid, port_uuid), bindings in by_port.items():
        if not any(is_foreign_copy(binding) for binding in bindings):
            continue
        replacement = []
        for binding in bindings:
            source = binding.dataset_source
            if source is None or not is_foreign_copy(binding):
                replacement.append(binding)
                continue
            local = own[source.dataset]
            assert local.schema is not None
            metric = local.schema.metrics.get(name=source.metric)
            update = {'dataset_uuid': local.uuid, 'metric_uuid': metric.uuid, 'dataset_revision': None}
            replacement.append(binding.model_copy(update={'source': source.model_copy(update=update)}))
        InputPortBindingSet.objects.update_or_create(
            instance=instance, node_uuid=node_uuid, port_uuid=port_uuid, defaults={'bindings': replacement}
        )
        redirected += 1
    return redirected


@transaction.atomic
def remove_superseded_datasets(instance: InstanceConfig) -> list[str]:
    """Delete a framework instance's leftover copies of datasets it now reads from its template revision."""
    if instance.template_revision is None:
        raise ValueError('%s does not inherit from a template' % instance.identifier)
    base = InstanceSnapshot.from_serialized_data(instance.template_revision.content['model_snapshot']['structured'])
    removed = _delete_datasets(instance, [dataset for dataset, _target in _superseded_datasets(instance, base)])
    instance.invalidate_cache()
    return removed


def _conversion_node_settings(
    before: InstanceSnapshot, shared: dict[str | None, NodeSnapshot], identities: dict[str, str]
) -> list[InheritedNodeSettings]:
    settings = []
    for node in before.nodes:
        target = shared.get(node.identifier)
        if target is None:
            continue
        assert node.spec is not None
        assert target.spec is not None
        # A spec can name another node or port by UUID (an action's effect target does), and the
        # instance's copy carries its own UUIDs. Compare in the template's identities, or every
        # such reference reads as a change to the calculation.
        excluded = {'input_ports', 'output_ports', 'params', 'goals'}
        left = remap_json(node.spec.model_dump(mode='json', exclude=excluded), identities)
        right = target.spec.model_dump(mode='json', exclude=excluded)
        if left != right:
            raise ValueError(f'{node.identifier} changes the framework calculation definition')
        settings.append(_node_settings(node, target))
    return settings


def _convert_bindings(
    config: InstanceConfig,
    before: InstanceSnapshot,
    base: InstanceSnapshot,
    identities: dict[str, str],
) -> int:
    framework_ports = {
        (node.uuid, port.id)
        for node in base.nodes
        if node.spec is not None
        for port in node.spec.input_ports
        if port.binding_owner == 'framework'
    }
    groups = defaultdict(list)
    for binding in before.bindings:
        mapped = InputBindingSnapshot.model_validate(remap_json(binding.model_dump(mode='json'), identities))
        mapped.uuid = uuid4()
        groups[(mapped.node_id, mapped.port_id)].append(mapped)
    base_groups = defaultdict(list)
    for binding in base.bindings:
        base_groups[(binding.node_id, binding.port_id)].append(binding)
    adopted_framework_bindings = 0
    # Every input of a local node is represented here as well, so shared
    # sources never require an FK to a mutable template NodeConfig.
    for node_id, port_id in groups.keys() | base_groups.keys():
        bindings = groups[(node_id, port_id)]
        base_bindings = base_groups.get((node_id, port_id), [])

        def comparable(binding: InputBindingSnapshot) -> dict[str, JsonValue]:
            data = binding.model_dump(mode='json', exclude={'uuid'})
            data['source'].pop('dataset_revision', None)
            return data

        if [comparable(b) for b in bindings] != [comparable(b) for b in base_bindings]:
            if (node_id, port_id) in framework_ports:
                # The published method owns this input. An older copied graph
                # must not turn its former selection into a local override.
                adopted_framework_bindings += 1
                continue
            InputPortBindingSet.objects.create(instance=config, node_uuid=node_id, port_uuid=port_id, bindings=bindings)
    return adopted_framework_bindings


@transaction.atomic
def infer_inventory_years(instance: InstanceConfig, snapshot: InstanceSnapshot) -> list[int] | None:
    """
    Read an undeclared instance's skipped years from the data behind its inventory contracts.

    A year of the historical span is an inventory year when an instance-owned dataset bound
    to a port with an inventory-year contract has a value in it. Only those inputs say what
    the city has inventoried: the local copies of the factor tables hold a value in every
    year, and would make every year look like one.

    Returns the skipped years, or ``None`` when there is nothing to infer from. The first and
    last historical years are inventory years by definition, so the span is kept as declared
    even when an edge year holds no data; the caller reports that rather than moving it.
    """
    years = instance.ensure_spec().years
    if years.min_historical is None or years.max_historical is None:
        return None
    contract_ports = {
        (node.uuid, port.id)
        for node in snapshot.nodes
        if node.spec is not None
        for port in node.spec.input_ports
        if port.binding_owner == 'instance' and port.validation is not None and port.validation.years == 'inventory'
    }
    sources = [
        (binding.source.dataset_uuid, binding.source.metric_uuid)
        for binding in snapshot.bindings
        if (binding.node_id, binding.port_id) in contract_ports and binding.source.kind == 'dataset'
    ]
    observed: set[int] = set()
    for dataset_uuid, metric_uuid in sources:
        if dataset_uuid is None or metric_uuid is None:
            continue
        observed.update(
            DataPoint.objects
            .filter(
                dataset__uuid=dataset_uuid,
                metric__uuid=metric_uuid,
                value__isnull=False,
                date__year__gte=years.min_historical,
                date__year__lte=years.max_historical,
            )
            .annotate(year=ExtractYear('date'))
            .values_list('year', flat=True)
            .distinct()
        )
    if not observed:
        return None
    inventory = observed | {years.min_historical, years.max_historical}
    return [year for year in range(years.min_historical, years.max_historical + 1) if year not in inventory]


def _conversion_preflight(
    instance: InstanceConfig, framework: Framework, base: InstanceSnapshot, before: InstanceSnapshot
) -> tuple[dict[str, str], _DimensionPlan]:
    """
    Find everything that would stop a conversion before anything is written, and report it together.

    That is a copied node whose ports differ from the template's, and a category with data and no
    counterpart in the framework. Each needs a change to the instance's model or data first, so
    reporting them one at a time would cost a dry run for each.
    """
    identities, errors = _match_nodes(base, before)
    plan, dimension_errors = _plan_dimensions(instance, framework)
    errors.extend(dimension_errors)
    if errors:
        raise ValueError(
            f'{instance.identifier} cannot be converted to this template revision:\n' + '\n'.join(f'- {e}' for e in errors)
        )
    return identities, plan


def convert_to_framework(instance: InstanceConfig, framework: Framework, revision: Revision) -> dict[str, int | list[int] | None]:
    """Adopt shared identities and remove copied nodes, preserving local bindings and data."""
    if instance.config_source != 'database':
        raise ValueError('Sync and verify the database-backed instance before converting it')
    if instance.has_framework_config():
        raise ValueError('Instance already has framework membership; use an explicit release upgrade instead')

    base = InstanceSnapshot.from_serialized_data(revision.content['model_snapshot']['structured'])
    normalize_legacy_dataset_ports(instance)
    with set_i18n_context(instance.primary_language, instance.other_languages):
        before = build_instance_snapshot(instance)
        identities, plan = _conversion_preflight(instance, framework, base, before)
        shared = {node.identifier: node for node in base.nodes}
        settings = _conversion_node_settings(before, shared, identities)
        identities.update(_adopt_dimensions(instance, plan))
        _adopt_schemas(instance, framework, identities)
        superseded = _superseded_datasets(instance, base)
        identities.update(_dataset_identities(superseded))
        FrameworkConfig.objects.create(
            framework=framework,
            instance_config=instance,
            organization_name=instance.organization.name,
        )
        shape_identities = _shape_identities(instance.ensure_spec(), base.spec)
        identities.update(shape_identities)
        instance.spec = local_spec_from_template(instance.ensure_spec(), base)
        ensure_instance_shapes(instance.spec, base.spec)
        _remap_dataset_shapes(instance, shape_identities)
        instance.template_revision = revision
        instance.node_settings = migrate_inherited_node_settings(instance.spec, settings, base)
        instance.save(update_fields=['template_revision', 'node_settings', 'spec'])
        adopted_framework_bindings = _convert_bindings(instance, before, base, identities)
        NodeInputPortBinding.objects.filter(instance=instance).delete()
        shared_rows = instance.nodes.filter(identifier__in=shared)
        # Page FKs are authoring references; point them at the surviving template
        # row with the same shared identity before removing the copied rows.

        template = framework.template_instance
        assert template is not None
        template_nodes = {node.identifier: node for node in template.nodes.all()}
        for node in shared_rows:
            OutcomePage.objects.filter(outcome_node=node).update(outcome_node=template_nodes[node.identifier])
            instance.nodes.filter(indicator_node=node).update(indicator_node=template_nodes[node.identifier])
        count = shared_rows.count()
        shared_rows.delete()
        # Local specs can reference shared identities (e.g. indicator nodes).
        for node in instance.nodes.all():
            if node.spec is not None:
                type(node).objects.filter(pk=node.pk).update(spec=remap_json(node.spec.model_dump(mode='json'), identities))
        # The instance now reads these from the template; its identical copies would only
        # show up as editable datasets that feed nothing.
        removed_datasets = _delete_datasets(instance, [dataset for dataset, _target in superseded])
        _bind_local_data_slots(instance)

        for dataset in Dataset.objects.governed_by_instance(instance).filter(is_external_placeholder=False):
            refresh_dataset_materialization(dataset, touch=False)
        instance.refresh_from_db()
        effective = build_instance_snapshot(instance)
        inferred_skipped = None
        if instance.ensure_spec().years.skipped is None:
            inferred_skipped = infer_inventory_years(instance, effective)
            if inferred_skipped is not None:
                instance.update_years(skipped=inferred_skipped)
                effective = build_instance_snapshot(instance)

        build_instance_graph(effective)
        instance.invalidate_cache()
        return {
            # None: the calendar was declared already, or there was nothing to infer it from.
            'inferred_skipped_years': inferred_skipped,
            'shared_nodes': count,
            'local_nodes': instance.nodes.count(),
            'binding_overrides': instance.binding_overrides.count(),
            'adopted_framework_bindings': adopted_framework_bindings,
            'removed_datasets': len(removed_datasets),
        }
