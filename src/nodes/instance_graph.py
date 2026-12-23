from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Annotated, Any
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from django.utils.module_loading import import_string
from pydantic import Field, PrivateAttr, model_validator

from kausal_common.i18n.pydantic import I18nString, set_i18n_context

from nodes.constants import VALUE_COLUMN
from nodes.constraints.rules import MissingPortRoleError
from nodes.defs.binding_def import AnyPortBindingDef, DatasetBindingDef, EdgeBindingDef, NodePortRef
from nodes.defs.graph import (
    DatasetMeta,
    DatasetMetricMeta,
    DimensionCategoryMeta,
    DimensionMeta,
    FrozenGraphModel,
    InstanceGraphBoundModel,
)
from nodes.defs.instance_defs import InstanceMetadata, InstanceModelSpec  # noqa: TC001
from nodes.defs.node_defs import ActionConfig, FormulaConfig, NodeSpec, PipelineConfig, SimpleConfig, TypeConfig
from nodes.defs.port_def import InputPortDef, OutputPortDef, pair_input_ports_to_outputs
from nodes.shapes import resolve_shapes

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping

    import networkx as nx

    from datasets.shapes import DatasetMetricPair, DatasetShapeProfile
    from nodes.constraints.compile import ShapeRuleCompilation
    from nodes.constraints.solver import ConstraintProgram, ConstraintSolveResult, GraphOverlay
    from nodes.data_entry import EntryLayout
    from nodes.instance_serialization import InstanceSnapshot
    from nodes.node import Node
    from nodes.shapes import EffectiveShape


# v5: canonical edge order is creation (pk) order, not NodeEdge.Meta ordering;
#     binding positions built from a snapshot change accordingly.
# v7: a dataset input port takes the dataset's authored unit before the node's own.

# v7: input ports carry delivered-value contracts and their port dependencies.
# v8: data-entry layouts and explicit disconnections are available to editor queries.
# v10: template role is available to declaration validation.
INSTANCE_GRAPH_FORMAT_VERSION = 10


class InstanceGraphDiagnostic(FrozenGraphModel):
    code: str
    message: str
    node_id: UUID | None = None
    port_id: UUID | None = None
    binding_id: UUID | None = None


@dataclass(frozen=True)
class NodeEditContext:
    """Request-wide editing authority, shared by all nodes in a displayed graph."""

    can_change_instance: bool
    is_draft: bool
    is_template: bool
    is_superuser: bool = False


class NodeMeta(InstanceGraphBoundModel):
    id: UUID
    identifier: str | None = None
    node_class_path: str
    spec: NodeSpec
    name: I18nString | None = None
    short_name: I18nString | None = None
    short_description: I18nString | None = None
    description: I18nString | None = None
    goal: I18nString | None = None
    color: str = ''
    order: int | None = None
    is_visible: bool = True
    template_revision_id: int | None = None
    indicator_node_id: UUID | None = None
    copy_of_id: UUID | None = None

    @classmethod
    def can_edit(
        cls,
        context: NodeEditContext,
        *,
        inherited: bool,
        node_is_editable: bool = True,
        definition_is_editable: bool = True,
        binding_owner: str | None = None,
    ) -> bool:
        """
        One policy for node/port definitions and input selection in the active graph.

        ``inherited`` is relative to the active instance, never to a node's
        historical origin. Supplying ``binding_owner`` asks about input sources
        rather than the definition. Framework membership does not lock local nodes.
        """
        if not context.is_draft or not context.can_change_instance:
            return False
        if inherited:
            return binding_owner == 'instance'
        if context.is_template:
            return True
        if not node_is_editable and not context.is_superuser:
            return False
        return binding_owner is not None or definition_is_editable

    @cached_property
    def node_class(self) -> type[Node]:
        return import_string(self.node_class_path)

    @property
    def input_bindings(self) -> tuple[AnyPortBindingDef, ...]:
        return self.graph.bindings_for_node(self.id)

    def bindings_for_port(self, port_id: UUID) -> tuple[AnyPortBindingDef, ...]:
        return self.graph.bindings_by_input.get((self.id, port_id), ())

    def _spec_with_ports(self, inputs: list[InputPortDef], outputs: list[OutputPortDef]) -> NodeSpec:
        data = self.spec.model_dump()
        data.update(input_ports=inputs, output_ports=outputs)
        return NodeSpec.model_validate(data)

    def add_input_port(self, port: InputPortDef) -> NodeSpec:
        """Return a new spec, creating the output required by the input role's declaration."""
        from nodes.units import unit_registry

        if any(existing.id == port.id for existing in self.spec.input_ports):
            raise ValueError(f'Input port {port.id} already exists')
        declarations = self.node_class.input_port_declarations
        role = port.role
        if role is None and len(self.node_class.input_port_declarations) == 1:
            role = self.node_class.input_port_declarations[0].role
            port = port.model_copy(update={'role': role})
        declaration = next((item for item in declarations if item.role == role), None)
        if declaration is None or not declaration.paired_output:
            return self._spec_with_ports([*self.spec.input_ports, port], list(self.spec.output_ports))
        # Port creation precedes editing in the UI. Pair identity comes from
        # UUIDs; generate a collision-free metric name and editable defaults.
        identifier = port.identifier
        if identifier is None:
            used = {
                str(value)
                for existing in self.spec.output_ports
                for value in (existing.identifier, existing.column_id)
                if value is not None
            }
            used.update(str(existing.identifier) for existing in self.spec.input_ports if existing.identifier is not None)
            used.add(VALUE_COLUMN)
            base = str(declaration.instance_identifier)
            identifier = base
            index = 2
            while identifier in used:
                identifier = f'{base}{index}'
                index += 1
        default_output = self.spec.output_ports[0] if self.spec.output_ports else None
        unit = port.unit
        if unit is None:
            unit = default_output.unit if default_output is not None else unit_registry.dimensionless
        quantity = port.quantity
        if quantity is None:
            quantity = (default_output.quantity if default_output is not None else None) or 'number'
        output = OutputPortDef(
            id=uuid4(),
            identifier=identifier,
            column_id=identifier,
            label=port.label,
            quantity=quantity,
            unit=unit,
            # The node computes one frame for all its outputs, so a new one shares the others' shape.
            dimensions=default_output.dimensions if default_output is not None else None,
        )
        port = port.model_copy(update={'paired_output_port_id': output.id, 'is_editable': False})
        return self._add_paired_output(output, declaration.role, [*self.spec.input_ports, port])

    def add_output_port(self, port: OutputPortDef) -> NodeSpec:
        """Return a new spec, creating an input when the class declares paired outputs."""
        if any(existing.id == port.id for existing in self.spec.output_ports):
            raise ValueError(f'Output port {port.id} already exists')
        paired = [item for item in self.node_class.input_port_declarations if item.paired_output]
        if not paired:
            return self._spec_with_ports(list(self.spec.input_ports), [*self.spec.output_ports, port])
        if len(paired) != 1:
            raise ValueError('Cannot choose between multiple input roles with paired outputs')
        return self._add_paired_output(port, paired[0].role, list(self.spec.input_ports))

    def _add_paired_output(self, port: OutputPortDef, role: str, inputs: list[InputPortDef]) -> NodeSpec:
        outputs = [*self.spec.output_ports, port]
        # A sole unnamed metric runs in Value. Preserve that column when the
        # node becomes multi-metric; every output now needs an explicit column.
        outputs = [
            output.model_copy(update={'column_id': output.column_id or output.identifier or VALUE_COLUMN}) for output in outputs
        ]
        candidates = [item for item in inputs if item.role in (None, role)]
        other_inputs = [item for item in inputs if item.role not in (None, role)]
        declaration = next(item for item in self.node_class.input_port_declarations if item.role == role)
        inputs = pair_input_ports_to_outputs(candidates, outputs, role=role, keep_unpaired=False, default_multi=declaration.multi)
        return self._spec_with_ports([*inputs, *other_inputs], outputs)

    def _has_declaration_identifier_match(self, port: InputPortDef) -> bool:
        if port.identifier is None:
            return False
        return any(declaration.instance_identifier == port.identifier for declaration in self.node_class.input_port_declarations)

    @cached_property
    def _port_role_inference(self) -> tuple[dict[UUID, str], tuple[InstanceGraphDiagnostic, ...]]:
        """
        Legacy role classification, delegated to the node class.

        Derived state, recomputed per hydrated graph: the class hook
        (``Node.infer_legacy_port_roles()``) sees only candidate ports —
        authored roles and declaration-identifier matches are filtered out
        here — and every inferred role must exist in the class declarations.
        Goes away once persisted ports carry explicit roles.
        """
        from nodes.constraints.rules import ShapeRuleError

        try:
            node_class = self.node_class
        except ImportError:
            return {}, ()  # a broken class path gets its diagnostic from rule compilation
        candidates = tuple(
            port for port in self.spec.input_ports if port.role is None and not self._has_declaration_identifier_match(port)
        )
        if not candidates:
            return {}, ()
        metadata = self.graph.metadata
        # The hook may import runtime modules that construct i18n values.
        with set_i18n_context(metadata.primary_language, metadata.other_languages):
            result = node_class.infer_legacy_port_roles(self, candidates)

        candidate_ids = {port.id for port in candidates}
        declared_roles = {declaration.role for declaration in node_class.input_port_declarations}
        roles: dict[UUID, str] = {}
        diagnostics: list[InstanceGraphDiagnostic] = []
        for item in result.inferred:
            if item.port_id not in candidate_ids:
                raise ShapeRuleError(
                    f'{self.node_class_path} (node {self.identifier or self.id}): '
                    f'inferred a role for non-candidate port {item.port_id}'
                )
            if item.role not in declared_roles:
                raise ShapeRuleError(
                    f'{self.node_class_path} (node {self.identifier or self.id}): '
                    f'inferred undeclared role {item.role!r} for port {item.port_id}'
                )
            roles[item.port_id] = item.role
            diagnostics.append(
                InstanceGraphDiagnostic(
                    code='inferred_port_role',
                    message=f'Input port {item.port_id} classified as {item.role!r} from {item.basis}',
                    node_id=self.id,
                    port_id=item.port_id,
                )
            )
        diagnostics.extend(
            InstanceGraphDiagnostic(
                # A deliberate refusal is the class saying it does not consume
                # this binding; an unclassified one is the class unable to say
                # what the binding is for, which the runtime treats as a fault.
                code='unused_port_role' if refusal.deliberate else 'unclassified_port_role',
                message=f'Input port {refusal.port_id}: {refusal.reason}',
                node_id=self.id,
                port_id=refusal.port_id,
            )
            for refusal in result.unclassified
        )
        return roles, tuple(diagnostics)

    @property
    def inferred_port_roles(self) -> dict[UUID, str]:
        return self._port_role_inference[0]

    @property
    def port_role_diagnostics(self) -> tuple[InstanceGraphDiagnostic, ...]:
        return self._port_role_inference[1]

    def role_for_input_port(self, port: InputPortDef) -> str | None:
        """
        Resolve one input port's semantic role.

        Precedence: the authored ``InputPortDef.role``, then the derived
        legacy classification, then matching the port identifier against the
        class declaration's instance identifier (covers snapshots synced
        before roles were persisted).
        """
        if port.role is not None:
            return port.role
        inferred = self.inferred_port_roles.get(port.id)
        if inferred is not None:
            return inferred
        if port.identifier is not None:
            for declaration in self.node_class.input_port_declarations:
                if declaration.instance_identifier == port.identifier:
                    return declaration.role
        return None

    def role_for_output_port(self, port: OutputPortDef) -> str | None:
        if port.role is not None:
            return port.role
        if port.identifier is not None:
            for declaration in self.node_class.output_port_declarations:
                if declaration.identifier == port.identifier:
                    return declaration.role
        return None

    def input_ports_for_role(self, role: str) -> tuple[InputPortDef, ...]:
        return tuple(port for port in self.spec.input_ports if self.role_for_input_port(port) == role)

    def input_port_ids_for_roles(self, *roles: str) -> tuple[UUID, ...]:
        """Port UUIDs whose role is any of the given roles, in spec port order."""
        wanted = set(roles)
        return tuple(port.id for port in self.spec.input_ports if self.role_for_input_port(port) in wanted)

    def require_input_port(self, role: str) -> InputPortDef:
        ports = self.input_ports_for_role(role)
        if len(ports) == 1:
            return ports[0]
        if not ports:
            raise MissingPortRoleError(self.id, 'input', role)
        raise ValueError(f'Node {self.id} has {len(ports)} input ports for role {role!r}; use input_ports_for_role()')

    def require_output_port(self, role: str) -> OutputPortDef:
        ports = tuple(port for port in self.spec.output_ports if self.role_for_output_port(port) == role)
        if len(ports) == 1:
            return ports[0]
        if len(ports) > 1:
            raise ValueError(f'Node {self.id} has {len(ports)} output ports for role {role!r}')
        declarations = self.node_class.output_port_declarations
        if len(declarations) == 1 and declarations[0].role == role and len(self.spec.output_ports) == 1:
            return self.spec.output_ports[0]
        raise MissingPortRoleError(self.id, 'output', role)


GraphBinding = Annotated[AnyPortBindingDef, Field(discriminator='kind')]


class InstanceGraph(FrozenGraphModel):
    format_version: int = INSTANCE_GRAPH_FORMAT_VERSION
    instance_id: UUID
    copy_of_id: UUID | None = None
    metadata: InstanceMetadata
    spec: InstanceModelSpec
    composition_errors: tuple[str, ...] = ()
    disconnected_inputs: tuple[tuple[UUID, UUID], ...] = ()
    nodes: tuple[NodeMeta, ...] = ()
    bindings: tuple[GraphBinding, ...] = ()
    dimensions: tuple[DimensionMeta, ...] = ()
    datasets: tuple[DatasetMeta, ...] = ()
    pinned_revisions: dict[UUID, int] = Field(default_factory=dict)
    """The dataset revision this graph reads, by dataset uuid; a dataset not here reads its live draft."""

    @property
    def is_template(self) -> bool:
        return self.metadata.is_template

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, InstanceGraph):
            return NotImplemented
        # Pydantic's default also compares PrivateAttr/cached_property state.
        # Those are deliberately outside this value object's identity.
        return self.model_dump(mode='python') == other.model_dump(mode='python')

    def __hash__(self) -> int:
        raise TypeError(f'unhashable type: {type(self).__name__!r}')

    @model_validator(mode='after')
    def validate_and_bind(self) -> InstanceGraph:
        if self.format_version != INSTANCE_GRAPH_FORMAT_VERSION:
            raise ValueError(
                f'Unsupported InstanceGraph format version {self.format_version}; expected {INSTANCE_GRAPH_FORMAT_VERSION}'
            )
        self._validate_unique_ids()
        for child in (*self.nodes, *self.bindings):
            child._bind_graph(self)
        return self

    def _validate_unique_ids(self) -> None:
        for name, values in (
            ('node', self.nodes),
            ('binding', self.bindings),
            ('dimension', self.dimensions),
            ('dataset', self.datasets),
        ):
            ids = [value.id for value in values]
            if len(ids) != len(set(ids)):
                raise ValueError(f'Duplicate {name} UUID in InstanceGraph')
        category_ids = [category.id for dimension in self.dimensions for category in dimension.categories]
        if len(category_ids) != len(set(category_ids)):
            raise ValueError('Duplicate dimension category UUID in InstanceGraph')
        metric_ids = [metric.id for dataset in self.datasets for metric in dataset.metrics]
        if len(metric_ids) != len(set(metric_ids)):
            raise ValueError('Duplicate dataset metric UUID in InstanceGraph')

    _solve_cache: dict[Any, ConstraintSolveResult] = PrivateAttr(default_factory=dict)

    @cached_property
    def shapes(self) -> dict[UUID, EffectiveShape]:
        """The composed spec's shapes with their inheritance resolved. Derived, not serialized."""
        return resolve_shapes(self.spec.shapes)

    @cached_property
    def data_entry(self) -> EntryLayout:
        from nodes.data_entry import resolve_data_entry

        return resolve_data_entry(self)

    @cached_property
    def constraint_program(self) -> ConstraintProgram:
        """The compiled constraint program for the graph's own bindings. Derived, not serialized."""
        from nodes.constraints.solver import compile_constraint_program

        with set_i18n_context(self.metadata.primary_language, self.metadata.other_languages):
            return compile_constraint_program(self)

    def describe_uuid(self, value: UUID) -> str:
        """Best-effort human-readable label for a graph UUID, for diagnostics only."""
        dimension = self.dimension_by_id.get(value)
        if dimension is not None:
            return dimension.identifier
        category = self.category_by_id.get(value)
        if category is not None and category.identifier is not None:
            return category.identifier
        node = self.node_by_id.get(value)
        if node is not None and node.identifier is not None:
            return node.identifier
        dataset = self.dataset_by_id.get(value)
        if dataset is not None and dataset.identifier is not None:
            return dataset.identifier
        metric = self.metric_by_id.get(value)
        if metric is not None and metric.identifier is not None:
            return metric.identifier
        return str(value)

    def solve_constraints(
        self,
        *,
        profiles: Mapping[DatasetMetricPair, DatasetShapeProfile] | None = None,
        overlay: GraphOverlay | None = None,
    ) -> ConstraintSolveResult:
        """
        Solve the constraint program, optionally against a hypothetical binding overlay.

        Results are memoized in-process only, keyed by profile versions and the
        overlay content: the compiled program and solver are code, so a cache
        entry must never outlive this hydrated graph object.
        """
        from nodes.constraints.solver import compile_constraint_program, solve_constraint_program

        profiles_key = (
            tuple(sorted((str(pair[0]), str(pair[1]), profile.source_version) for pair, profile in profiles.items()))
            if profiles
            else ()
        )
        cache_key = (profiles_key, overlay.cache_key() if overlay is not None else None)
        cached = self._solve_cache.get(cache_key)
        if cached is not None:
            return cached
        if overlay is None:
            program = self.constraint_program
        else:
            with set_i18n_context(self.metadata.primary_language, self.metadata.other_languages):
                program = compile_constraint_program(self, bindings=overlay.apply(self.bindings))
        result = solve_constraint_program(program, describe=self.describe_uuid, profiles=profiles)
        self._solve_cache[cache_key] = result
        return result

    @cached_property
    def shape_rule_compilation(self) -> ShapeRuleCompilation:
        """
        Compiled shape rules for every node, with per-node diagnostics.

        Derived state: imports node classes lazily and validates each declared
        rule against this graph. Structurally invalid rules raise
        ``ShapeRuleError``; nodes whose legacy ports lack roles compile to no
        rules and a diagnostic.
        """
        from nodes.constraints.compile import compile_shape_rules

        # Rule compilation imports runtime node modules lazily; some of them
        # construct i18n Pydantic values at import time and need a language
        # context, exactly like the loaders that import them today.
        with set_i18n_context(self.metadata.primary_language, self.metadata.other_languages):
            return compile_shape_rules(self)

    @cached_property
    def diagnostics(self) -> tuple[InstanceGraphDiagnostic, ...]:  # noqa: C901, PLR0912
        diagnostics: list[InstanceGraphDiagnostic] = [
            diagnostic for node in self.nodes for diagnostic in node.port_role_diagnostics
        ]
        for binding in self.bindings:
            target = binding.port_ref
            if target.node_uuid is None:
                diagnostics.append(
                    InstanceGraphDiagnostic(
                        code='missing_target_node_uuid',
                        message=f'Binding {binding.id} has no target node UUID',
                        binding_id=binding.id,
                        port_id=target.port_id,
                    )
                )
                continue
            node = self.node_by_id.get(target.node_uuid)
            if node is None:
                diagnostics.append(
                    InstanceGraphDiagnostic(
                        code='unknown_target_node',
                        message=f'Binding {binding.id} targets unknown node {target.node_uuid}',
                        node_id=target.node_uuid,
                        port_id=target.port_id,
                        binding_id=binding.id,
                    )
                )
                continue
            if target.port_id not in node.spec.input_port_by_id:
                diagnostics.append(
                    InstanceGraphDiagnostic(
                        code='unknown_input_port',
                        message=f'Binding {binding.id} targets unknown input port {target.port_id}',
                        node_id=target.node_uuid,
                        port_id=target.port_id,
                        binding_id=binding.id,
                    )
                )
            if isinstance(binding, EdgeBindingDef):
                source = binding.from_ref
                if source.node_uuid is None:
                    diagnostics.append(
                        InstanceGraphDiagnostic(
                            code='missing_source_node_uuid',
                            message=f'Binding {binding.id} has no source node UUID',
                            binding_id=binding.id,
                            port_id=source.port_id,
                        )
                    )
                    continue
                source_node = self.node_by_id.get(source.node_uuid)
                if source_node is None:
                    diagnostics.append(
                        InstanceGraphDiagnostic(
                            code='unknown_source_node',
                            message=f'Binding {binding.id} references unknown source node {source.node_uuid}',
                            node_id=source.node_uuid,
                            port_id=source.port_id,
                            binding_id=binding.id,
                        )
                    )
                    continue
                if source.port_id not in source_node.spec.output_port_by_id:
                    diagnostics.append(
                        InstanceGraphDiagnostic(
                            code='unknown_output_port',
                            message=f'Binding {binding.id} references unknown output port {source.port_id}',
                            node_id=source.node_uuid,
                            port_id=source.port_id,
                            binding_id=binding.id,
                        )
                    )
            elif isinstance(binding, DatasetBindingDef):
                if binding.dataset_uuid is None or binding.metric_uuid is None:
                    diagnostics.append(
                        InstanceGraphDiagnostic(
                            code='missing_dataset_or_metric_uuid',
                            message=f'Dataset binding {binding.id} lacks canonical dataset or metric UUID',
                            binding_id=binding.id,
                        )
                    )
                    continue
                dataset = self.dataset_by_id.get(binding.dataset_uuid)
                if dataset is None:
                    diagnostics.append(
                        InstanceGraphDiagnostic(
                            code='unknown_dataset',
                            message=f'Binding {binding.id} references unknown dataset {binding.dataset_uuid}',
                            binding_id=binding.id,
                        )
                    )
                    continue
                if binding.metric_uuid not in dataset.metric_by_id:
                    diagnostics.append(
                        InstanceGraphDiagnostic(
                            code='unknown_metric',
                            message=f'Binding {binding.id} references unknown metric {binding.metric_uuid}',
                            binding_id=binding.id,
                        )
                    )

        import networkx as nx

        if not nx.is_directed_acyclic_graph(self.nx_graph):
            diagnostics.append(
                InstanceGraphDiagnostic(
                    code='directed_cycle',
                    message='InstanceGraph contains a directed cycle',
                )
            )
        return tuple(diagnostics)

    @cached_property
    def node_by_id(self) -> dict[UUID, NodeMeta]:
        return {node.id: node for node in self.nodes}

    @cached_property
    def node_by_identifier(self) -> dict[str, NodeMeta]:
        return {node.identifier: node for node in self.nodes if node.identifier is not None}

    @cached_property
    def input_port_by_id(self) -> dict[tuple[UUID, UUID], InputPortDef]:
        return {(node.id, port.id): port for node in self.nodes for port in node.spec.input_ports}

    @cached_property
    def output_port_by_id(self) -> dict[tuple[UUID, UUID], OutputPortDef]:
        return {(node.id, port.id): port for node in self.nodes for port in node.spec.output_ports}

    @cached_property
    def binding_by_id(self) -> dict[UUID, AnyPortBindingDef]:
        return {binding.id: binding for binding in self.bindings}

    @cached_property
    def bindings_by_input(self) -> dict[tuple[UUID, UUID], tuple[AnyPortBindingDef, ...]]:
        grouped: dict[tuple[UUID, UUID], list[AnyPortBindingDef]] = {}
        for binding in self.bindings:
            node_id = binding.port_ref.node_uuid
            if node_id is None:
                continue
            grouped.setdefault((node_id, binding.port_ref.port_id), []).append(binding)
        return {key: tuple(sorted(values, key=lambda binding: binding.position)) for key, values in grouped.items()}

    def bindings_for_node(self, node_id: UUID) -> tuple[AnyPortBindingDef, ...]:
        values = [binding for binding in self.bindings if binding.port_ref.node_uuid == node_id]
        return tuple(sorted(values, key=lambda binding: (binding.position, str(binding.id))))

    @cached_property
    def dimension_by_id(self) -> dict[UUID, DimensionMeta]:
        return {dimension.id: dimension for dimension in self.dimensions}

    @cached_property
    def dimension_by_identifier(self) -> dict[str, DimensionMeta]:
        return {dimension.identifier: dimension for dimension in self.dimensions}

    def require_dimension(self, identifier: str) -> DimensionMeta:
        """Resolve a dimension role selector to graph identity, for use in ``shape_rules()``."""
        try:
            return self.dimension_by_identifier[identifier]
        except KeyError:
            raise ValueError(f'Instance {self.instance_id} has no dimension {identifier!r}') from None

    @cached_property
    def category_by_id(self) -> dict[UUID, DimensionCategoryMeta]:
        return {category.id: category for dimension in self.dimensions for category in dimension.categories}

    @cached_property
    def dataset_by_id(self) -> dict[UUID, DatasetMeta]:
        return {dataset.id: dataset for dataset in self.datasets}

    @cached_property
    def metric_by_id(self) -> dict[UUID, DatasetMetricMeta]:
        return {metric.id: metric for dataset in self.datasets for metric in dataset.metrics}

    @cached_property
    def nx_graph(self) -> nx.DiGraph[UUID]:
        import networkx as nx

        graph: nx.DiGraph[UUID] = nx.DiGraph()
        graph.add_nodes_from(self.node_by_id)
        graph.add_edges_from(
            (binding.from_ref.node_uuid, binding.port_ref.node_uuid)
            for binding in self.bindings
            if isinstance(binding, EdgeBindingDef)
            and binding.from_ref.node_uuid in self.node_by_id
            and binding.port_ref.node_uuid in self.node_by_id
        )
        # An action acting on a node is upstream of it, as at runtime (`Context.node_graph`).
        graph.add_edges_from(
            (node.id, hook.node)
            for node in self.nodes
            if isinstance(node.spec.type_config, ActionConfig)
            for hook in node.spec.type_config.hooks
            if hook.node in self.node_by_id
        )
        return graph

    @cached_property
    def uncertain_node_ids(self) -> frozenset[UUID]:
        """
        Return the nodes whose output may be uncertain: those reading a metric declared uncertain, and all downstream.

        Worked out from declarations, without reading data, so that a Monte Carlo run knows
        before computing which nodes need sample columns. A node is listed even when the
        data points it reads have no distribution yet; see `docs/plans/monte-carlo-uncertainty.md` §7.
        Parameters that refer to an uncertain variable do not count yet: which nodes read a
        global parameter is known only once the runtime nodes subscribe to it. At run time,
        `Context.uncertain_parameters` and `Parameter.is_read_by` answer that.
        """
        import networkx as nx

        sources: set[UUID] = set()
        for binding in self.bindings:
            if not isinstance(binding, DatasetBindingDef) or binding.metric_uuid is None:
                continue
            node_id = binding.port_ref.node_uuid
            metric = self.metric_by_id.get(binding.metric_uuid)
            if node_id is not None and node_id in self.node_by_id and metric is not None and metric.uncertain:
                sources.add(node_id)
        reached = set(sources)
        for node_id in sources:
            reached |= nx.descendants(self.nx_graph, node_id)
        return frozenset(reached)

    @cached_property
    def topological_order(self) -> tuple[UUID, ...]:
        import networkx as nx

        if not nx.is_directed_acyclic_graph(self.nx_graph):
            raise ValueError('InstanceGraph contains a directed cycle')
        return tuple(nx.topological_sort(self.nx_graph))


def node_class_path(spec: NodeSpec) -> str:
    return type_config_class_path(spec.type_config)


def type_config_class_path(config: TypeConfig) -> str:
    if isinstance(config, (SimpleConfig, ActionConfig)):
        if config.node_class.startswith('nodes.'):
            return config.node_class
        prefix = 'nodes.actions' if isinstance(config, ActionConfig) else 'nodes'
        return f'{prefix}.{config.node_class}'
    if isinstance(config, FormulaConfig):
        return 'nodes.formula.FormulaNode'
    assert isinstance(config, PipelineConfig)
    return 'nodes.pipeline.compat.PipelineCompatibleNode'


def node_class_for_type_config(config: TypeConfig) -> type[Node]:
    """Import the runtime class a type config names, lazily like ``NodeMeta.node_class``."""
    return import_string(type_config_class_path(config))


def node_class_for_spec(spec: NodeSpec) -> type[Node]:
    """Import the runtime class a spec names, lazily like ``NodeMeta.node_class``."""
    return node_class_for_type_config(spec.type_config)


def normalize_paired_action_ports(spec: NodeSpec) -> NodeSpec:
    """Upgrade AdditiveAction port pairs at YAML/DB/snapshot adapter boundaries."""
    from nodes.actions.simple import AdditiveAction

    if not issubclass(node_class_for_spec(spec), AdditiveAction):
        return spec
    input_ports = pair_input_ports_to_outputs(spec.input_ports, spec.output_ports, role='input')
    return spec.model_copy(update={'input_ports': input_ports})


def _require_owned_datasets_bound_by_owner(snapshot: InstanceSnapshot) -> None:
    """Reject bindings of a node-owned dataset from any node but its owner."""
    owners = {dataset.id: node.uuid for node in snapshot.nodes for dataset in node.datasets}
    if not owners:
        return
    for binding in snapshot.dataset_bindings:
        source = binding.dataset_source
        assert source is not None
        owner = owners.get(source.dataset_uuid) if source.dataset_uuid is not None else None
        if owner is not None and owner != binding.node_id:
            raise ValueError(
                f'Binding {binding.uuid} on node {binding.node_id} reads dataset {source.dataset_uuid} owned by node {owner}'
            )


def mark_unpersisted_datasets_external(
    datasets: Iterable[DatasetMeta],
    persisted_ids: Collection[UUID],
) -> list[DatasetMeta]:
    """
    Mark the catalog entries that have no database row as external DVC sources.

    A YAML `datasets:` block yields entries whose UUIDs the parser invents, so a
    graph built from it would send the shape validator to look up rows that do not
    exist ("Dataset ... is unavailable for current shape validation"). The runtime
    reads such a dataset from DVC, so the graph must say so. `persisted_ids` are the
    UUIDs the database holds; an entry among them keeps its own flag.
    """
    return [
        dataset if dataset.id in persisted_ids else dataset.model_copy(update={'is_external_placeholder': True})
        for dataset in datasets
    ]


def complete_binding_dataset_catalog(
    snapshot: InstanceSnapshot,
    catalog: list[DatasetMeta],
    *,
    fallback: tuple[DatasetMeta, ...] = (),
) -> list[DatasetMeta]:
    """
    Give every dataset binding of a parsed snapshot a dataset and a metric to resolve to.

    A YAML snapshot names its datasets and metrics by identifier only. Its catalog is empty, or
    holds just the entries of a `datasets:` block, which carry no metrics. A dataset no entry
    covers is taken from `fallback` (the persisted mirror, where the caller has one), and
    otherwise invented as an external placeholder. A metric the dataset lacks is invented with
    the unit of the port that reads it. Invented UUIDs are deterministic and never written to
    the database. Returns a new list; `catalog` is not modified.
    """
    catalog = list(catalog)
    datasets_by_id = {dataset.id: dataset for dataset in catalog}
    datasets_by_identifier = {dataset.identifier: dataset for dataset in catalog if dataset.identifier is not None}
    fallback_by_id = {dataset.id: dataset for dataset in fallback}
    fallback_by_identifier = {dataset.identifier: dataset for dataset in fallback if dataset.identifier is not None}
    specs_by_node = {node.uuid: node.spec for node in snapshot.nodes if node.spec is not None}

    def remember(dataset: DatasetMeta) -> None:
        datasets_by_id[dataset.id] = dataset
        if dataset.identifier is not None:
            datasets_by_identifier[dataset.identifier] = dataset

    for binding in snapshot.dataset_bindings:
        source = binding.dataset_source
        assert source is not None
        dataset = datasets_by_id.get(source.dataset_uuid) if source.dataset_uuid is not None else None
        if dataset is None:
            dataset = datasets_by_identifier.get(source.dataset)
        if dataset is None:
            dataset = fallback_by_id.get(source.dataset_uuid) if source.dataset_uuid is not None else None
            if dataset is None:
                dataset = fallback_by_identifier.get(source.dataset)
            if dataset is None:
                dataset_uuid = source.dataset_uuid or uuid5(
                    NAMESPACE_URL,
                    f'kausal-paths:runtime-dataset:{snapshot.metadata.uuid}:{source.dataset}',
                )
                dataset = DatasetMeta(
                    id=dataset_uuid,
                    identifier=source.dataset,
                    schema_id=uuid5(NAMESPACE_URL, f'kausal-paths:runtime-dataset-schema:{dataset_uuid}'),
                    is_external_placeholder=True,
                )
            catalog.append(dataset)
            remember(dataset)

        metric = dataset.metric_by_id.get(source.metric_uuid) if source.metric_uuid is not None else None
        if metric is None:
            metric = next((item for item in dataset.metrics if item.identifier == source.metric), None)
        if metric is not None:
            continue
        metric_uuid = source.metric_uuid or uuid5(
            NAMESPACE_URL,
            f'kausal-paths:runtime-dataset-metric:{dataset.id}:{source.metric}',
        )
        unit = specs_by_node[binding.node_id].input_port_by_id[binding.port_id].unit
        updated = dataset.model_copy(
            update={
                'metrics': (
                    *dataset.metrics,
                    DatasetMetricMeta(id=metric_uuid, identifier=source.metric, unit=str(unit) if unit is not None else ''),
                )
            }
        )
        catalog[catalog.index(dataset)] = updated
        remember(updated)
    return catalog


def build_instance_graph(
    snapshot: InstanceSnapshot,
    *,
    legacy_dimensions: tuple[DimensionMeta, ...] = (),
    legacy_datasets: tuple[DatasetMeta, ...] = (),
) -> InstanceGraph:
    """Normalize one structural snapshot into the canonical UUID graph."""

    snapshot = snapshot.resolve()
    dimensions = tuple(snapshot.dimensions) or legacy_dimensions
    datasets = tuple(snapshot.all_datasets()) or legacy_datasets
    _require_owned_datasets_bound_by_owner(snapshot)
    datasets_by_id = {dataset.id: dataset for dataset in datasets}
    datasets_by_identifier = {dataset.identifier: dataset for dataset in datasets if dataset.identifier is not None}

    nodes: list[NodeMeta] = []
    node_identifiers: dict[UUID, str | None] = {}
    for node in snapshot.nodes:
        if node.spec is None:
            raise ValueError(f'Node {node.uuid} has no computation spec')
        node_spec = normalize_paired_action_ports(node.spec)
        nodes.append(
            NodeMeta(
                id=node.uuid,
                identifier=node.identifier,
                node_class_path=node_class_path(node_spec),
                spec=node_spec,
                name=node.name,
                short_name=node.short_name,
                short_description=node.short_description,
                description=node.description,
                goal=node.goal,
                color=node.color,
                order=node.order,
                is_visible=node.is_visible,
                template_revision_id=node.template_revision_id,
                indicator_node_id=node.indicator_node,
                copy_of_id=node.copy_of,
            )
        )
        node_identifiers[node.uuid] = node.identifier

    bindings: list[AnyPortBindingDef] = []

    from nodes.defs.transform_def import FlattenTransformation

    # v9 snapshots store positions assigned by ``ordered_binding_snapshots``
    # (the shared ordering authority the ``NodeInputPortBinding`` mirror also
    # uses); older snapshots get the same assignment computed on upgrade.
    edge_index = 0
    port_index = 0
    for item, position in snapshot.bindings_with_positions():
        ds_source = item.dataset_source
        if ds_source is not None:
            dataset = None
            if ds_source.dataset_uuid is not None:
                dataset = datasets_by_id.get(ds_source.dataset_uuid)
            if dataset is None:
                dataset = datasets_by_identifier.get(ds_source.dataset)
            if dataset is None:
                raise ValueError(f'Dataset binding {item.uuid} references unresolved dataset {ds_source.dataset!r}')

            metric = dataset.metric_by_id.get(ds_source.metric_uuid) if ds_source.metric_uuid is not None else None
            if metric is None:
                metric = next((m for m in dataset.metrics if m.identifier == ds_source.metric), None)
            if metric is None:
                raise ValueError(f'Dataset binding {item.uuid} references unresolved metric {ds_source.metric!r}')

            binding_id = item.uuid or uuid5(
                NAMESPACE_URL,
                f'kausal-paths:legacy-dataset-binding:{snapshot.metadata.uuid}:{item.node_id}:{item.port_id}'
                f':{ds_source.dataset}:{ds_source.metric}:{port_index}',
            )
            port_index += 1
            bindings.append(
                DatasetBindingDef(
                    id=binding_id,
                    port_ref=NodePortRef(
                        node_uuid=item.node_id,
                        node_id=node_identifiers.get(item.node_id) or str(item.node_id),
                        port_id=item.port_id,
                    ),
                    position=position,
                    tags=list(item.tags),
                    transformations=list(item.transformations),
                    dataset_uuid=dataset.id,
                    metric_uuid=metric.id,
                    dataset_is_external_placeholder=dataset.is_external_placeholder,
                    dataset_external_ref=dataset.external_ref,
                    external_dataset_id=dataset.identifier,
                    external_metric_id=metric.identifier,
                )
            )
            continue

        edge_source = item.node_source
        assert edge_source is not None
        binding_id = item.uuid or uuid5(
            NAMESPACE_URL,
            f'kausal-paths:legacy-edge:{snapshot.metadata.uuid}:{edge_source.node_id}:{edge_source.port_id}'
            f':{item.node_id}:{item.port_id}:{edge_index}',
        )
        edge_index += 1
        # Legacy bare `to_dimensions` declarations must be recovered here,
        # before the binding validator's modernization drops them.
        declared_dimensions = [t.dimension for t in item.transformations if isinstance(t, FlattenTransformation)]
        bindings.append(
            EdgeBindingDef(
                id=binding_id,
                declared_dimensions=declared_dimensions,
                port_ref=NodePortRef(
                    node_uuid=item.node_id,
                    node_id=node_identifiers.get(item.node_id) or str(item.node_id),
                    port_id=item.port_id,
                ),
                from_ref=NodePortRef(
                    node_uuid=edge_source.node_id,
                    node_id=node_identifiers.get(edge_source.node_id) or str(edge_source.node_id),
                    port_id=edge_source.port_id,
                ),
                position=position,
                tags=list(item.tags),
                transformations=list(item.transformations),
            )
        )

    return InstanceGraph(
        disconnected_inputs=tuple((item.node_uuid, item.port_uuid) for item in snapshot.binding_overrides if not item.bindings),
        instance_id=snapshot.metadata.uuid,
        copy_of_id=snapshot.copy_of,
        metadata=snapshot.metadata,
        spec=snapshot.spec,
        composition_errors=tuple(snapshot.composition_errors),
        nodes=tuple(nodes),
        bindings=tuple(bindings),
        dimensions=dimensions,
        datasets=datasets,
        pinned_revisions={pin.dataset_uuid: pin.revision_id for pin in snapshot.dataset_revisions},
    )
