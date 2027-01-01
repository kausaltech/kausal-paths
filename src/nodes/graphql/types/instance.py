import enum
from collections import Counter
from collections.abc import Iterable
from datetime import date, datetime
from functools import cached_property
from typing import TYPE_CHECKING, Annotated, Any, Protocol, Self, cast
from uuid import UUID

import strawberry as sb
from django.contrib.contenttypes.models import ContentType
from django.db.models import Prefetch
from django.http import HttpRequest
from django.utils import timezone
from graphql import GraphQLError
from strawberry import auto
from wagtail.blocks.stream_block import StreamValue

from grapple.types.streamfield import StreamFieldInterface

from kausal_common.datasets.models import Dataset, DatasetQuerySet, DatasetSchema, DatasetSchemaDimension, DataSource
from kausal_common.models.uuid import query_pk_or_uuid_or_identifier
from kausal_common.strawberry.grapple import grapple_field
from kausal_common.strawberry.permissions import SuperuserOnly
from kausal_common.strawberry.pydantic import StrawberryPydanticType
from kausal_common.users import user_or_none

from paths import gql
from paths.graphql_helpers import graphql_error_nodes
from paths.graphql_types import UnitType

from datasets.data_entry import DataEntryQuery
from datasets.graphql.types import DatasetSchemaType, DatasetType
from datasets.materialization import collect_instance_dataset_violations
from datasets.plausibility import collect_instance_dataset_plausibility_findings
from datasets.snapshot import metric_column_id
from frameworks.catalogue import dimension_scopes, schema_scopes
from frameworks.models import Framework, FrameworkConfig, OrganizationAccessGrant
from frameworks.mutations import OrganizationAccessGrantType
from frameworks.submission_schema import submissions_for
from nodes.defs.binding_def import DatasetBindingDef, EdgeBindingDef
from nodes.defs.instance_defs import InstanceFeatures, InstanceMetadata, InstanceModelSpec
from nodes.defs.transform_def import forecast_from_transformations
from nodes.diagnosis import DiagnosisError
from nodes.editor_access import EditorAccess, editor_access, granted_datasets
from nodes.goals import GoalActualValue, NodeGoalsEntry
from nodes.graph_layout import GraphLayout
from nodes.graphql.editor_guard import contributor_fields
from nodes.graphql.inputs import is_maybe_set
from nodes.graphql.types.change_history import InstanceChangeOperationType
from nodes.graphql.types.data_entry import DataEntryType
from nodes.graphql.types.diagnosis import (
    MAX_DIAGNOSIS_ORDER,
    DimensionCategoryInput,
    VerdictDiagnosisRequest,
    VerdictDiagnosisType,
    diagnose_position,
)
from nodes.graphql.types.dimension import DimensionType
from nodes.graphql.types.node import get_node_uuid_with_fallback
from nodes.graphql.types.shape import ShapeType
from nodes.instance import Instance
from nodes.instance_problems import collect_instance_problems
from nodes.instance_serialization import InstanceSnapshot, export_instance
from nodes.membership import seats_in_use, user_is_instance_admin
from nodes.models import (
    InstanceChangeOperation,
    InstanceConfig,
    InstanceInvitation,
    InstanceMemberAssignment,
    NodeInputPortBinding,
    NodeLayout,
    PreferredInstanceSource,
)
from nodes.node import Node
from nodes.node_layouts import InheritedNodeLayout, inherited_node_layouts
from nodes.normalization import Normalization
from nodes.quantities import get_registry as get_quantity_registry
from nodes.units import Unit
from nodes.value_validation import collect_instance_value_violations
from pages.models import ActionListPage
from params.overrides import InvalidModelOverrideError, ModelOverrides, ParameterOverride
from people.graphql import PersonGroupType, instance_person_groups
from people.models import PersonGroup
from users.models import User

from .constraints import ConstraintConflictType
from .graph import (
    ActionGroupType,
    DatasetMetricRefType,
    DatasetPortType,
    InstanceHostname,
    NodeEdgeType,
    NodePortRef,
    action_group_types,
    external_dataset_id_from_dataset,
)
from .layout import NodeLayoutType
from .node import QuantityKindType
from .problems import (
    DataEntryDefinitionProblemType,
    DatasetPlausibilityFindingType,
    DatasetValidationViolationType,
    InstanceProblemInterface,
    NodeValueValidationViolationType,
)
from .spec import InstanceSpecType, YearsDefType
from .uncertainty import MonteCarloType

if TYPE_CHECKING:
    from django.db.models import QuerySet

    from datasets.graphql.types import DataSourceType  # used in lazy strawberry annotation
    from frameworks.schema import FrameworkConfigType  # used in lazy strawberry annotation
    from frameworks.submission_schema import SubmissionType
    from nodes.actions.action import ActionNode, ImpactOverview
    from nodes.context import Context
    from nodes.graphql.action_hooks import ActionHookEdgeType, ActionHookTargetType  # used in lazy annotations
    from nodes.graphql.action_wizard import (  # used in lazy strawberry annotations
        ActionTargetType,
        DimensionCategoriesType,
        EffectSourceCandidates,
    )
    from nodes.graphql.types.impact import ImpactOverviewType  # used in lazy strawberry annotation
    from nodes.graphql.types.node import ActionNodeType, NodeInterface, NodeType
    from nodes.graphql.types.scenario import ScenarioType  # used in lazy strawberry annotation
    from nodes.instance_graph import InstanceGraph
    from nodes.scenario import Scenario
    from params import Parameter
    from params.schema import ParameterInterface  # used in lazy strawberry annotation
    from users.graphql.mutations import InstanceInvitationType  # used in lazy strawberry annotation
    from users.schema import UserType  # used in lazy strawberry annotation


@sb.experimental.pydantic.type(
    model=InstanceFeatures,
    all_fields=True,
    name='InstanceFeaturesType',
    description=InstanceFeatures.__doc__.strip() if InstanceFeatures.__doc__ else None,
)
class InstanceFeaturesType:
    pass


@sb.experimental.pydantic.type(model=GoalActualValue, name='InstanceYearlyGoalType')
class InstanceYearlyGoalType(StrawberryPydanticType[GoalActualValue]):
    year: auto
    goal: auto
    actual: auto
    is_interpolated: auto
    is_forecast: auto


class InstanceGoalDimensionProtocol(Protocol):
    dimension: str
    categories: list[str]
    groups: list[str]


@sb.type
class InstanceGoalDimension:
    dimension: str
    categories: list[str]
    groups: list[str]

    @sb.field(deprecation_reason='replaced with categories')
    @staticmethod
    def category(root: InstanceGoalDimensionProtocol) -> str:
        return root.categories[0]


@sb.type(description='One year of a goal as it was entered.')
class InstanceEnteredGoalValue:
    year: int
    value: float


@sb.type
class InstanceGoalEntry:
    id: sb.ID
    label: str | None
    disabled: bool
    disable_reason: str | None
    outcome_node: 'Node' = sb.field(graphql_type=Annotated['NodeType', sb.lazy('nodes.graphql.types.node')])
    dimensions: list[InstanceGoalDimension]
    default: bool

    _goal: sb.Private[NodeGoalsEntry]

    @sb.field(
        description=(
            "If set, the goal was entered as changes relative to the node's value in this year; "
            '`enteredValues` then holds shares, -0.65 for a reduction of 65 %.'
        )
    )
    def reference_year(self) -> int | None:
        return self._goal.reference_year

    @sb.field(description='The years and values as they were entered, before any conversion or interpolation.')
    def entered_values(self) -> list[InstanceEnteredGoalValue]:
        return [InstanceEnteredGoalValue(year=value.year, value=value.value) for value in self._goal.values]

    @sb.field
    def values(self) -> list[InstanceYearlyGoalType]:
        actual_values = self._goal.get_actual()
        return [InstanceYearlyGoalType.from_pydantic(x) for x in actual_values]

    @sb.field(graphql_type=UnitType)
    def unit(self) -> Unit:
        df = self._goal._get_values_df()
        return df.get_unit(self.outcome_node.get_default_output_metric().column_id)


def _dataset_binding_qs(ic: InstanceConfig) -> QuerySet[NodeInputPortBinding]:
    return (
        NodeInputPortBinding.objects
        .filter(instance=ic, dataset__isnull=False)
        .prefetch_related(
            Prefetch(
                'dataset',
                queryset=Dataset.objects
                .get_queryset()
                .with_schema_editability(Framework)
                .select_related('created_by', 'last_modified_by'),
            )
        )
        .select_related(
            'node',
            'metric',
        )
        .order_by('node_id', 'port_id', 'position')
    )


def _instance_editor_allowed(ic: InstanceConfig, info: gql.Info) -> bool:
    return ic.gql_action_allowed(info, 'change', raise_on_denied=False)


def _instance_admin_allowed(ic: InstanceConfig, info: gql.Info) -> bool:
    user = user_or_none(info.context.user)
    if user is None:
        return False
    return user_is_instance_admin(user, ic)


def _parse_uuid(value: str) -> UUID | None:
    try:
        return UUID(str(value))
    except ValueError:
        return None


def _node_is_publicly_visible(node: Node) -> bool:
    if node.source_snapshot is not None:
        return node.source_snapshot.is_visible
    nc = node.db_obj
    if nc is not None:
        return nc.is_visible
    return node.is_visible


sb.enum(
    EditorAccess,
    name='EditorAccess',
    description=(
        'How much of the model editor the user may use: FULL is the whole editor; DATASETS, for a dataset '
        'contributor, is the datasets granted to them and the read-only context their editor needs.'
    ),
)


@sb.enum(name='InstanceMemberRole')
class InstanceMemberRole(enum.Enum):
    SUPER_ADMIN = 'super_admin'
    ADMIN = 'admin'
    EDITOR = 'editor'
    REVIEWER = 'reviewer'
    VIEWER = 'viewer'


@sb.type(name='InstanceMember', description='A user with a role on this instance.')
class InstanceMemberType:
    user: User = sb.field(graphql_type=Annotated['UserType', sb.lazy('users.schema')])
    role: InstanceMemberRole
    is_owner: bool
    suspended_at: datetime | None = None
    retention_until: date | None = None


def _collect_instance_members(ic: InstanceConfig) -> list[InstanceMemberType]:
    pp = ic.permission_policy()
    role_priority: list[tuple[InstanceMemberRole, Any]] = [
        (InstanceMemberRole.SUPER_ADMIN, pp.super_admin_role.get_existing_instance_group(ic)),
        (InstanceMemberRole.ADMIN, pp.admin_role.get_existing_instance_group(ic)),
        (InstanceMemberRole.EDITOR, pp.editor_role.get_existing_instance_group(ic)),
        (InstanceMemberRole.REVIEWER, pp.reviewer_role.get_existing_instance_group(ic)),
        (InstanceMemberRole.VIEWER, pp.viewer_role.get_existing_instance_group(ic)),
    ]
    role_by_user_pk: dict[int, InstanceMemberRole] = {}
    for role, group in role_priority:
        if group is None:
            continue
        for user_pk in group.user_set.values_list('pk', flat=True):
            role_by_user_pk.setdefault(user_pk, role)

    owner_pk = ic.owned_by_id
    if owner_pk is not None:
        role_by_user_pk.setdefault(owner_pk, InstanceMemberRole.ADMIN)

    assignments = {assignment.user_id: assignment for assignment in InstanceMemberAssignment.objects.filter(instance_config=ic)}
    for user_pk, assignment in assignments.items():
        if user_pk not in role_by_user_pk or assignment.suspended_at is not None:
            role_by_user_pk[user_pk] = InstanceMemberRole(assignment.role)

    if not role_by_user_pk:
        return []
    users = User.objects.filter(pk__in=list(role_by_user_pk.keys()))
    return [
        InstanceMemberType(
            user=u,
            role=role_by_user_pk[u.pk],
            is_owner=(u.pk == owner_pk),
            suspended_at=assignments[u.pk].suspended_at if u.pk in assignments else None,
            retention_until=assignments[u.pk].retention_until if u.pk in assignments else None,
        )
        for u in users
    ]


@sb.type(name='QuantityKindUnitUsage')
class QuantityKindUnitUsageType:
    unit: Unit = sb.field(graphql_type=UnitType)
    count: int


@sb.type(name='InstanceQuantityKind')
class InstanceQuantityKindType:
    kind: QuantityKindType
    used_units: list[QuantityKindUnitUsageType]


def _collect_quantity_kind_unit_usage(instance: Instance) -> dict[str, list[QuantityKindUnitUsageType]]:
    counts_by_quantity: dict[str, Counter[str]] = {}
    units_by_key: dict[tuple[str, str], Unit] = {}
    for node in instance.context.nodes.values():
        for metric in node.output_metrics.values():
            quantity = metric.quantity
            unit_key = str(metric.unit)
            counts_by_quantity.setdefault(quantity, Counter())[unit_key] += 1
            units_by_key[(quantity, unit_key)] = metric.unit

    return {
        quantity: [
            QuantityKindUnitUsageType(
                unit=units_by_key[(quantity, unit_key)],
                count=count,
            )
            for unit_key, count in sorted(unit_counts.items(), key=lambda item: (-item[1], item[0]))
        ]
        for quantity, unit_counts in counts_by_quantity.items()
    }


# Open to dataset contributors: the publish state, their datasets, and the read-only
# context the dataset editor needs. Everything else needs the whole editor.
@contributor_fields(
    'access',
    'config_source',
    'is_locked',
    'live',
    'has_unpublished_changes',
    'draft_head_token',
    'first_published_at',
    'last_published_at',
    'datasets',
    'dataset',
    'data_sources',
    'dimensions',
    'quantity_kinds',
)
@sb.type(name='InstanceEditor')
class InstanceEditorFields:
    _config: sb.Private[InstanceConfig]
    editor_access: sb.Private[EditorAccess]
    _source: sb.Private[PreferredInstanceSource | None] = None

    @sb.field(description='How much of the model editor the user may use.')
    @staticmethod
    def access(root: 'InstanceEditorFields') -> EditorAccess:
        return root.editor_access

    @staticmethod
    def _contributor_datasets(root: InstanceEditorFields, info: gql.Info, qs: DatasetQuerySet) -> DatasetQuerySet:
        """Limit a contributor to the datasets granted to them; editors see what the policy lets them."""
        if root.editor_access is EditorAccess.FULL:
            return qs
        user = user_or_none(info.context.user)
        if user is None:
            return qs.none()
        return qs.filter(pk__in=granted_datasets(user, root._config).values('pk'))

    @sb.field
    @staticmethod
    def data_entry(root: 'InstanceEditorFields', info: gql.Info) -> DataEntryType:
        resources = info.context.instance_resources
        assert resources is not None
        config, source = resources.resolve_source(root._config, root._source)
        graph = info.context.require_instance_graph(config, source=source)
        if not isinstance(info.context.user, User):
            raise GraphQLError('Authentication required')
        editions = resources.require_dataset_editions(config, source)
        return DataEntryType(
            _query=DataEntryQuery(graph, info.context.user, published=editions.published, editions=editions),
            can_manage_years=root._config.gql_action_allowed(info, 'change', raise_on_denied=False)
            and source != PreferredInstanceSource.PUBLISHED,
        )

    @sb.field
    @staticmethod
    def config_source(root: 'InstanceEditorFields') -> str:
        return root._config.config_source

    @sb.field
    @staticmethod
    def is_locked(root: 'InstanceEditorFields') -> bool:
        return root._config.is_locked

    @sb.field
    @staticmethod
    def live(root: 'InstanceEditorFields') -> bool:
        return root._config.live

    @sb.field
    @staticmethod
    def has_unpublished_changes(root: 'InstanceEditorFields') -> bool:
        return root._config.has_unpublished_changes

    @sb.field(
        description=(
            'Optimistic-locking token for draft edits. Editing mutations must pass '
            'this value via `@instance(version: ...)` or `@context(input: { version: ... })`; '
            'mismatched tokens are rejected with a stale-version error. `null` if no '
            'edits have ever been recorded for this instance.'
        ),
    )
    @staticmethod
    def draft_head_token(root: 'InstanceEditorFields') -> UUID | None:
        return root._config.draft_head_token

    @sb.field
    @staticmethod
    def first_published_at(root: 'InstanceEditorFields') -> datetime | None:
        return root._config.first_published_at

    @sb.field
    @staticmethod
    def last_published_at(root: 'InstanceEditorFields') -> datetime | None:
        return root._config.last_published_at

    @sb.field(graphql_type=Annotated[InstanceSpecType | None, sb.lazy('nodes.graphql.types.spec')])
    @staticmethod
    def spec(root: 'InstanceEditorFields', info: gql.Info) -> InstanceModelSpec | None:
        if root._config.template_revision_id is None and root._source in (None, PreferredInstanceSource.DRAFT):
            return root._config.spec
        return info.context.require_instance_graph(root._config, source=root._source).spec

    @sb.field
    @staticmethod
    def composition_errors(root: 'InstanceEditorFields', info: gql.Info) -> list[str]:
        return list(info.context.require_instance_graph(root._config, source=root._source).composition_errors)

    @sb.field(graphql_type=list[ActionGroupType])
    @staticmethod
    def action_groups(root: 'InstanceEditorFields', info: gql.Info) -> list[ActionGroupType]:
        if root._config.template_revision_id is None and root._source in (None, PreferredInstanceSource.DRAFT):
            spec = root._config.spec
        else:
            spec = info.context.require_instance_graph(root._config, source=root._source).spec
        if spec is None:
            return []
        return action_group_types(list(spec.action_groups), config=root._config, source=root._source)

    @sb.field(graphql_type=list[NodeEdgeType])
    @staticmethod
    def edges(root: 'InstanceEditorFields', info: gql.Info) -> list[NodeEdgeType]:
        if root._config.template_revision_id is not None:
            return [
                NodeEdgeType.from_binding(b)
                for b in info.context.require_instance_graph(root._config, source=root._source).bindings
                if isinstance(b, EdgeBindingDef)
            ]
        edges = (
            root._config.input_bindings
            .filter(source_node__isnull=False)
            .select_related('node', 'source_node')
            .order_by('node_id', 'port_id', 'position')
        )
        return [NodeEdgeType.from_input_binding(edge) for edge in edges]

    @sb.field(
        graphql_type=list[ConstraintConflictType],
        description=(
            'All structural constraint conflicts in the selected graph, and the outputs whose dimensions '
            'can be neither inferred nor are declared. '
            'Resolved from instance metadata without hydrating the computation model; '
            'a draft with conflicts stays inspectable but cannot be published.'
        ),
    )
    @staticmethod
    def constraint_conflicts(root: 'InstanceEditorFields', info: gql.Info) -> list[ConstraintConflictType]:
        result = info.context.require_constraint_solve(root._config, source=root._source)
        return [ConstraintConflictType.from_conflict(conflict) for conflict in result.blocking]

    @sb.field(
        graphql_type=list[ConstraintConflictType],
        description=(
            'What the structural checks could not verify in the selected graph, such as a binding whose '
            'transformations cannot be projected onto the shape its port requires. Blocks nothing, '
            'but is not a pass either.'
        ),
    )
    @staticmethod
    def constraint_notices(root: 'InstanceEditorFields', info: gql.Info) -> list[ConstraintConflictType]:
        result = info.context.require_constraint_solve(root._config, source=root._source)
        return [ConstraintConflictType.from_conflict(notice) for notice in result.notices]

    @sb.field(
        description=(
            "The instance's category shapes, its own and those it inherits from its template, with inheritance resolved."
        ),
    )
    @staticmethod
    def shapes(root: 'InstanceEditorFields', info: gql.Info) -> list[ShapeType]:
        graph, editable = ShapeType.for_instance(info, root._config, root._source)
        return ShapeType.from_graph(graph, editable=editable)

    @sb.field(
        graphql_type=list[DatasetValidationViolationType],
        description=(
            'Current dataset validation-rule violations across the datasets bound to the graph. '
            'Enforcement determines whether publication or only submission is blocked; '
            'BLOCK_EDIT entries predate the rule that forbids them.'
        ),
    )
    @staticmethod
    def dataset_validation_violations(root: 'InstanceEditorFields') -> list[DatasetValidationViolationType]:
        return [
            DatasetValidationViolationType.from_violation(violation)
            for violation in collect_instance_dataset_violations(root._config)
        ]

    @sb.field(
        graphql_type=list[DatasetPlausibilityFindingType],
        description='Advisory findings in the currently bound datasets; these never block publication.',
    )
    @staticmethod
    def dataset_plausibility_findings(root: 'InstanceEditorFields') -> list[DatasetPlausibilityFindingType]:
        return [
            DatasetPlausibilityFindingType.from_finding(finding)
            for finding in collect_instance_dataset_plausibility_findings(root._config)
        ]

    @sb.field(
        graphql_type=list[InstanceProblemInterface],
        description=(
            'Everything standing between this draft and publication: structural '
            'constraint conflicts, data-entry definitions, dataset validation rules '
            'and delivered input-value contracts, as one list.'
        ),
    )
    @staticmethod
    def problems(root: 'InstanceEditorFields', info: gql.Info) -> list[InstanceProblemInterface]:
        result = info.context.require_constraint_solve(root._config, source=root._source)
        graph = info.context.require_instance_graph(root._config, source=root._source)
        values = []
        if not result.blocking and any(port.validation is not None for node in graph.nodes for port in node.spec.input_ports):
            instance = info.context.require_instance(root._config, source=root._source)
            values = collect_instance_value_violations(instance)
        problems = collect_instance_problems(root._config, graph=graph, constraints=result, value_violations=values)
        return [
            *[ConstraintConflictType.from_conflict(conflict) for conflict in problems.constraints],
            *[DatasetValidationViolationType.from_violation(violation) for violation in problems.datasets],
            *[NodeValueValidationViolationType.from_violation(violation) for violation in problems.values],
            *[DataEntryDefinitionProblemType.from_problem(problem) for problem in problems.data_entry],
        ]

    @sb.field(
        graphql_type=list[Annotated['InstanceChangeOperationType', sb.lazy('nodes.graphql.types.change_history')]],
        description=(
            'Audit trail of user-facing edits to this instance, newest first. '
            'Each operation bundles one or more row-level entries.'
        ),
    )
    @staticmethod
    def change_history(
        root: 'InstanceEditorFields',
        info: gql.Info,
        limit: int = 50,
        before: datetime | None = None,
    ) -> 'list[InstanceChangeOperationType]':
        if not root._config.gql_action_allowed(info, 'change', raise_on_denied=False):
            return []
        qs = (
            InstanceChangeOperation.objects
            .filter(instance_config=root._config)
            .select_related('instance_config', 'user', 'superseded_by')
            .order_by('-created_at')
        )
        if before is not None:
            qs = qs.filter(created_at__lt=before)
        return [InstanceChangeOperationType.from_model(op) for op in qs[:limit]]

    @sb.field(graphql_type=list[DatasetPortType])
    @staticmethod
    def dataset_ports(root: 'InstanceEditorFields', info: gql.Info) -> list[DatasetPortType]:
        resources = info.context.instance_resources
        assert resources is not None
        editions = resources.require_dataset_editions(root._config, root._source)
        if root._config.template_revision_id is not None:
            return [
                DatasetPortType.from_binding(b, editions=editions)
                for b in info.context.require_instance_graph(root._config, source=root._source).bindings
                if isinstance(b, DatasetBindingDef)
            ]
        dataset_ports = getattr(root._config, '_annotated_dataset_ports', None)
        if dataset_ports is None:
            dataset_ports = list(_dataset_binding_qs(root._config))
            root._config._annotated_dataset_ports = dataset_ports
        result = []
        for dp in dataset_ports:
            assert dp.dataset is not None
            assert dp.metric is not None
            port = DatasetPortType(
                id=sb.ID(str(dp.uuid)),
                uuid=dp.uuid,
                port_ref=NodePortRef(
                    node_uuid=dp.node.uuid,
                    node_id=sb.ID(str(dp.node.identifier)),
                    port_id=dp.port_id,
                ),
                metric=DatasetMetricRefType.from_model(dp.metric),
                external_dataset_id=external_dataset_id_from_dataset(dp.dataset),
                external_metric_id=metric_column_id(dp.metric),
                tags=list(dp.tags or []),
            )

            edition = editions.get(dp.dataset.uuid)
            if edition is not None:
                port._dataset = DatasetType.from_edition(
                    edition, forecast_from=forecast_from_transformations(dp.transformations or [])
                )
            port._dataset_uuid = dp.dataset.uuid
            port._transformations = list(dp.transformations or [])
            result.append(port)
        return result

    @sb.field(graphql_type=list[DatasetType])
    @staticmethod
    def datasets(root: 'InstanceEditorFields', info: gql.Info) -> list[DatasetType]:
        """All DB-backed datasets scoped to this instance, as the selected source reads them."""
        ic = root._config
        resources = info.context.instance_resources
        assert resources is not None
        editions = resources.require_dataset_editions(ic, root._source)
        qs = (
            Dataset.objects
            .get_queryset()
            .with_schema_editability(Framework)
            .for_instance_config(ic)
            .viewable_by(info.context.user)
            .select_related('schema', 'created_by', 'last_modified_by')
            .prefetch_related('schema__metrics__validation_rules', 'schema__dimensions__dimension__categories', 'schema__scopes')
        )
        qs = InstanceEditorFields._contributor_datasets(root, info, qs)
        return [DatasetType.from_edition(edition) for edition in editions.for_rows(qs)]

    @sb.field(graphql_type=list[DatasetSchemaType])
    @staticmethod
    def dataset_schemas(root: 'InstanceEditorFields') -> list[DatasetSchema]:
        return list(
            DatasetSchema.objects.filter(pk__in=schema_scopes(root._config).values('schema_id')).prefetch_related(
                'metrics__validation_rules',
                Prefetch(
                    'dimensions',
                    queryset=DatasetSchemaDimension.objects.select_related('dimension').prefetch_related('dimension__categories'),
                ),
            )
        )

    @sb.field(
        graphql_type=list[Annotated['ActionHookEdgeType', sb.lazy('nodes.graphql.action_hooks')]],
        description="Every action acting on a node's output port (hooks), with both ports resolved.",
    )
    @staticmethod
    def hooks(root: 'InstanceEditorFields', info: gql.Info) -> list[Any]:
        from nodes.graphql.action_hooks import action_hooks

        return list(action_hooks(info.context.require_instance_graph(root._config, source=root._source)))

    @sb.field(
        graphql_type=list[Annotated['ActionHookTargetType', sb.lazy('nodes.graphql.action_hooks')]],
        description=(
            "The output ports an action of this instance may act on through a hook: the instance's own nodes, "
            'and the nodes it inherits that the framework has opened to actions.'
        ),
    )
    @staticmethod
    def action_hook_targets(root: 'InstanceEditorFields', info: gql.Info) -> list[Any]:
        from nodes.graphql.action_hooks import action_hook_targets

        return list(action_hook_targets(info, root._config))

    @sb.field(
        graphql_type=list[Annotated['ActionTargetType', sb.lazy('nodes.graphql.action_wizard')]],
        description=(
            'For every node, whether the action wizard can create an action acting on it: the node must have '
            'one output port and an additive input, and belong to this instance.'
        ),
    )
    @staticmethod
    def action_targets(root: 'InstanceEditorFields', info: gql.Info) -> list[Any]:
        from nodes.graphql.action_wizard import action_targets

        return list(action_targets(info, root._config))

    @sb.field(
        graphql_type=list[Annotated['DimensionCategoriesType', sb.lazy('nodes.graphql.action_wizard')]],
        description=(
            "The categories, per dimension, that an action acting on the given node can change: those the node's "
            'output actually has.'
        ),
    )
    @staticmethod
    def action_target_categories(root: 'InstanceEditorFields', info: gql.Info, target_node_id: UUID) -> list[Any]:
        from nodes.graphql.action_wizard import action_target_categories

        return list(action_target_categories(info, root._config, target_node_id))

    @sb.field(
        graphql_type=Annotated['EffectSourceCandidates', sb.lazy('nodes.graphql.action_wizard')],
        description=(
            'The instance datasets and node output ports that could feed an action acting on the given node: '
            'those with its dimensions and a compatible unit, and no node downstream of it.'
        ),
    )
    @staticmethod
    def effect_source_candidates(root: 'InstanceEditorFields', info: gql.Info, target_node_id: UUID) -> Any:
        from nodes.graphql.action_wizard import effect_source_candidates

        return effect_source_candidates(info, root._config, target_node_id)

    @sb.field(graphql_type=DatasetType | None)
    @staticmethod
    def dataset(
        root: 'InstanceEditorFields', info: gql.Info, id: Annotated[sb.ID, sb.argument(description='Dataset pk/uuid/identifier)')]
    ) -> DatasetType | None:
        """
        One dataset this instance governs, by id, as the selected source reads it.

        Node-owned datasets are left out of the instance's lists, but found here, so
        that the dataset editor can open them (decision 10 of the node-owned datasets plan).
        """
        if not id.strip():
            return None
        ic = root._config
        qs = (
            Dataset.objects
            .get_queryset()
            .with_schema_editability(Framework)
            .governed_by_instance(ic)
            .viewable_by(info.context.user)
            .select_related('schema', 'created_by', 'last_modified_by')
            .prefetch_related('schema__metrics__validation_rules', 'schema__dimensions__dimension__categories', 'schema__scopes')
        )
        qs = InstanceEditorFields._contributor_datasets(root, info, qs.filter(query_pk_or_uuid_or_identifier(id)))
        try:
            ds = qs.get()
        except Dataset.DoesNotExist:
            return None
        resources = info.context.instance_resources
        assert resources is not None
        edition = resources.require_dataset_editions(ic, root._source).for_row(ds)
        return DatasetType.from_edition(edition) if edition is not None else None

    @sb.field(
        graphql_type=list[Annotated['DataSourceType', sb.lazy('datasets.graphql.types')]],
        description='The library of DataSources scoped to this instance.',
    )
    @staticmethod
    def data_sources(root: 'InstanceEditorFields') -> list[Any]:
        ic = root._config
        ct = ContentType.objects.get_for_model(type(ic))
        return list(
            DataSource.objects
            .filter(scope_content_type=ct, scope_id=ic.pk)
            .select_related('created_by', 'last_modified_by')
            .order_by('name'),
        )

    @sb.field(graphql_type=list[DimensionType])
    @staticmethod
    def dimensions(root: 'InstanceEditorFields') -> list[DimensionType]:
        """All dimensions scoped to this model instance."""
        ic = root._config
        scopes = dimension_scopes(ic).select_related('dimension').prefetch_related('dimension__categories').order_by('order')
        return [DimensionType.from_scope(scope) for scope in scopes]

    @sb.field(
        graphql_type=list[InstanceQuantityKindType],
        description='All registered quantity kinds, with units already used in this instance ordered by frequency.',
    )
    @staticmethod
    def quantity_kinds(root: 'InstanceEditorFields', info: gql.Info) -> list[InstanceQuantityKindType]:
        instance = info.context.require_instance(root._config, source=root._source)
        units_by_quantity = _collect_quantity_kind_unit_usage(instance)
        return [
            InstanceQuantityKindType(
                kind=QuantityKindType.from_kind(kind),
                used_units=units_by_quantity.get(kind.id, []),
            )
            for kind in get_quantity_registry()
        ]

    @sb.field
    @staticmethod
    def graph_layout(root: 'InstanceEditorFields', info: gql.Info) -> GraphLayout:
        instance = info.context.require_instance(root._config, source=root._source)
        classifier = instance.context.node_graph_classifier
        return GraphLayout(
            thresholds=classifier.thresholds,
            core_node_ids=[sb.ID(node_id) for node_id in classifier.core_nodes],
            ghostable_context_source_ids=[sb.ID(node_id) for node_id in classifier.ghostable_context_sources],
            hub_ids=[sb.ID(node_id) for node_id in classifier.hubs],
            action_ids=[sb.ID(node_id) for node_id in classifier.actions],
            outcome_ids=[sb.ID(node_id) for node_id in classifier.outcomes],
            main_graph_node_ids=[sb.ID(node_id) for node_id in classifier.main_graph_node_ids],
        )

    @sb.field
    @staticmethod
    def node_layouts(root: 'InstanceEditorFields', info: gql.Info) -> list[NodeLayoutType]:
        layouts: list[NodeLayout | InheritedNodeLayout] = list(
            NodeLayout.objects
            .filter(node__instance=root._config)
            .select_related('node', 'created_by', 'last_modified_by')
            .order_by('node__identifier')
        )
        if any(settings.layout is not None for settings in root._config.node_settings):
            resources = info.context.instance_resources
            assert resources is not None
            config, source = resources.resolve_source(root._config, root._source)
            graph = info.context.require_instance_graph(config, source=source)
            layouts.extend(inherited_node_layouts(root._config, graph))
        return cast('list[NodeLayoutType]', layouts)


@sb.type
class NormalizationType:
    @sb.field
    @staticmethod
    def id(root: Normalization) -> sb.ID:
        return sb.ID(root.normalizer_node.id)

    @sb.field
    @staticmethod
    def label(root: Normalization) -> str:
        return str(root.normalizer_node.name)

    @sb.field(graphql_type=Annotated['NodeType', sb.lazy('nodes.graphql.types.node')])
    @staticmethod
    def normalizer(root: Normalization) -> Node:
        return root.normalizer_node

    @sb.field
    @staticmethod
    def is_active(root: Normalization) -> bool:
        return root.context.active_normalization == root


def find_node(context: Context, id: str) -> Node | None:
    """Look a node up by identifier, or by its database id for older clients."""
    if id.isnumeric():
        for node in context.nodes.values():
            if node.database_id is not None and node.database_id == int(id):
                return node
        return None
    return context.nodes.get(id)


def find_action(context: Context, id: str) -> ActionNode | None:
    try:
        return context.get_action(id)
    except KeyError, TypeError:
        return None


def list_actions(context: Context, *, only_root: bool) -> list[ActionNode]:
    actions = context.get_actions()
    if only_root:
        return [act for act in actions if act.parent_action is None]
    return actions


def find_impact_overview(context: Context, id: str) -> ImpactOverview | None:
    return next((io for io in context.impact_overviews if io.spec.id == id), None)


@sb.type(name='InstanceModel')
class InstanceModelType:
    _instance: sb.Private[Instance]
    _config: sb.Private[InstanceConfig]
    _source: sb.Private[PreferredInstanceSource | None] = None
    _editor_nodes_prepared: sb.Private[bool] = False

    def _prepare_editor_nodes(self) -> None:
        if self._editor_nodes_prepared:
            return

        node_configs = self._config.nodes_for_serialization
        dataset_ports = getattr(self._config, '_annotated_dataset_ports', None)
        if dataset_ports is None:
            dataset_ports = list(_dataset_binding_qs(self._config))
            self._config._annotated_dataset_ports = dataset_ports
        node_config_by_identifier = {nc.identifier: nc for nc in node_configs}
        for node_id, node in self._instance.context.nodes.items():
            nc = node_config_by_identifier.get(node_id)
            if nc is not None:
                node.db_obj = nc
        self._editor_nodes_prepared = True

    def _nodes_by_uuid(self) -> dict[UUID, Node]:

        # The UUID of a runtime node comes from its NodeConfig row when there is
        # one; attach the rows first so a UUID lookup never falls back to the
        # derived identity for a node that has a real one.
        self._prepare_editor_nodes()
        return {get_node_uuid_with_fallback(node): node for node in self._instance.context.nodes.values()}

    @sb.field(
        description=(
            "Diagnose the person's position in this runtime: whether every value they hold accepts "
            'the subject, and the smallest sets of their values, beliefs and settings that would turn '
            'that verdict if changed. The position is the parameters the model declares as values '
            "and beliefs, at the values in this runtime (the visitor's, or those `model(...)` was given). "
            'Nothing is stored.'
        ),
    )
    def verdict_diagnosis(
        self,
        info: gql.Info,
        subject: Annotated[
            list[DimensionCategoryInput] | None,
            sb.argument(description='What is judged, as categories of dimensions; fixed during the search.'),
        ] = None,
        year: Annotated[int | None, sb.argument(description='Year of the verdict; default the target year.')] = None,
        max_order: Annotated[
            int,
            sb.argument(description=f'Largest set of premises to try together, 1 to {MAX_DIAGNOSIS_ORDER}.'),
        ] = 2,
        parameters: Annotated[
            list[sb.ID] | None,
            sb.argument(
                description=(
                    'Of the parameters the model declares as values, beliefs and settings, only these; '
                    'a page panel names its own. Others are no premises. Omit for all of them.'
                ),
            ),
        ] = None,
    ) -> VerdictDiagnosisType:
        context = self._instance.context
        chosen: dict[str, str] = {}
        for item in subject or ():
            if str(item.dimension) in chosen:
                raise GraphQLError(f'The subject names {item.dimension} twice', graphql_error_nodes(info))
            chosen[str(item.dimension)] = str(item.category)
        request = VerdictDiagnosisRequest(
            subject=chosen,
            year=year or context.target_year,
            max_order=max_order,
            parameter_ids=[str(pid) for pid in parameters] if parameters is not None else None,
        )
        private = info.context.require_instance(self._config, source=self._source, purpose='verdict_diagnosis')
        try:
            return diagnose_position(context, private.context, request)
        except DiagnosisError as e:
            raise GraphQLError(str(e), graphql_error_nodes(info)) from e

    @sb.field
    def goals(self, id: sb.ID | None = None) -> list[InstanceGoalEntry]:
        ret = []
        for goal in self._instance.get_goals():
            node = goal.get_node()
            goal_id = goal.get_id()
            if id is not None and goal_id != id:
                continue

            dims = []
            for dim_id, path in goal.dimensions.items():
                dims.append(
                    InstanceGoalDimension(
                        dimension=dim_id,
                        categories=path.categories,
                        groups=path.groups,
                    )
                )

            out = InstanceGoalEntry(
                id=sb.ID(goal_id),
                label=str(goal.label) if goal.label else str(node.name),
                outcome_node=node,
                dimensions=dims,
                default=goal.default,
                disabled=goal.disabled,
                disable_reason=str(goal.disable_reason),
                _goal=goal,
            )
            out._goal = goal
            ret.append(out)
        return ret

    @sb.field(
        graphql_type=list[Annotated['NodeInterface', sb.lazy('nodes.graphql.types.node')]],
        description='Nodes of the model. `id` accepts node identifiers and node UUIDs interchangeably.',
    )
    def nodes(self, info: gql.Info, id: list[sb.ID] | None = None) -> list[Node]:
        can_edit = _instance_editor_allowed(self._config, info)
        if can_edit:
            self._prepare_editor_nodes()
        if id is not None:
            nodes: list[Node] = []
            nodes_by_uuid = self._nodes_by_uuid() if any(_parse_uuid(obj_id) for obj_id in id) else {}
            for obj_id in id:
                node = self._instance.context.nodes.get(obj_id)
                if node is None:
                    requested_uuid = _parse_uuid(obj_id)
                    node = nodes_by_uuid.get(requested_uuid) if requested_uuid is not None else None
                if node is None:
                    continue
                if not can_edit and not _node_is_publicly_visible(node):
                    continue
                nodes.append(node)
            return nodes
        node_seq: Iterable[Node] = self._instance.context.nodes.values()
        if not can_edit:
            node_seq = filter(_node_is_publicly_visible, node_seq)
        return sorted(node_seq, key=lambda node: (node.order is None, node.order or 0, node.id))

    # The model's state as this runtime has it. Under `model(...)` with overrides
    # these say what the overrides did: the scenario they activated, the parameter
    # values they set and the normalization they chose.

    @property
    def context(self) -> Context:
        return self._instance.context

    @sb.field(
        graphql_type=Annotated['NodeInterface', sb.lazy('nodes.graphql.types.node')] | None,
        description='One node of the model, by identifier or UUID.',
    )
    def node(self, info: gql.Info, id: sb.ID) -> Node | None:
        nodes = self.nodes(info, [id])
        return nodes[0] if nodes else None

    @sb.field(graphql_type=Annotated['ActionNodeType', sb.lazy('nodes.graphql.types.node')] | None)
    def action(self, id: sb.ID) -> 'ActionNode | None':
        return find_action(self.context, str(id))

    @sb.field(graphql_type=list[Annotated['ActionNodeType', sb.lazy('nodes.graphql.types.node')]])
    def actions(self, only_root: bool = False) -> list['ActionNode']:
        return list_actions(self.context, only_root=only_root)

    @sb.field(graphql_type=list[Annotated['ScenarioType', sb.lazy('nodes.graphql.types.scenario')]])
    def scenarios(self) -> list['Scenario']:
        return list(self.context.scenarios.values())

    @sb.field(graphql_type=Annotated['ScenarioType', sb.lazy('nodes.graphql.types.scenario')])
    def active_scenario(self) -> 'Scenario':
        return self.context.active_scenario

    @sb.field(graphql_type=list[NormalizationType])
    def available_normalizations(self) -> list[Normalization]:
        return list(self.context.normalizations.values())

    @sb.field(graphql_type=NormalizationType | None)
    def active_normalization(self) -> Normalization | None:
        return self.context.active_normalization

    @sb.field(graphql_type=list[Annotated['ParameterInterface', sb.lazy('params.schema')]])
    def parameters(self) -> list['Parameter[Any, Any]']:
        return [param for param in self.context.global_parameters.values() if param.is_visible]

    @sb.field(graphql_type=list[Annotated['ImpactOverviewType', sb.lazy('nodes.graphql.types.impact')]])
    def impact_overviews(self) -> list['ImpactOverview']:
        return self.context.impact_overviews


@sb.input(description='A value for one parameter, in the field that matches its type.')
class ParameterValueInput:
    id: sb.ID
    number_value: float | None = None
    bool_value: bool | None = None
    string_value: str | None = None


@sb.type
class InstanceType:
    _config: sb.Private[InstanceConfig]
    _snapshot: sb.Private[InstanceSnapshot | None] = None
    _source: sb.Private[PreferredInstanceSource | None] = None

    id: sb.ID
    uuid: UUID
    name: str
    default_language: str
    supported_languages: list[str]
    base_path: str
    identifier: str
    is_locked: bool

    @classmethod
    def from_model(
        cls,
        ic: InstanceConfig,
        snapshot: InstanceSnapshot | None = None,
        source: PreferredInstanceSource | None = None,
    ) -> Self:
        if snapshot is not None:
            metadata = snapshot.metadata
            return cls(
                _config=ic,
                _snapshot=snapshot,
                _source=source,
                id=sb.ID(metadata.identifier),
                uuid=metadata.uuid,
                name=str(metadata.name),
                default_language=metadata.primary_language,
                supported_languages=[metadata.primary_language, *metadata.other_languages],
                base_path='',
                identifier=metadata.identifier,
                is_locked=ic.is_locked,
            )

        return cls(
            _config=ic,
            _snapshot=None,
            _source=source,
            id=sb.ID(ic.identifier),
            uuid=ic.uuid,
            name=getattr(ic, 'name_i18n', None) or ic.name,
            default_language=ic.default_language,
            supported_languages=ic.supported_languages,
            base_path='',
            identifier=ic.identifier,
            is_locked=ic.is_locked,
        )

    @sb.field(
        graphql_type=list[Annotated['SubmissionType', sb.lazy('frameworks.submission_schema')]],
        description=(
            'Submitted balances of this instance, newest period first. Open (draft or in-review) submissions '
            'are included only for users who may edit the instance.'
        ),
    )
    def submissions(self, info: gql.Info) -> list[Any]:
        return submissions_for(self._config, info)

    @cached_property
    def spec(self) -> InstanceModelSpec:
        if self._snapshot is not None:
            return self._snapshot.spec
        spec = self._config.ensure_spec()
        if self._config.config_source == 'yaml' and self._config.has_framework_config():
            return self._config.framework_config.apply_spec_overrides(spec)
        return spec

    def snapshot(self, info: gql.Info) -> InstanceSnapshot:
        return self._snapshot or info.context.require_instance_snapshot(self._config, source=self._source)

    def fallback_metadata(self, info: gql.Info) -> InstanceMetadata | None:
        if self._snapshot is not None:
            return self._snapshot.metadata
        if self._config.config_source == 'database':
            # A DB draft snapshot cannot add information to these live-row
            # fields and is expensive to build merely to confirm an empty value.
            return None
        # YAML-backed rows can have blank legacy metadata columns even though
        # the YAML defines the value. Remove this fallback when YAML-sourced
        # instance support finally goes the way of the dodo.
        return self.snapshot(info).metadata

    def graph(self, info: gql.Info) -> InstanceGraph:
        return info.context.require_instance_graph(self._config, source=self._source)

    def instance(self, info: gql.Info) -> Instance:
        return info.context.require_instance(self._config, source=self._source)

    @sb.field(
        graphql_type=sb.scalars.JSON,
        permission_classes=[SuperuserOnly],
        description=(
            'Self-contained export of the instance as an InstanceExport document: model snapshot, '
            'dataset bodies and page tree, with provenance (exportedAt, exportedFrom, draftHeadToken). '
            'Loadable with InstanceExport.from_serialized_data. Superusers only.'
        ),
    )
    def export(self, info: gql.Info) -> dict[str, Any]:
        request = info.context.request
        origin = request.build_absolute_uri('/') if isinstance(request, HttpRequest) else None
        try:
            export = export_instance(self._config, exported_from=origin)
        except (ValueError, FileNotFoundError) as e:
            raise GraphQLError(str(e)) from e
        return export.model_dump(mode='json')

    @sb.field(description='Display title for the instance.')
    def site_title(self) -> str:
        instance_name = self.name
        ic = self._config
        if not ic.has_framework_config():
            return instance_name

        fw = ic.cache.object_cache.for_framework_id(ic.framework_config.framework_id)
        assert fw is not None
        if ic.pk == fw.root_instance_id:
            return instance_name
        return f'{fw.name}: {instance_name}'

    @sb.field
    def owner(self, info: gql.Info) -> str | None:
        if self._snapshot is not None:
            owner = self._snapshot.metadata.owner
            return str(owner) if owner is not None else None
        owner = self._config.owner_i18n or self._config.owner
        if owner:
            return owner
        metadata = self.fallback_metadata(info)
        return str(metadata.owner) if metadata is not None and metadata.owner is not None else None

    @sb.field
    def lead_title(self, info: gql.Info) -> str:
        if self._snapshot is not None:
            lead_title = self._snapshot.metadata.lead_title
            return str(lead_title) if lead_title is not None else ''
        lead_title = self._config.lead_title_i18n
        if lead_title:
            return lead_title
        metadata = self.fallback_metadata(info)
        return str(metadata.lead_title) if metadata is not None and metadata.lead_title is not None else ''

    @sb.field
    def lead_paragraph(self, info: gql.Info) -> str | None:
        if self._snapshot is not None:
            lead_paragraph = self._snapshot.metadata.lead_paragraph
            return str(lead_paragraph) if lead_paragraph is not None else None
        lead_paragraph = self._config.lead_paragraph_i18n
        if lead_paragraph:
            return lead_paragraph
        metadata = self.fallback_metadata(info)
        return str(metadata.lead_paragraph) if metadata is not None and metadata.lead_paragraph is not None else None

    @sb.field
    def years(self) -> YearsDefType:
        return cast('YearsDefType', self.spec.years)

    @sb.field
    def target_year(self) -> int | None:
        return self.spec.years.target

    @sb.field
    def model_end_year(self) -> int:
        years = self.spec.years
        return years.model_end or years.target or timezone.now().year

    @sb.field
    def reference_year(self) -> int | None:
        return self.spec.years.reference

    @sb.field
    def minimum_historical_year(self) -> int:
        years = self.spec.years
        return years.min_historical or years.reference or timezone.now().year

    @sb.field
    def maximum_historical_year(self) -> int | None:
        return self.spec.years.max_historical

    @sb.field
    def theme_identifier(self) -> str | None:
        if self._snapshot is not None:
            return self._snapshot.spec.theme_identifier or 'default'
        return self._config.theme_identifier

    @sb.field
    def action_groups(self) -> list[ActionGroupType]:
        return action_group_types(list(self.spec.action_groups), config=self._config, source=self._source)

    @sb.field
    def features(self) -> InstanceFeaturesType:
        return cast('InstanceFeaturesType', self.spec.features)

    @sb.field(description='Monte Carlo settings, or null when the instance has no Monte Carlo (its sample size is 0).')
    def monte_carlo(self) -> MonteCarloType | None:
        size = self.spec.sample_size
        return MonteCarloType(sample_size=size) if size > 0 else None

    @sb.field(
        graphql_type=InstanceModelType,
        description=(
            'Runtime computation model for fields that require hydrating the calculation graph. '
            "With arguments, a runtime of its own for this field only: it starts from the visitor's "
            'settings, applies the arguments and stores nothing. Parameters are applied the way '
            '`setParameter` applies them, so `activeScenario` is the custom scenario whenever one '
            'is given. Fields below it compute against that runtime; aliases put several side by side.'
        ),
    )
    def model(
        self,
        info: gql.Info,
        scenario: Annotated[
            sb.ID | None,
            sb.argument(description='Scenario to activate. Parameters given as well are applied on top of it.'),
        ] = None,
        parameters: Annotated[
            list[ParameterValueInput] | None,
            sb.argument(description='Values for customizable parameters.'),
        ] = None,
        normalizer: Annotated[
            sb.Maybe[sb.ID | None],
            sb.argument(description='Normalization to activate, or null for none. Omit to keep the active one.'),
        ] = None,
    ) -> InstanceModelType:
        try:
            overrides = ModelOverrides(
                scenario=str(scenario) if scenario is not None else None,
                parameters=tuple(
                    ParameterOverride(
                        id=str(value.id),
                        number_value=value.number_value,
                        bool_value=value.bool_value,
                        string_value=value.string_value,
                    )
                    for value in parameters or ()
                ),
                normalizer=str(normalizer.value) if is_maybe_set(normalizer) and normalizer.value is not None else None,
                override_normalizer=is_maybe_set(normalizer),
            )
            instance = info.context.require_instance(
                self._config,
                source=self._source,
                overrides=None if overrides.is_empty else overrides,
            )
        except InvalidModelOverrideError as e:
            raise GraphQLError(str(e), graphql_error_nodes(info)) from e
        return InstanceModelType(_instance=instance, _config=self._config, _source=self._source)

    @sb.field(graphql_type=InstanceHostname | None)
    def hostname(self, hostname: str) -> InstanceHostname | None:
        hn = self._config.hostnames.filter(hostname__iexact=hostname).first()
        if not hn:
            return None
        return InstanceHostname(hostname=hn.hostname, base_path=hn.base_path)

    @sb.field(
        graphql_type=UUID | None,
        description='UUID of the instance this one was copied from, if any.',
    )
    def copy_of(self) -> UUID | None:
        if self._snapshot is not None:
            return self._snapshot.copy_of

        if self._config.copy_of_id is None:
            return None
        return InstanceConfig.objects.filter(pk=self._config.copy_of_id).values_list('uuid', flat=True).first()

    @sb.field(graphql_type=Annotated['FrameworkConfigType', sb.lazy('frameworks.schema')] | None)  # pyright: ignore[reportOperatorIssue]
    def framework_config(self, info: gql.Info) -> FrameworkConfig | None:
        return self._config.cache.framework_config

    @sb.field(
        description=(
            'Whether the viewer administers this instance: a superuser, the owner or an admin. '
            'The admin-only fields (users, personGroups, invitations) answer empty to everyone else.'
        )
    )
    def viewer_is_admin(self, info: gql.Info) -> bool:
        return _instance_admin_allowed(self._config, info)

    @sb.field(
        description=(
            'Members of this instance, including suspended ones (their suspendedAt is set). Only visible to instance admins.'
        )
    )
    def users(self, info: gql.Info) -> list[InstanceMemberType]:
        if not _instance_admin_allowed(self._config, info):
            return []
        return _collect_instance_members(self._config)

    @sb.field(
        graphql_type=list[PersonGroupType],
        description='Person groups of this instance, which hold roles on its datasets. Only visible to instance admins.',
    )
    def person_groups(self, info: gql.Info) -> list[PersonGroup]:
        user = user_or_none(info.context.user)
        if user is None:
            return []
        return instance_person_groups(user, self._config)

    @sb.field(
        graphql_type=list[Annotated['OrganizationAccessGrantType', sb.lazy('frameworks.mutations')]],
        description='Regional organization grants that cover this municipality. These are separate from municipal seats.',
    )
    def inherited_organization_grants(self, info: gql.Info) -> list['OrganizationAccessGrantType']:
        if not _instance_admin_allowed(self._config, info) or not self._config.has_framework_config():
            return []
        framework = self._config.framework_config.framework
        organization = self._config.organization
        ancestor_ids = [organization.pk, *organization.get_ancestors().values_list('pk', flat=True)]
        grants = OrganizationAccessGrant.objects.filter(framework=framework, organization_id__in=ancestor_ids).select_related(
            'organization', 'user'
        )
        return [OrganizationAccessGrantType.from_model(grant) for grant in grants]

    @sb.field(description='Maximum municipal accounts and pending invitations for this instance, if limited.')
    def member_seat_limit(self, info: gql.Info) -> int | None:
        if not _instance_admin_allowed(self._config, info) or not self._config.has_framework_config():
            return None
        return self._config.framework_config.framework.max_user_accounts_per_instance

    @sb.field(description='Active municipal accounts plus pending invitations; operators are excluded.')
    def member_seats_in_use(self, info: gql.Info) -> int | None:
        if not _instance_admin_allowed(self._config, info):
            return None

        return seats_in_use(self._config)

    @sb.field(
        graphql_type=list[Annotated['InstanceInvitationType', sb.lazy('users.graphql.mutations')]],
        description='Active (not accepted, not expired, not revoked) invitations for this instance.',
    )
    def invitations(self, info: gql.Info) -> list['InstanceInvitation']:
        if not _instance_admin_allowed(self._config, info):
            return []
        return list(
            InstanceInvitation.objects.filter(
                instance_config=self._config,
                accepted_at__isnull=True,
                expires_at__gt=timezone.now(),
            )
        )

    @sb.field
    def editor(self, info: gql.Info) -> InstanceEditorFields | None:
        access = editor_access(user_or_none(info.context.user), self._config)
        if access is None:
            return None
        return InstanceEditorFields(_config=self._config, editor_access=access, _source=self._source)

    @sb.field(deprecation_reason='Use model.goals instead.')
    def goals(self, info: gql.Info, id: sb.ID | None = None) -> list[InstanceGoalEntry]:
        return self.model(info).goals(id)

    @grapple_field
    def action_list_page(self) -> ActionListPage | None:
        return self._config.action_list_page

    @sb.field(graphql_type=list[StreamFieldInterface] | None)
    def intro_content(self) -> StreamValue:
        return self._config.site_content.intro_content

    @sb.field(
        graphql_type=list[Annotated['NodeInterface', sb.lazy('nodes.graphql.types.node')]],
        deprecation_reason='Use model.nodes instead.',
    )
    def nodes(self, info: gql.Info, id: list[sb.ID] | None = None) -> list[Node]:
        return self.model(info).nodes(info, id)


@sb.type
class InstanceBasicConfiguration:
    default_language: str
    supported_languages: list[str]

    @sb.field
    @staticmethod
    def identifier(root: InstanceConfig) -> str:
        return root.identifier

    @sb.field
    @staticmethod
    def is_protected(root: InstanceConfig) -> bool:
        return root.requires_sign_in

    @sb.field
    @staticmethod
    def requires_authentication(root: InstanceConfig) -> bool:
        return root.ensure_spec().features.requires_authentication

    @sb.field
    @staticmethod
    def theme_identifier(root: InstanceConfig) -> str:
        spec = root.ensure_spec()
        return spec.theme_identifier or 'default'

    @sb.field
    @staticmethod
    def hostname(root: InstanceConfig) -> InstanceHostname:
        gql_context = root.graphql_context
        if gql_context is None or gql_context.matched_hostname is None:
            hostname = gql_context.requested_hostname if gql_context is not None else ''
            return InstanceHostname(hostname=hostname, base_path='')
        return InstanceHostname(
            hostname=gql_context.matched_hostname.hostname,
            base_path=gql_context.matched_hostname.base_path,
        )
