"""
GraphQL for the conflict diagnosis: which of a person's premises a verdict turns on.

A person's position is their settings: the values and beliefs the model declares on its
parameters (`diagnosis_value_node`, `diagnosis_belief`), at the values the visitor has chosen.
See `nodes.diagnosis`.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Union  # pyright: ignore[reportDeprecated]

import strawberry as sb

from nodes.diagnosis import (
    Change,
    Diagnosis,
    DiagnosisError,
    InstanceVerdict,
    Premise,
    PremiseKind,
    PremiseValue,
    declared_roles,
    diagnose,
    premise_for,
    settings_runtime,
)
from nodes.node import Node
from params.base import Parameter
from params.storage import InstanceDataStorage

if TYPE_CHECKING:
    from nodes.context import Context
    from nodes.graphql.types.node import NodeInterface
    from params.schema import ParameterInterface


MAX_DIAGNOSIS_ORDER = 3
"""The largest set of premises tried together. The search grows with the power of it."""

sb.enum(PremiseKind, name='DiagnosisPremiseKind')


@sb.input(description='One category of a dimension.')
class DimensionCategoryInput:
    dimension: sb.ID
    category: sb.ID


@sb.type(name='PremiseValue', description='A parameter value: the field matching its type is set.')
class PremiseValueType:
    number_value: float | None = None
    bool_value: bool | None = None
    string_value: str | None = None

    @classmethod
    def of(cls, value: PremiseValue) -> PremiseValueType:
        # bool before float: a bool is also an int.
        if isinstance(value, bool):
            return cls(bool_value=value)
        if isinstance(value, str):
            return cls(string_value=value)
        return cls(number_value=float(value))


@sb.type(name='DiagnosisPremise', description="One premise of the person's position.")
class DiagnosisPremiseType:
    _parameter: sb.Private[Parameter]
    _value_node: sb.Private[Node | None]
    kind: PremiseKind
    dimension: sb.ID | None = sb.field(description='For a belief: the dimension whose category it names.')
    current: PremiseValueType = sb.field(description="The person's value.")

    @sb.field(graphql_type=Annotated['ParameterInterface', sb.lazy('params.schema')])
    def parameter(self) -> Parameter:
        return self._parameter

    @sb.field(
        graphql_type=Union[Annotated['NodeInterface', sb.lazy('nodes.graphql.types.node')], None],  # noqa: UP007  # pyright: ignore[reportDeprecated]
        description='For a value: the node that computes its verdict, positive where it accepts.',
    )
    def value_node(self) -> Node | None:
        return self._value_node


@sb.type(name='PremiseChange')
class PremiseChangeType:
    _parameter: sb.Private[Parameter]
    value: PremiseValueType = sb.field(description='The value it would take instead.')

    @sb.field(graphql_type=Annotated['ParameterInterface', sb.lazy('params.schema')])
    def parameter(self) -> Parameter:
        return self._parameter


@sb.type(name='CriticalPremiseSet', description='Changes that, made together, turn the verdict.')
class CriticalPremiseSetType:
    changes: list[PremiseChangeType]


@sb.type(name='VerdictDiagnosis')
class VerdictDiagnosisType:
    _rejected_by: sb.Private[list[Node]]
    accepted: bool = sb.field(description='Whether every value the person holds accepts the subject.')
    premises: list[DiagnosisPremiseType]
    critical_sets: list[CriticalPremiseSetType] = sb.field(
        description=(
            'The smallest sets of premise changes that turn the verdict, all of one size. '
            'Empty when no set up to `order` premises does: the verdict is robust to them.'
        ),
    )
    order: int = sb.field(description='The size of the critical sets, or the largest size tried when there are none.')
    evaluations: int

    @sb.field(
        graphql_type=list[Annotated['NodeInterface', sb.lazy('nodes.graphql.types.node')]],
        description='The value nodes that reject the subject, among the values the person holds.',
    )
    def rejected_by(self) -> list[Node]:
        return self._rejected_by


@dataclass
class VerdictDiagnosisRequest:
    subject: dict[str, str]
    year: int
    max_order: int
    parameter_ids: list[str] | None = None
    """Of the declared premises, only these; a page panel names its own parameters."""


def diagnose_position(context: Context, private: Context, request: VerdictDiagnosisRequest) -> VerdictDiagnosisType:
    """
    Diagnose the position `context` holds, evaluating on `private`.

    `context` is the runtime the visitor's settings are in, and is only read. `private` is a
    runtime no other field reads: each position is applied to it, starting from the settings of
    `context`, so whatever the position leaves out stays as the visitor set it.
    """
    if not 1 <= request.max_order <= MAX_DIAGNOSIS_ORDER:
        raise DiagnosisError(f'maxOrder must be between 1 and {MAX_DIAGNOSIS_ORDER}')
    roles = declared_roles(context)
    if request.parameter_ids is not None:
        # A parameter without a role, such as an action's switch in the same panel, is no premise.
        roles = {pid: role for pid, role in roles.items() if pid in request.parameter_ids}
    if not any(role.holds for role in roles.values()):
        raise DiagnosisError('The model declares no values to diagnose')
    params = {pid: context.get_parameter(pid) for pid in roles}
    premises = [premise_for(params[pid], role) for pid, role in roles.items()]

    storage = context.setting_storage
    base = storage.data if isinstance(storage, InstanceDataStorage) else None
    evaluate = InstanceVerdict(settings_runtime(private, base), premises, request.subject, request.year)
    diagnosis = diagnose(premises, evaluate, max_order=request.max_order)
    rejecting = evaluate.rejecting({p.key: p.current for p in premises})
    return _result(context, params, premises, diagnosis, rejecting)


def _result(
    context: Context,
    params: dict[str, Parameter],
    premises: list[Premise],
    diagnosis: Diagnosis,
    rejecting: list[str],
) -> VerdictDiagnosisType:
    def change(c: Change) -> PremiseChangeType:
        return PremiseChangeType(_parameter=params[c.premise.parameter_id], value=PremiseValueType.of(c.value))

    return VerdictDiagnosisType(
        _rejected_by=[context.get_node(node_id) for node_id in rejecting],
        accepted=diagnosis.verdict,
        premises=[
            DiagnosisPremiseType(
                _parameter=params[p.parameter_id],
                _value_node=context.get_node(p.holds) if p.holds is not None else None,
                kind=p.kind,
                dimension=sb.ID(p.selects) if p.selects is not None else None,
                current=PremiseValueType.of(p.current),
            )
            for p in premises
        ],
        critical_sets=[CriticalPremiseSetType(changes=[change(c) for c in changes]) for changes in diagnosis.critical],
        order=diagnosis.order,
        evaluations=diagnosis.evaluations,
    )
