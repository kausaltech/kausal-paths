"""
Which premises a verdict turns on.

A verdict says whether a person can accept a subject, such as an action or one package of an
action. Every premise is a customizable parameter, so that a person's whole position is what a
visitor sets in the custom scenario. A parameter plays one of three roles:

* a **value**: a yes/no parameter saying whether the person holds the value computed by a
  verdict node (`holds`); the node's output is positive where the value accepts;
* a **belief**: a category parameter saying which category of a hypothesis dimension the person
  believes (`selects`). The model may use the parameter itself, with `select_category`, or keep
  the dimension in the value nodes and leave the selection to the verdict; both work;
* a plain **parameter**, such as an action's setting.

The subject is accepted when every value the person holds accepts it, at the categories the
subject and the beliefs select, in one year.

A premise is *critical* when changing it alone changes the verdict. When no single premise is
critical, pairs are tried, and so on up to a limit. The result is the smallest sets of premises a
person must give up, or adopt, to remove a conflict between what they value and what they
support. See `docs/argumentation-framework.md`, section 3: disagreement is located, not resolved.

The search (`diagnose`) is independent of Paths and takes any evaluation function.
`InstanceVerdict` evaluates positions on Paths runtimes, obtained from a function that gives the
runtime for a set of parameter values. It never changes a runtime it was not given for that
purpose: `settings_runtime` applies the values to a context the caller owns, the way the custom
scenario applies a visitor's settings, and a request can instead ask for a runtime of its own
through `model_overrides`.
"""

import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

import polars as pl

from nodes.constants import YEAR_COLUMN
from params.overrides import InvalidModelOverrideError, ModelOverrides, ParameterOverride, activate_settings
from params.storage import InstanceData

if TYPE_CHECKING:
    from common.polars import PathsDataFrame
    from nodes.context import Context


type PremiseValue = str | float | bool
type Position = Mapping[str, PremiseValue]
"""Parameter id -> the value the premise takes."""
type RuntimeFor = Callable[[Position], Context]
"""Gives a runtime computing with these parameter values."""


class PremiseKind(StrEnum):
    VALUE = 'value'
    BELIEF = 'belief'
    PARAMETER = 'parameter'


@dataclass(frozen=True)
class Premise:
    parameter_id: str
    """A global parameter id, or `<node>.<parameter>` for a node parameter."""
    current: PremiseValue
    alternatives: tuple[PremiseValue, ...]
    label: str = ''
    holds: str | None = None
    """For a value: the verdict node whose value the person holds when the parameter is true."""
    selects: str | None = None
    """For a belief: the dimension whose category the parameter names."""

    def __post_init__(self) -> None:
        if self.holds is not None and self.selects is not None:
            msg = f'{self.parameter_id}: a premise is a value or a belief, not both'
            raise ValueError(msg)
        if self.holds is not None and not isinstance(self.current, bool):
            msg = f'{self.parameter_id}: a value is held or not, so its parameter must be yes/no'
            raise ValueError(msg)
        if self.selects is not None and not isinstance(self.current, str):
            msg = f'{self.parameter_id}: a belief names a category, so its parameter must be a choice'
            raise ValueError(msg)

    @property
    def kind(self) -> PremiseKind:
        if self.holds is not None:
            return PremiseKind.VALUE
        if self.selects is not None:
            return PremiseKind.BELIEF
        return PremiseKind.PARAMETER

    @property
    def key(self) -> str:
        return self.parameter_id


@dataclass(frozen=True)
class Change:
    premise: Premise
    value: PremiseValue


@dataclass
class Diagnosis:
    verdict: bool
    critical: list[tuple[Change, ...]]
    """Each entry is a set of changes that together turn the verdict; all entries have `order` changes."""
    order: int
    """The size of the sets in `critical`, or the largest size searched when nothing turned it."""
    evaluations: int = 0


def base_position(premises: Sequence[Premise]) -> dict[str, PremiseValue]:
    keys = [p.key for p in premises]
    if len(set(keys)) != len(keys):
        msg = f'Premises repeat: {sorted({k for k in keys if keys.count(k) > 1})}'
        raise ValueError(msg)
    return {p.key: p.current for p in premises}


def diagnose(premises: Sequence[Premise], evaluate: Callable[[Position], bool], max_order: int = 2) -> Diagnosis:
    """
    Find the smallest sets of premise changes that turn the verdict.

    Sets of one change are tried first; larger sets only when no smaller set turns the verdict, so
    every set returned is minimal. The search is exhaustive within `max_order`, which is cheap for
    the dozen or two premises a person states.
    """
    base = base_position(premises)
    verdict = evaluate(base)
    evaluations = 1
    for order in range(1, max_order + 1):
        found: list[tuple[Change, ...]] = []
        for combo in itertools.combinations(premises, order):
            for values in itertools.product(*(p.alternatives for p in combo)):
                position = dict(base)
                position.update({p.key: v for p, v in zip(combo, values, strict=True)})
                evaluations += 1
                if evaluate(position) != verdict:
                    found.append(tuple(Change(p, v) for p, v in zip(combo, values, strict=True)))
        if found:
            return Diagnosis(verdict, found, order, evaluations)
    return Diagnosis(verdict, [], max_order, evaluations)


class DiagnosisError(Exception):
    pass


def parameter_override(parameter_id: str, value: PremiseValue) -> ParameterOverride:
    # bool before float: a bool is also an int.
    if isinstance(value, bool):
        return ParameterOverride(id=parameter_id, bool_value=value)
    if isinstance(value, str):
        return ParameterOverride(id=parameter_id, string_value=value)
    return ParameterOverride(id=parameter_id, number_value=float(value))


def model_overrides(position: Position) -> ModelOverrides:
    """Return the overrides that give a runtime computing with these parameter values."""
    return ModelOverrides(parameters=tuple(parameter_override(pid, v) for pid, v in sorted(position.items())))


def settings_runtime(context: Context) -> RuntimeFor:
    """
    Apply each position to `context` as the custom scenario's settings, and return it.

    For a context the caller owns, such as one a management command loaded. The settings start
    from nothing stored, so whatever is not in the position keeps its default scenario value.
    """

    def runtime_for(position: Position) -> Context:
        storage = model_overrides(position).storage_for(context, InstanceData())
        activate_settings(context, storage)
        return context

    return runtime_for


@dataclass
class InstanceVerdict:
    """
    Evaluates positions on Paths runtimes.

    Node outputs are kept per position, and a runtime computes only what its own cache does not
    already hold, so a premise that no value node depends on costs little.
    """

    runtime_for: RuntimeFor
    premises: Sequence[Premise]
    subject: Mapping[str, str]
    """Dimension -> category: what is being judged, fixed during the search."""
    year: int
    _belief_for_dimension: dict[str, str] = field(default_factory=dict, init=False)
    _outputs: dict[tuple[tuple[str, PremiseValue], ...], dict[str, PathsDataFrame]] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        base = base_position(self.premises)
        context = self._runtime(base)
        for p in self.premises:
            if p.holds is not None and p.holds not in context.nodes:
                raise DiagnosisError(f'{p.parameter_id}: no node {p.holds!r}')
            if p.selects is not None:
                if p.selects not in context.dimensions:
                    raise DiagnosisError(f'{p.parameter_id}: no dimension {p.selects!r}')
                if p.selects in self._belief_for_dimension:
                    raise DiagnosisError(f'Two beliefs select {p.selects!r}')
                if p.selects in self.subject:
                    raise DiagnosisError(f'{p.selects!r} cannot be both the subject and a belief')
                self._belief_for_dimension[p.selects] = p.key
        # Checked for every value node now, held or not, rather than when the search first
        # flips one to held.
        for node_id, df in self._node_outputs(base).items():
            missing = [d for d in df.dim_ids if d not in self.subject and d not in self._belief_for_dimension]
            if missing:
                msg = f'{node_id} depends on {missing}, which neither the subject nor a belief selects'
                raise DiagnosisError(msg)

    def _runtime(self, position: Position) -> Context:
        try:
            return self.runtime_for(position)
        except InvalidModelOverrideError as e:
            raise DiagnosisError(str(e)) from e

    def _node_outputs(self, position: Position) -> dict[str, PathsDataFrame]:
        key = tuple(sorted(position.items()))
        cached = self._outputs.get(key)
        if cached is not None:
            return cached
        context = self._runtime(position)
        outputs = {p.holds: context.get_node(p.holds).get_output_pl() for p in self.premises if p.holds is not None}
        self._outputs[key] = outputs
        return outputs

    def _accepts(self, node_id: str, df: PathsDataFrame, position: Position) -> bool:
        if len(df.metric_cols) != 1:
            raise DiagnosisError(f'{node_id}: a value node must have one metric, it has {df.metric_cols}')
        exprs = [pl.col(YEAR_COLUMN) == self.year]
        for dim in df.dim_ids:
            if dim in self.subject:
                exprs.append(pl.col(dim) == self.subject[dim])
                continue
            belief = self._belief_for_dimension.get(dim)
            if belief is None:
                msg = f'{node_id} depends on {dim!r}, which is neither in the subject nor selected by a belief'
                raise DiagnosisError(msg)
            exprs.append(pl.col(dim) == position[belief])
        rows = df.filter(pl.all_horizontal(exprs))
        if len(rows) != 1:
            raise DiagnosisError(f'{node_id}: expected one row in {self.year} for the selection, found {len(rows)}')
        value = rows[df.metric_cols[0]][0]
        return value is not None and value > 0

    def rejecting(self, position: Position) -> list[str]:
        """Return the held values that reject the subject at this position, by node id."""
        outputs = self._node_outputs(position)
        return [
            p.holds
            for p in self.premises
            if p.holds is not None and position[p.key] is True and not self._accepts(p.holds, outputs[p.holds], position)
        ]

    def __call__(self, position: Position) -> bool:
        return not self.rejecting(position)
