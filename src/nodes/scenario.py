from contextlib import contextmanager
from enum import Enum
from typing import TYPE_CHECKING, Any, Self
from uuid import UUID, uuid3

import strawberry as sb
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from kausal_common.i18n.pydantic import I18nBaseModel, I18nString, TranslatedString

from paths.identifiers import ParameterGlobalId, ScenarioId, ScenarioIdentifier
from paths.refs import ScenarioRef

from params.storage import SettingStorage

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable, Mapping

    from params import Parameter

    from .context import Context


@sb.enum
class ScenarioKind(Enum):
    DEFAULT = 'default'
    BASELINE = 'baseline'
    CUSTOM = 'custom'
    PROGRESS_TRACKING = 'progress_tracking'


def scenario_uuid(instance_uuid: UUID, identifier: str) -> UUID:
    """
    Derive the UUID of a scenario that has an identifier but no stored UUID.

    The YAML parser, the upgrade of stored specs and the fallback default scenario all
    derive it the same way, so a scenario keeps its UUID across them.
    """
    return uuid3(instance_uuid, f'scenario:{identifier}')


def fallback_default_scenario(instance_uuid: UUID, name: I18nString = 'Default') -> Scenario:
    """Return the default scenario of an instance whose spec declares no scenarios."""
    return Scenario(
        uuid=scenario_uuid(instance_uuid, ScenarioKind.DEFAULT.value),
        identifier=ScenarioKind.DEFAULT.value,
        name=name,
        kind=ScenarioKind.DEFAULT,
    )


class Scenario(I18nBaseModel):
    """
    A named set of parameter values.

    A scenario is identified by its UUID. `kind` is its role: the special scenarios are
    found by role (`Context.scenario_for`), and a scenario with a role carries the role's
    name as its identifier. Any other scenario may have no identifier at all, as one
    created in the model editor does; `id` then falls back to the UUID.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    uuid: ScenarioId
    identifier: ScenarioIdentifier | None = None
    name: I18nString
    description: I18nString | None = None
    kind: ScenarioKind | None = None
    all_actions_enabled: bool = False
    is_selectable: bool = True
    param_values: dict[ParameterGlobalId, Any] = Field(default_factory=dict)

    _context: 'Context | None' = PrivateAttr(default=None)

    @model_validator(mode='after')
    def _role_fixes_identifier(self) -> Self:
        if self.kind is not None:
            if self.identifier is None:
                # Not an assignment: that would validate, and so recurse.
                self.__dict__['identifier'] = self.kind.value
            elif self.identifier != self.kind.value:
                raise ValueError(f'The {self.kind.value} scenario must have the identifier "{self.kind.value}"')
        # In any language: `str()` gives the active one, which a name may not have.
        name = self.name
        if not (any(name.all()) if isinstance(name, TranslatedString) else name) and not str(name):
            raise ValueError('A scenario must have a name')
        return self

    @property
    def id(self) -> str:
        """The string this scenario is known by where one is needed: its identifier, or else its UUID."""
        return self.identifier or str(self.uuid)

    @property
    def default(self) -> bool:
        return self.kind == ScenarioKind.DEFAULT

    @property
    def context(self) -> Context:
        if self._context is None:
            raise RuntimeError('Context is not set')
        return self._context

    def get_param_values(self) -> Iterable[tuple[Parameter, Any]]:
        for param_id, val in self.param_values.items():
            param = self.context.get_parameter(param_id)
            yield param, val

    def get_actual_historical_years(self) -> list[int] | None:
        """
        Years for which actual (observed) data exists.

        Not a property of the scenario: it is the years that have framework measure
        datapoints in the instance, reported through the progress-tracking scenario because
        that is where the public UI reads it.
        """
        if self.kind == ScenarioKind.PROGRESS_TRACKING:
            return self.context.measure_datapoint_years
        return None

    @contextmanager
    def override(self, set_active: bool = False, isolated: bool = False) -> Generator[None]:
        """
        Evaluate this scenario for the duration of the block, then put every parameter back.

        The scenario is activated as usual, so another scenario's deviations do not carry
        into it. By default the visitor's own edits do: a parameter the visitor customized
        and this scenario does not name keeps the visitor's value, which is what a comparison
        needs -- an action's impact against the baseline must not also contain the visitor's
        other edits. `isolated=True` leaves them out, for a view meant to show the scenario as
        configured, such as a dashboard card that must not follow the visitor.
        """
        old_values = {
            parameter.global_id: (parameter.value, parameter.is_customized) for parameter in self.context.get_all_parameters()
        }
        active_scenario = self.context.active_scenario
        try:
            self.activate()
            if not isolated:
                named = {param.global_id for param, _ in self.get_param_values()}
                for identifier, (value, customized) in old_values.items():
                    if customized and identifier not in named:
                        parameter = self.context.get_parameter(identifier)
                        parameter.restore_value(value)
                        parameter.is_customized = True
            if set_active:
                self.context.active_scenario = self
            yield
        finally:
            if set_active:
                self.context.active_scenario = active_scenario
            for identifier, (value, customized) in old_values.items():
                parameter = self.context.get_parameter(identifier)
                parameter.restore_value(value)
                parameter.is_customized = customized

    def activate(self):
        """Restore every parameter's configured value, then apply this scenario's own values."""

        for parameter in self.context.get_all_parameters():
            parameter.reset_to_configured_value()
        for param, val in self.get_param_values():
            param.reset_to_scenario_setting(self, val)

    def add_parameter(self, param: Parameter, value: Any):
        assert param.global_id not in self.param_values
        self.param_values[param.global_id] = value

    def has_parameter(self, param: Parameter):
        return param.global_id in self.param_values

    def get_parameter_value(self, param: Parameter):
        return self.param_values[param.global_id]

    def __str__(self) -> str:
        return self.id

    def __repr__(self) -> str:
        instance = self.context.instance if self._context is not None else None
        return "Scenario(id=%s, name='%s', instance=%s)" % (
            self.id,
            str(self.name),
            instance.id if instance is not None else None,
        )


class ScenarioOverride(BaseModel):
    """
    The values an instance sets for a scenario it inherits from its template.

    The scenario itself -- its name, role and flags -- belongs to the template. An
    instance's own scenarios are in `InstanceModelSpec.scenarios`.
    """

    scenario: ScenarioRef
    """The template scenario these values apply to."""
    param_values: dict[ParameterGlobalId, Any] = Field(default_factory=dict)
    parameter_types: dict[ParameterGlobalId, str] = Field(default_factory=dict)
    """The type each parameter had when its value was set; a value outlives a change of type only as a dead entry."""


def validate_scenarios(scenarios: list[Scenario]) -> None:
    """Check that no two scenarios share a UUID, an identifier or a role."""
    seen: set[str] = set()
    for scenario in scenarios:
        keys = [f'UUID {scenario.uuid}']
        # A role fixes the identifier, so of the two the role is the clash worth naming.
        if scenario.kind is not None:
            keys.append(f'role "{scenario.kind.value}"')
        keys.append(f'identifier "{scenario.id}"')
        for key in keys:
            if key in seen:
                raise ValueError(f'More than one scenario has the {key}')
            seen.add(key)


def _is_override_entry(entry: Mapping[str, Any]) -> bool:
    name = entry.get('name')
    if isinstance(name, dict):
        return not any(name.values())
    return not name


def has_legacy_scenario_overrides(spec: Mapping[str, Any]) -> bool:
    """Return whether a serialized pre-v20 spec holds values for scenarios of its template."""
    legacy = spec.get('overrides')
    if isinstance(legacy, dict) and legacy.get('scenarios'):
        return True
    return any('uuid' not in entry and _is_override_entry(entry) for entry in spec.get('scenarios') or [])


def legacy_scenario_uuids(spec: Mapping[str, Any], instance_uuid: UUID) -> dict[str, UUID]:
    """
    Map the identifiers a serialized spec's scenarios had before v20 to their UUIDs.

    This is how the values an instance set for a template scenario, which named it by
    identifier, find it again. The spec may be of any version and is not changed.
    """
    upgraded = {'scenarios': [dict(entry) for entry in spec.get('scenarios') or []]}
    result = upgrade_scenarios_v20(upgraded, instance_uuid)
    for entry in upgraded['scenarios']:
        if entry.get('identifier'):
            result[entry['identifier']] = UUID(str(entry['uuid']))
    if not upgraded['scenarios']:
        result[ScenarioKind.DEFAULT.value] = scenario_uuid(instance_uuid, ScenarioKind.DEFAULT.value)
    return result


def upgrade_scenarios_v20(  # noqa: C901
    spec: dict[str, Any], instance_uuid: UUID, *, template_scenarios: Mapping[str, UUID] | None = None
) -> dict[str, UUID]:
    """
    Bring the scenarios of a serialized instance spec to snapshot schema v20, in place.

    - Each scenario gets a UUID, derived from the instance and its identifier.
    - `id` becomes the optional `identifier`.
    - The role inferred from the identifier is written out as `kind`.
    - The default scenario is renamed to `default`, whatever it was called.
    - `actual_historical_years`, which nothing ever set, is dropped.
    - On an instance that follows a template, an entry without a name was never a
      scenario but the values set for one of the template's. Those move to
      `scenario_overrides`, keyed by the template scenario's UUID, which
      `template_scenarios` maps from the identifier.

    Running it again on upgraded data changes nothing. Return the UUID given to each
    identifier that was upgraded, as it was before any renaming.
    """
    assigned: dict[str, UUID] = {}
    scenarios: list[dict[str, Any]] = list(spec.get('scenarios') or [])
    legacy = spec.get('overrides')
    if isinstance(legacy, dict):
        # The pre-v13 container for the same thing.
        for identifier, values in (legacy.pop('scenarios', None) or {}).items():
            scenarios.append({'id': identifier, 'name': '', **values})
    overrides: list[dict[str, Any]] = list(spec.get('scenario_overrides') or [])
    kept: list[dict[str, Any]] = []
    for entry in scenarios:
        if 'uuid' in entry:
            kept.append(entry)
            continue
        original = identifier = entry.pop('id')
        entry.pop('actual_historical_years', None)
        parameter_types = entry.pop('parameter_types', None) or {}
        if template_scenarios is not None and _is_override_entry(entry):
            target = template_scenarios.get(identifier)
            # An entry for a scenario the template no longer has holds nothing that applies.
            if target is not None and entry.get('param_values'):
                existing: dict[str, Any] | None = next((item for item in overrides if item['scenario'] == str(target)), None)
                if existing is None:
                    existing = {'scenario': str(target), 'param_values': {}, 'parameter_types': {}}
                    overrides.append(existing)
                existing['param_values'].update(entry['param_values'])
                existing['parameter_types'].update(parameter_types)
            continue
        kind = entry.get('kind')
        if kind is None and identifier in (ScenarioKind.BASELINE.value, ScenarioKind.PROGRESS_TRACKING.value):
            kind = entry['kind'] = identifier
        if kind == ScenarioKind.DEFAULT.value:
            identifier = ScenarioKind.DEFAULT.value
        if any(other.get('identifier') == identifier for other in kept):
            raise ValueError(f'More than one scenario would have the identifier "{identifier}"')
        entry['uuid'] = str(scenario_uuid(instance_uuid, identifier))
        assigned[original] = UUID(entry['uuid'])
        entry['identifier'] = identifier
        kept.append(entry)
    if 'scenarios' in spec or kept:
        spec['scenarios'] = kept
    if overrides:
        spec['scenario_overrides'] = overrides
    return assigned


class CustomScenario(Scenario):
    """
    The user's own scenario: a stored set of parameter overrides on top of another one.

    **The base is whichever scenario the user branched from**, not a fixed one. It was
    fixed to the default scenario until 18 Sep 2026, which made the custom scenario a
    diff against something the user might not be looking at, with two visible
    consequences: overrides made in one scenario survived a visit to another and
    reappeared on top of the default, and touching any action while a non-default
    scenario was active silently re-based everything else onto the default's values.
    On Mainz that meant turning a measure *off* could lower emissions, because the
    hidden variant switch outweighed the measure.

    `base_scenario` remains as the fallback for a session that has not branched yet, and
    for a stored base id that no longer resolves.
    """

    base_scenario: Scenario
    kind: ScenarioKind | None = ScenarioKind.CUSTOM
    _storage: SettingStorage = PrivateAttr(init=False)

    def set_storage(self, storage: SettingStorage):
        self._storage = storage

    def has_storage(self) -> bool:
        """
        Return whether a session has been attached yet.

        The storage arrives per request (`paths/schema_context.py`), so a caller outside
        a request -- a management command, a test, a resolver reached by an unusual path
        -- can legitimately meet this scenario without one.
        """
        # An unset pydantic `PrivateAttr(init=False)` raises on access, so `hasattr` is
        # the check. `'_storage' in self.__private_attributes__` is *not* -- that names
        # the declared attribute and is true whether or not a value was ever assigned.
        return hasattr(self, '_storage')

    def resolve_base(self) -> Scenario:
        """Return the scenario this custom scenario is currently a deviation from."""
        if not self.has_storage():
            return self.base_scenario
        base_id = self._storage.get_custom_base()
        if base_id is None:
            return self.base_scenario
        scenario = self.context.find_scenario(base_id)
        if scenario is None or scenario is self:
            # A base the config no longer has, or a session that stored this scenario's
            # own id. Falling back is right: the stored overrides are still meaningful
            # against the default, and refusing to activate would strand the session.
            self.context.log.warning('custom scenario base %s does not resolve; using %s' % (base_id, self.base_scenario.id))
            self._storage.set_custom_base(None)
            return self.base_scenario
        return scenario

    def reset(self):
        self._storage.reset()
        self.base_scenario.activate()

    def get_param_values(self) -> Iterable[tuple[Parameter, Any]]:
        params = list(self._storage.get_customized_param_values().items())
        for param_id, val in params:
            param = self.context.get_parameter(param_id, required=False)
            is_valid = True
            cleaned_val = None
            if param is None:
                # The parameter might be stale (e.g. set with an older version of the backend)
                self.context.log.error('parameter %s not found in context' % param_id)
                is_valid = False
            else:
                try:
                    cleaned_val = param.clean(val)
                except Exception:
                    self.context.log.error('parameter %s has invalid value: %s', param_id, val)
                    is_valid = False
            if not is_valid:
                self._storage.reset_param(param_id)
                continue
            assert param is not None
            yield param, cleaned_val

    def get_customized_param_ids(self) -> list[ParameterGlobalId]:
        """
        Return the parameters this scenario overrides on top of its base.

        Reported separately from `param_values`, which stays empty here: a custom
        scenario's overrides live in the session rather than in the model, so the base
        class's view of "what this scenario sets" does not see them.
        """
        if not self.has_storage():
            return []
        # `ParameterGlobalId` is an annotated `str` alias, so the keys are already of
        # that type; it is not a constructor.
        return list(self._storage.get_customized_param_values())

    def activate(self):
        self.resolve_base().activate()
        for param, val in self.get_param_values():
            if not param.is_value_equal(val):
                param.set(val)
                param.is_customized = True
            else:
                self.context.log.warning('parameter %s was set to default value (%s)' % (param.global_id, val))
                self._storage.reset_param(param.global_id)
