"""
The rules for creating, changing and deleting the scenarios an instance defines.

The GraphQL mutations in `nodes.graphql.editor` apply them. An instance defines the scenarios in
its `spec.scenarios`. The scenarios it inherits from a template are not its own: it may set
values for them (`nodes.parameter_values.set_scenario_parameter`) and nothing else.
"""

from typing import TYPE_CHECKING, Any

from django.core.exceptions import ValidationError
from django.utils import translation
from django.utils.translation import gettext
from wagtail.fields import StreamField

from kausal_common.i18n.pydantic import TranslatedString

from nodes.instance_serialization import build_instance_snapshot
from nodes.models import InstanceConfig
from nodes.scenario import Scenario, ScenarioKind, fallback_default_scenario, validate_scenarios
from nodes.template_spec import parameters_by_id
from params.base import ParameterOwner

if TYPE_CHECKING:
    from uuid import UUID

    from nodes.context import Context
    from nodes.instance_serialization import InstanceSnapshot

CREATABLE_KINDS = (ScenarioKind.BASELINE, ScenarioKind.PROGRESS_TRACKING)
"""The roles a new scenario may take. There is always a default scenario, and the custom one is the visitor's."""


def own_scenarios(ic: InstanceConfig) -> list[Scenario]:
    """
    Return copies of the scenarios the instance defines, to be changed and stored.

    An instance that declares no scenarios and follows no template runs on a default scenario
    the loader makes up. It is written out here, because a spec with scenarios but no default
    one does not load.
    """
    scenarios = [scenario.model_copy(deep=True) for scenario in ic.ensure_spec().scenarios]
    if not scenarios and ic.template_revision_id is None:
        with translation.override(ic.primary_language):
            name = TranslatedString(gettext('Default'), default_language=ic.primary_language)
        scenarios.append(fallback_default_scenario(ic.uuid, name))
    return scenarios


def effective_scenarios(ic: InstanceConfig, own: list[Scenario], effective: InstanceSnapshot | None = None) -> list[Scenario]:
    """Return every scenario the instance runs with: the template's, then its own."""
    if ic.template_revision_id is None:
        return own
    effective = effective or build_instance_snapshot(ic)
    mine = {scenario.uuid for scenario in own}
    return [*(scenario for scenario in effective.spec.scenarios if scenario.uuid not in mine), *own]


def require_own_scenario(ic: InstanceConfig, own: list[Scenario], uuid: UUID) -> Scenario:
    """Return the instance's own scenario with this UUID, saying why when there is none to change."""
    scenario = next((item for item in own if item.uuid == uuid), None)
    if scenario is not None:
        return scenario
    if any(item.uuid == uuid for item in effective_scenarios(ic, own)):
        raise ValidationError('This scenario belongs to the template; only its parameter values can be set here')
    raise ValidationError(f'Scenario "{uuid}" not found')


def check_new_scenario(ic: InstanceConfig, scenario: Scenario, own: list[Scenario]) -> None:
    """Refuse a new scenario that takes a UUID or a role in use, or sets what the framework controls."""
    if scenario.kind is not None and scenario.kind not in CREATABLE_KINDS:
        raise ValidationError(f'A scenario cannot be created with the role "{scenario.kind.value}"')
    effective = build_instance_snapshot(ic) if ic.template_revision_id is not None else None
    try:
        validate_scenarios([*effective_scenarios(ic, own, effective), scenario])
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc
    if effective is None:
        return
    parameters = parameters_by_id(effective.spec, effective.nodes)
    controlled = sorted(
        identifier
        for identifier in scenario.param_values
        if (parameter := parameters.get(identifier)) is not None and parameter.owner == ParameterOwner.FRAMEWORK
    )
    if controlled:
        raise ValidationError(
            'The scenario would set parameters that are controlled by the framework: ' + ', '.join(controlled),
        )


def copied_param_values(
    ic: InstanceConfig, context: Context, source: UUID, all_actions_enabled: bool | None
) -> tuple[dict[str, Any], bool]:
    """
    Return the values that make a new scenario compute what `source` computes, and its action flag.

    The values are the ones the source names. An action's `enabled` value is special: a scenario
    that does not name it gets `all_actions_enabled`, except the default scenario, which gets the
    action's declared value. So the states are read from the draft runtime under the source, and
    those the new scenario's flag would not give are named. The copy is made once; the new
    scenario does not follow later changes to its source.
    """
    runtime_source = next((scenario for scenario in context.scenarios.values() if scenario.uuid == source), None)
    if runtime_source is None or runtime_source is context.custom_scenario:
        raise ValidationError(f'Scenario "{source}" to copy from not found')
    snapshot = build_instance_snapshot(ic)
    declared = next((scenario for scenario in snapshot.spec.scenarios if scenario.uuid == source), None)
    values: dict[str, Any] = dict(declared.param_values) if declared is not None else {}
    if runtime_source.default:
        # What the default scenario names is also every other scenario's starting point (on an
        # instance that follows a template, its municipal defaults), so naming it again would only
        # stop the copy from following it.
        parameters = parameters_by_id(snapshot.spec, snapshot.nodes)
        values = {
            identifier: value
            for identifier, value in values.items()
            if (parameter := parameters.get(identifier)) is None or parameter.serialize_value() != value
        }
    if all_actions_enabled is None:
        all_actions_enabled = runtime_source.all_actions_enabled
    with runtime_source.override(isolated=True):
        states = {action.enabled_param.global_id: action.is_enabled() for action in context.get_actions()}
    for identifier, enabled in states.items():
        if enabled == all_actions_enabled:
            values.pop(identifier, None)
        else:
            values[identifier] = enabled
    return values, all_actions_enabled


def _names_scenario(value: Any, refs: set[str]) -> bool:
    """Return whether serialized page or visualization content names a scenario."""
    if isinstance(value, dict):
        if value.get('scenario_id') in refs:
            return True
        listed = value.get('scenarios')
        if isinstance(listed, list) and refs.intersection(item for item in listed if isinstance(item, str)):
            return True
        return any(_names_scenario(item, refs) for item in value.values())
    if isinstance(value, list):
        return any(_names_scenario(item, refs) for item in value)
    return False


def scenario_references(ic: InstanceConfig, scenario: Scenario) -> list[str]:
    """
    Describe what still refers to a scenario, so that deleting it can be refused.

    Pages and node visualizations name a scenario by its identifier or its UUID. The baseline is
    also needed by whatever compares against it, which names no scenario: the formula function
    `baseline_values` and `ScenarioImpactNode`.
    """
    refs = {scenario.id, str(scenario.uuid)}
    found: list[str] = []
    snapshot = build_instance_snapshot(ic)
    for node in snapshot.nodes:
        if node.spec is None:
            continue
        if _names_scenario(node.spec.visualizations.model_dump(mode='json'), refs):
            found.append(f'a visualization of node {node.identifier}')
        if scenario.kind == ScenarioKind.BASELINE:
            type_config = node.spec.type_config.model_dump_json()
            if 'baseline_values(' in type_config or 'ScenarioImpactNode' in type_config:
                found.append(f'node {node.identifier}, which compares against the baseline')
    root_page = ic.root_page
    if root_page is not None:
        for page in root_page.get_descendants(inclusive=True).specific():
            for field in page._meta.get_fields():
                if isinstance(field, StreamField) and _names_scenario(getattr(page, field.name).get_prep_value(), refs):
                    found.append(f'page "{page.title}"')
                    break
    return found


def persist_scenarios(ic: InstanceConfig, scenarios: list[Scenario]) -> None:
    """Store the instance's own scenarios; the spec validates them together with the rest."""
    try:
        spec = ic.ensure_spec().model_copy(update={'scenarios': scenarios})
        validate_scenarios(scenarios)
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc
    InstanceConfig.objects.filter(pk=ic.pk).update(spec=spec)
    ic.spec = spec
