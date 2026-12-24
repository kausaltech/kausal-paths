from __future__ import annotations

from typing import TYPE_CHECKING, Any, Self
from uuid import UUID, uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from kausal_common.i18n.pydantic import (
    I18nBaseModel,
    I18nString,
    I18nStringInstance,
    TranslatedString,
    get_translated_string_from_modeltrans,
)

from paths.identifiers import ActionGroupId, ActionGroupIdentifier, InstanceId

from nodes.constants import KNOWN_QUANTITIES
from nodes.defs.shape_defs import ShapeSpec
from nodes.scenario import Scenario, ScenarioOverride, validate_scenarios
from nodes.uncertainty.variables import UncertainVariableSpec
from nodes.units import Unit
from pages.config import OutcomePage
from params.discover import AnyParameter

from .action_def import ImpactOverviewSpec
from .data_entry import DataEntryDefinition
from .indicator_defs import SubmissionIndicatorsSpec

if TYPE_CHECKING:
    from nodes.models import InstanceConfig


class YearsSpec(I18nBaseModel):
    """Year boundaries for the model instance."""

    reference: int | None = None
    min_historical: int | None = None
    """The earliest year for which historical data is available.

    This is commonly also the minimum year for which outputs will be generated.
    """

    max_historical: int | None = None
    """The most recent year for which historical data is available.

    The years after this year are generally considered forecasted years.
    """

    target: int | None = None
    """The target year for the model (e.g. the year for the most important future goal)."""

    model_end: int | None = None
    """The last year for which the model will be run.

    This is typically the same as the target year, but may be different if computation
    results are needed beyond the target year.
    """

    skipped: list[int] | None = None
    """Years inside the historical span that are not inventory years.

    ``None`` means nobody has declared which years of the span are inventory years;
    ``[]`` means all of them are. This is the inventory calendar, not provenance:
    it says nothing about whether a year's values are observed, estimated or
    interpolated. The first and last historical years are inventory years by
    definition, so a skipped year lies strictly between them.
    """

    @model_validator(mode='after')
    def _validate_skipped(self) -> Self:
        if not self.skipped:
            return self
        if self.skipped != sorted(set(self.skipped)):
            raise ValueError('skipped years must be sorted and unique')
        if self.min_historical is None or self.max_historical is None:
            raise ValueError('skipped years need both a first and a last historical year')
        if not (self.min_historical < self.skipped[0] and self.skipped[-1] < self.max_historical):
            raise ValueError('skipped years must lie strictly between the first and last historical year')
        return self

    @property
    def historical(self) -> list[int] | None:
        """The inventory years, or ``None`` when they have not been declared."""
        if self.skipped is None or self.min_historical is None or self.max_historical is None:
            return None
        skipped = set(self.skipped)
        return [year for year in range(self.min_historical, self.max_historical + 1) if year not in skipped]


class DatasetRepoSpec(I18nBaseModel):
    """Pointer to the DVC dataset repository."""

    url: str
    commit: str | None = None
    dvc_remote: str | None = None


class ActionGroup(I18nBaseModel):
    """A named group of action nodes."""

    uuid: ActionGroupId
    id: ActionGroupIdentifier
    name: I18nString | None = None
    color: str | None = None
    order: int = 0


class InstanceResultExcelSpec(I18nBaseModel):
    name: I18nStringInstance
    base_excel_url: str | None
    node_ids: list[str] | None = None
    action_ids: list[str] | None = None
    format: str = 'long'
    include_qualifiers: bool = False


class InstanceTerms(I18nBaseModel):
    """
    The specific terms to be used for different concepts in the UI (e.g. "action").

    If a term is not set, the default term for the concept will be used.
    """

    action: TranslatedString | None = None
    enabled_label: TranslatedString | None = None
    custom_scenario: TranslatedString | None = None
    """Name of the visitor's own, editable scenario (the one with id `custom`)."""


class InstanceFeatures(BaseModel):
    """
    Features available for the instance.

    Used mostly by the UI to customize the display of the results.
    """

    baseline_visible_in_graphs: bool = True
    """Whether to display the baseline data in graphs and visualizations."""

    show_accumulated_effects: bool = True
    """Whether to display accumulated effects over time in the UI."""

    show_significant_digits: int | None = 3
    """Number of significant digits to display in numerical results. None means no limit."""

    maximum_fraction_digits: int | None = None
    """Maximum number of decimal places to display after the decimal point. None means no limit."""

    hide_node_details: bool = Field(default=False, deprecated=True)
    """Deprecated: use hide_scenario_editor instead."""

    hide_scenario_editor: bool = False
    """Whether to hide the scenario editor (action/parameter controls) in the UI."""

    show_refresh_prompt: bool = False
    """Whether to show a prompt to refresh data when it might be outdated."""

    requires_authentication: bool = False
    """Whether authentication is required to access this instance."""

    is_protected: bool = False
    """
    Whether the instance, public pages included, is visible only to signed-in users.

    The YAML counterpart of the `InstanceConfig.is_protected` column: the instance is
    protected when either is set (`InstanceConfig.requires_sign_in`).
    """

    enable_user_management: bool = False
    """Whether the Trailhead user-management UI (add/invite/remove users) is exposed for this instance."""

    use_datasets_from_db: bool = False
    """Whether to use datasets from the database instead of the .parquet files."""

    forecast_after_maximum_historical_year: bool = False
    """
    Whether dataset years after the instance's `maximum_historical_year` count as forecast by default.

    Applies to bindings that set no forecast year themselves and whose
    dataset declares none (`Dataset.spec['forecast_from']`). A `Forecast`
    column in the data still wins. Opt-in per instance, since some instances
    rely on every dataset year being historical unless told otherwise.
    """

    hold_inputs_after_maximum_historical_year: bool = False
    """
    Whether dataset values after the instance's `maximum_historical_year` are left out of the model.

    Each input then ends at the last historical year, and whatever extends it
    holds that year's value. A national table that already has a later year does
    not move the path before the instance has a balance for that year. Implies
    `forecast_after_maximum_historical_year` and applies to the same bindings:
    a binding or dataset that says where its forecast begins describes the
    future on purpose (a population projection, the path of an action), and
    keeps its values.
    """

    show_explanations: bool = False
    """Whether to show node explanation in the slot for description (under the graph)."""

    show_category_warnings: bool = False
    """Whether to show category warnings in the node explanation."""

    show_zeros_in_graphs: bool = False
    """
    Whether graphs keep a category whose values are all zero.

    By default such a category is dropped from graphs, which keeps them readable. An instance whose
    users must see that a mandatory value was entered as zero -- a BISKO balance, where an entry of
    0 is a valid entry -- turns this on, and the category then stays in the graph, its legend and
    its tooltip.
    """

    model_config = ConfigDict(use_attribute_docstrings=True)


class NormalizationQuantitySpec(BaseModel):
    """A quantity that can be normalized by a specific normalizer node."""

    id: str
    """The quantity identifier affected by this normalization."""

    unit: Unit
    """The unit expected after normalization has been applied."""

    @field_validator('id')
    @classmethod
    def validate_quantity_id(cls, value: str) -> str:
        """Ensure the normalization only references known quantity identifiers."""
        if value not in KNOWN_QUANTITIES:
            raise ValueError(f'Unknown quantity: {value}')
        return value


class NormalizationSpec(BaseModel):
    """Serialized normalization configuration stored in instance specs."""

    normalizer_node_id: str
    """The node id whose output is used as the normalization divisor."""

    quantities: list[NormalizationQuantitySpec]
    """Quantities that this normalization can be applied to."""

    default: bool = False
    """Whether this normalization should be activated by default for the instance."""


class InstanceModelSpec(I18nBaseModel):
    """
    Computation schema for a model instance, stored as a SchemaField on InstanceConfig.

    Identity/registry metadata (identifier, name, owner, languages, uuid) lives
    on the ``InstanceConfig`` columns and is projected via ``InstanceMetadata``;
    this model holds only the computation definition.

    Callers are responsible for establishing the i18n context (primary/other
    languages) before constructing or validating this model — it no longer
    carries the language fields needed to do so itself.
    """

    data_entry: DataEntryDefinition | None = None
    years: YearsSpec = YearsSpec()
    dataset_repo: DatasetRepoSpec | None = None
    features: InstanceFeatures = Field(default_factory=InstanceFeatures)
    terms: InstanceTerms = Field(default_factory=InstanceTerms)
    result_excels: list[InstanceResultExcelSpec] = Field(default_factory=list)
    pages: list[OutcomePage] = Field(default_factory=list)
    impact_overviews: list[ImpactOverviewSpec] = Field(default_factory=list)
    normalizations: list[NormalizationSpec] = Field(default_factory=list)
    params: list[AnyParameter] = Field(default_factory=list)
    action_groups: list[ActionGroup] = Field(default_factory=list)
    scenarios: list[Scenario] = Field(default_factory=list)
    """The scenarios this instance defines. One that follows a template may define none."""
    scenario_overrides: list[ScenarioOverride] = Field(default_factory=list)
    """The values this instance sets for scenarios it inherits from its template."""
    shapes: list[ShapeSpec] = Field(default_factory=list)
    submission_indicators: SubmissionIndicatorsSpec | None = None
    """The figures stored on a submission of this model; see `nodes.defs.indicator_defs`."""
    theme_identifier: str | None = None
    sample_size: int = 0
    """The number of samples in a Monte Carlo run of this model (0 = no Monte Carlo); see `Context.sample_design`."""
    uncertain_variables: list[UncertainVariableSpec] = Field(default_factory=list)
    """Uncertain quantities that data points and parameters share; see `nodes.uncertainty.variables`."""
    # Raw dimension configs — will be properly modeled later
    dimensions: list[dict[str, Any]] = Field(default_factory=list)

    @model_validator(mode='before')
    @classmethod
    def upgrade_legacy_overrides(cls, data: Any) -> Any:
        """Read old sparse definitions without retaining their overrides container."""
        if not isinstance(data, dict) or 'overrides' not in data:
            return data
        data = dict(data)
        overrides = data.pop('overrides') or {}
        for field in ('terms', 'theme_identifier', 'sample_size'):
            if overrides.get(field) is not None:
                data[field] = overrides[field]
        data['features'] = {**data.get('features', {}), **overrides.get('features', {})}
        if overrides.get('scenarios'):
            # They are keyed by identifier, and resolving that needs the template: `upgrade_scenarios_v20`.
            raise ValueError('Legacy scenario overrides must be upgraded before the spec is loaded')
        return data

    @model_validator(mode='after')
    def _validate_scenarios(self) -> Self:
        validate_scenarios(self.scenarios)
        targets = [override.scenario for override in self.scenario_overrides]
        if len(targets) != len(set(targets)):
            raise ValueError('More than one override for the same template scenario')
        return self

    @model_validator(mode='after')
    def _validate_uncertain_variables(self) -> Self:
        ids = [variable.id for variable in self.uncertain_variables]
        duplicates = sorted({identifier for identifier in ids if ids.count(identifier) > 1})
        if duplicates:
            raise ValueError(f'Uncertain variables declared more than once: {", ".join(duplicates)}')
        # References are checked where the whole model is known (the parser, the context): a
        # template member's own spec may refer to the template's variables.
        return self

    _is_composed: bool = PrivateAttr(default=False)

    @property
    def is_composed(self) -> bool:
        return self._is_composed

    @model_serializer(mode='wrap')
    def serialize_definition(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Preserve scalar and nested-field presence across database and snapshot round trips."""
        data = handler(self)
        # An absent layout must not change the content hash of an older pinned template. Likewise
        # for the other fields that templates published before them do not carry.
        for field in ('data_entry', 'shapes', 'submission_indicators', 'scenario_overrides', 'uncertain_variables'):
            if not getattr(self, field):
                data.pop(field, None)
        if self._is_composed:
            return data
        for field in ('dataset_repo', 'theme_identifier', 'sample_size'):
            if field not in self.model_fields_set:
                data.pop(field, None)
        for field in ('features', 'terms'):
            value = getattr(self, field)
            if field not in data:
                continue
            if value.model_fields_set or field in self.model_fields_set:
                data[field] = {name: item for name, item in data[field].items() if name in value.model_fields_set}
            else:
                data.pop(field, None)
        return data

    def scenario_override(self, scenario: UUID) -> ScenarioOverride:
        """Get or create this instance's values for a scenario it inherits from its template."""
        override = next((item for item in self.scenario_overrides if item.scenario == scenario), None)
        if override is None:
            override = ScenarioOverride(scenario=scenario)
            self.scenario_overrides.append(override)
        return override


class InstanceMetadata(I18nBaseModel):
    """
    Identity/registry metadata for an instance.

    The ``InstanceConfig`` columns are the source of truth; this is a
    projection built on demand (snapshots, export). See ``InstanceModelSpec``
    for the computation half. Build it from a row with ``from_model``.
    """

    uuid: InstanceId = Field(default_factory=uuid4)
    identifier: str = ''
    is_template: bool = False
    name: I18nString = ''
    owner: I18nString | None = None
    lead_title: I18nString | None = None
    lead_paragraph: I18nString | None = None
    primary_language: str = 'en'
    other_languages: list[str] = Field(default_factory=list)

    @model_serializer(mode='wrap')
    def serialize_metadata(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data = handler(self)
        # Old pinned snapshots must retain their content hashes until republished.
        if 'is_template' not in self.model_fields_set:
            data.pop('is_template', None)
        return data

    @classmethod
    def from_model(cls, ic: InstanceConfig) -> InstanceMetadata:
        i18n: dict[str, Any] = getattr(ic, 'i18n', None) or {}
        has_owner = bool(ic.owner) or any(k.startswith('owner_') and v for k, v in i18n.items())
        has_lead_title = bool(ic.lead_title) or any(k.startswith('lead_title_') and v for k, v in i18n.items())
        has_lead_paragraph = bool(ic.lead_paragraph) or any(k.startswith('lead_paragraph_') and v for k, v in i18n.items())
        return cls(
            uuid=ic.uuid,
            is_template=ic.is_template,
            identifier=ic.identifier,
            name=get_translated_string_from_modeltrans(ic, 'name', ic.primary_language),
            owner=get_translated_string_from_modeltrans(ic, 'owner', ic.primary_language) if has_owner else None,
            lead_title=(get_translated_string_from_modeltrans(ic, 'lead_title', ic.primary_language) if has_lead_title else None),
            lead_paragraph=(
                get_translated_string_from_modeltrans(ic, 'lead_paragraph', ic.primary_language) if has_lead_paragraph else None
            ),
            primary_language=ic.primary_language,
            other_languages=list(ic.other_languages or []),
        )


# Backwards-compatible alias: frozen migrations (0040, 0047) import
# ``InstanceSpec`` by path. New code should use ``InstanceModelSpec``.
InstanceSpec = InstanceModelSpec

InstanceModelSpec.model_rebuild()
InstanceMetadata.model_rebuild()
