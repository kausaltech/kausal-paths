from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from django.utils.functional import Promise

from kausal_common.i18n.pydantic import TranslatedString, gettext_lazy as _

from params.param import BoolParameter, NumberParameter, StringParameter

if TYPE_CHECKING:
    from django_stubs_ext import StrOrPromise

    from params.base import Parameter


class GlobalParameter:
    name: ClassVar[StrOrPromise]
    id: ClassVar[str]
    description: ClassVar[StrOrPromise | None] = None
    param_class: ClassVar[type[Parameter]]

    @classmethod
    def create_parameter(cls) -> Parameter:
        name = cls.name
        label: TranslatedString | str
        if isinstance(name, Promise):
            label = TranslatedString.from_lazy_string(name)
        else:
            label = name

        return cls.param_class(
            local_id=cls.id,
            label=label,
            description=cls.description,
        )


class StringGlobalParameter(GlobalParameter):
    param_class = StringParameter


class NumberGlobalParameter(GlobalParameter):
    param_class = NumberParameter


class BoolGlobalParameter(GlobalParameter):
    param_class = BoolParameter


class MunicipalityName(StringGlobalParameter):
    name = _('Municipality name')
    id = 'municipality_name'


class DiscountRate(NumberGlobalParameter):
    name = _('Discount rate')
    id = 'discount_rate'


class Ets2Co2Price(NumberGlobalParameter):
    # CO2 price on heating and road fuels once EU ETS2 applies (EUR/t CO2). Global rather than an
    # action because it is an assumption about the framework, not a measure: as an action it shows
    # up in impact overviews with a cost and no emissions effect. mainz-bisko.yaml reads it from
    # FormulaNodes through a ReferenceParameter on `constant`.
    name = _('CO2 price on heating and road fuels under EU ETS2')
    id = 'ets2_co2_price'


class PopulationGrowthRate(NumberGlobalParameter):
    name = _('Population growth rate')
    id = 'population_growth_rate'


class AvoidedElectricityCapacityPrice(NumberGlobalParameter):
    name = _('Avoided electricity capacity price')
    id = 'avoided_electricity_capacity_price'


class HealthImpactsPerKwh(NumberGlobalParameter):
    name = _('Health impacts per kWh')
    id = 'health_impacts_per_kwh'


class HeatCo2Ef(NumberGlobalParameter):
    name = _('Heat CO2 emission factor')
    id = 'heat_co2_ef'


class ElectricityCo2Ef(NumberGlobalParameter):
    name = _('Electricity CO2 emission factor')
    id = 'electricity_co2_ef'


class RenovationRateBaseline(NumberGlobalParameter):
    name = _('Renovation rate baseline')
    id = 'renovation_rate_baseline'


class IncludeSocial(BoolGlobalParameter):
    name = _('Include energy taxes in calculations?')
    id = 'include_energy_taxes'


class IncludeCO2(BoolGlobalParameter):
    name = _('Include CO2 cost variable in calculations?')
    id = 'include_co2'


class IncludeHealth(BoolGlobalParameter):
    name = _('Include health impact variable in calculations?')
    id = 'include_health'


class IncludeElAvoided(BoolGlobalParameter):
    name = _('Include avoided electricity capacity variable in calculations?')
    id = 'include_el_avoided'


class PriceOfCo2(NumberGlobalParameter):
    name = _('Price of CO2')
    id = 'price_of_co2'


class PriceOfCo2AnnualChange(NumberGlobalParameter):
    name = _('Price of CO2 annual change')
    id = 'price_of_co2_annual_change'


class PriceOfElectricity(NumberGlobalParameter):
    name = _('Price of electricity')
    id = 'price_of_electricity'


class PriceOfElectricityAnnualChange(NumberGlobalParameter):
    name = _('Price of electricity annual change')
    id = 'price_of_electricity_annual_change'


class PriceOfHeat(NumberGlobalParameter):
    name = _('Price of Heat')
    id = 'price_of_heat'


class PriceOfHeatAnnualChange(NumberGlobalParameter):
    name = _('Price of heat annual change')
    id = 'price_of_heat_annual_change'


class AllInInvestment(BoolGlobalParameter):
    name = _('Invest all on the first year (in contrast to continuous investing)?')
    id = 'all_in_investment'


class Placeholder(BoolGlobalParameter):
    name = _('Placeholder for updated_building_code_residential')
    id = 'placeholder'


class ActionImpactFromBaseline(BoolGlobalParameter):
    name = _('Action impact based on baseline')
    description = _('Compute action impact based on the baseline scenario instead of the default one')
    id = 'action_impact_from_baseline'
    value = False


class ActionDelay(NumberGlobalParameter):
    name = _('Delay of all actions (years)')
    description = _('How many years later than planned every action takes effect')
    id = 'action_delay'


class ScenarioName(StringGlobalParameter):
    name = _('Scanario name')
    id = 'scenario_name'


class EmissionsWeight(NumberGlobalParameter):
    name = _('Weight for emission impacts in value profiles')
    id = 'emissions_weight'


class EconomicWeight(NumberGlobalParameter):
    name = _('Weight for economic impacts in value profiles')
    id = 'economic_weight'


class ProsperityWeight(NumberGlobalParameter):
    name = _('Weight for prosperity impacts (e.g. jobs) in value profiles')
    id = 'prosperity_weight'


class PurityWeight(NumberGlobalParameter):
    name = _('Weight for purity impacts (e.g. lack of pollution) in value profiles')
    id = 'purity_weight'


class HealthWeight(NumberGlobalParameter):
    name = _('Weight for health impacts in value profiles')
    id = 'health_weight'


class EquityWeight(NumberGlobalParameter):
    name = _('Weight for equity impacts in value profiles')
    id = 'equity_weight'


class BiodiversityWeight(NumberGlobalParameter):
    name = _('Weight for biodiversity impacts in value profiles')
    id = 'biodiversity_weight'


class LegalityWeight(NumberGlobalParameter):
    name = _('Weight for actions to be legal in value profiles')
    id = 'legality_weight'


class ImpactThreshold(NumberGlobalParameter):
    name = _('Threshold for sum of weighted impacts in value profiles')
    id = 'impact_threshold'


class EffectOfEV(NumberGlobalParameter):
    name = _('Effect of electric vehicles on car kilometers')
    id = 'effect_of_ev'


class SelectedMunicipalities(StringGlobalParameter):
    name = _('List of selected municipalities')
    id = 'selected_municipalities'


class SelectedNodes(StringGlobalParameter):
    name = _('List of selected nodes')
    id = 'selected_nodes'


class SelectedFramework(StringGlobalParameter):
    name = _('Selected computational framework')
    id = 'selected_framework'


class WeatherNormalization(BoolGlobalParameter):
    name = _('Annual weather normalization for energy consumption')
    id = 'weather_correction'


class BiogenicInclusion(BoolGlobalParameter):
    name = _('Are biogenic emissions included in total emissions?')
    id = 'biogenic_inclusion'


class UseMileage(BoolGlobalParameter):
    name = _('Use mileage rather than energy for transport')
    id = 'use_mileage'


class UseOwnMileage(BoolGlobalParameter):
    name = _("Use the city's own mileage data rather than national default values")
    id = 'use_own_mileage'


class UseOwnOtherTransport(BoolGlobalParameter):
    name = _("Use the city's own rail, waterway and aviation energy data rather than national default values")
    id = 'use_own_other_transport'


class UseExergeticDistrictHeating(BoolGlobalParameter):
    name = _("Use the city's own CHP plant data for district heating rather than the standard BISKO factor")
    id = 'use_exergetic_district_heating'


class HeatPumpElectricityIncludedInElectricity(BoolGlobalParameter):
    name = _('Is the electricity consumption of heat pumps included in the reported electricity consumption?')
    id = 'heat_pump_electricity_included_in_electricity'


class ReportMunicipalFacilitiesInCommerce(BoolGlobalParameter):
    name = _('Report municipal facilities within the commerce, trade and services sector')
    id = 'report_municipal_facilities_in_commerce'


class ReportHeatPumpsAsElectricity(BoolGlobalParameter):
    name = _('Report heat pumps under electricity instead of environmental heat')
    id = 'report_heat_pumps_as_electricity'


class UseNationalValues(BoolGlobalParameter):
    name = _('Use national values rather than local values')
    id = 'use_national_values'


class UseLocalValues(BoolGlobalParameter):
    name = _('Use local values rather than national values')
    id = 'use_local_values'


class StatisticalNormalization(BoolGlobalParameter):
    name = _('Normalization for matching statistical data')
    id = 'statistical_correction'


class ExtendHistoricalValues(BoolGlobalParameter):
    name = _('Is the last historical value extended into the future?')
    id = 'extend_historical_values'


class ShowScenarioImpacts(BoolGlobalParameter):
    name = _('On node graphs, show scenario impacts instead of outputs?')
    id = 'show_scenario_impacts'


class MeasureDataOverride(BoolGlobalParameter):
    name = _('Override input node values with framework measure data')
    id = 'measure_data_override'


class UseObservations(BoolGlobalParameter):
    name = _('Use user observations for all historical years (progress tracking)')
    id = 'use_observations'


class MeasureDataBaselineYearOnly(BoolGlobalParameter):
    name = _('Use only baseline year from measure data')
    id = 'measure_data_baseline_year_only'


class ElectrificationScenario(NumberGlobalParameter):
    name = _('Transportation electrification scenario')
    id = 'electrification_scenario'


class PopulationSize(NumberGlobalParameter):
    name = _('Population size')
    id = 'population_size'


class SelectedNumber(NumberGlobalParameter):
    name = _('Number of the selected item')
    id = 'selected_number'


class AGSNumber(StringGlobalParameter):
    name = _('AGS Number')
    id = 'ags_number'


class NUTSCode(StringGlobalParameter):
    """
    The NUTS region an instance sits in, as an identifier of the city beside its AGS.

    No node reads it. It is declared so that offline data builders have one canonical
    place to look for a city's region instead of a lookup table of their own -- today
    paths-data `modules/weather/scripts/create_degree_day_factors.py`, which picks the city's column out of
    the European degree-day table with it.

    NUTS-3 rather than NUTS-2 wherever the finer region is the city: for a German
    Kreisfreie Stadt it is, and a NUTS-2 region can be many times the city's size.

    Not a stand-in for the municipality. Degree days are intensive -- much the same
    across a Kreis as in the town inside it -- so a region serves for them. Anything
    extensive, a population above all, is a sum over an area and cannot be taken from
    a region that is larger than the city: `LAUCode` is the parameter for that, and
    paths-data `modules/population/README.md` sets out the difference.
    """

    name = _('NUTS code')
    id = 'nuts_code'


class LAUCode(StringGlobalParameter):
    """
    The municipality an instance is, as a Eurostat GISCO LAU code.

    `<country>_<national LAU code>` -- `DE_07315000` for Mainz, `FI_405` for
    Lappeenranta. Read by the `population` node, which filters the European municipal
    population table `demography/population_lau` down to this one municipality.

    For Germany the national LAU code is the AGS, so this is `DE_` plus `ags_number`
    and names the same municipality. Declared separately rather than derived, because
    the model filters one column with one parameter and the table is Europe-wide: a
    bare `07315000` is not unique across countries, and a Finnish or Swiss instance has
    no AGS at all. paths-data `modules/population/scripts/fetch_gisco_lau_population.py --check-configs`
    cross-checks the two instead.
    """

    name = _('LAU code')
    id = 'lau_code'


class Flatline(BoolGlobalParameter):
    name = _('Use flatline rather than forecast')
    id = 'flatline'


class InequalityAversion(NumberGlobalParameter):
    name = _('Inequality aversion parameter (epsilon) for Atkinson social welfare function')
    id = 'inequality_aversion'


class FloorThreshold(NumberGlobalParameter):
    name = _('Floor threshold (f) for floor-constrained average social welfare')
    id = 'floor_threshold'


class CountryCode(StringGlobalParameter):
    """
    The instance's country as an ISO 3166-1 alpha-2 code, e.g. `DE`.

    Read by `configs/modules/fair_share/carbon_budget.yaml`, which filters its national tables
    by it, so that one table can carry several countries.
    """

    name = _('Country code (ISO 3166-1 alpha-2)')
    id = 'country_code'


class CarbonBudgetEstimate(StringGlobalParameter):
    """
    Which published estimate of the remaining global CO2 budget the model uses.

    Read by `configs/modules/carbon_budget/carbon_budget.yaml`, which filters the dataset
    `carbon_budget/remaining_co2_budget` by it: `ar6` (IPCC AR6, 2021) or `forster_2026`
    (Forster et al. 2026). Both are stated from 1 January 2020. Choosing between them is a
    judgement about the science, not a value judgement, so it is a setting of the instance.
    """

    name = _('Estimate of the remaining CO2 budget')
    id = 'carbon_budget_estimate'


# The premises of the fair-share argument (`configs/modules/fair_share/`). Each is a value
# judgement on which reasonable people differ, so each is a setting rather than a constant, and
# a reader who rejects the default can see what follows from their own reading.


class FairShareTemperatureLimit(NumberGlobalParameter):
    """Premise 1: the warming limit, in °C above pre-industrial, whose CO2 budget is shared out."""

    name = _('Fair share: warming limit (°C)')
    id = 'fair_share_temperature_limit'


class FairShareLikelihood(NumberGlobalParameter):
    """Premise 1: how likely, in per cent, the shared-out budget must be to keep within the limit."""

    name = _('Fair share: likelihood of staying within the limit')
    id = 'fair_share_likelihood'


class FairShareGrandfatheringWeight(NumberGlobalParameter):
    """
    Premise 3: how much of the budget is shared by today's emissions rather than by headcount.

    0 % is an equal claim per person; 100 % shares the budget in proportion to emissions in the
    year before it starts, which rewards having emitted much.
    """

    name = _('Fair share: weight of current emissions in the allocation')
    id = 'fair_share_grandfathering_weight'


class FairShareResponsibilityStartYear(NumberGlobalParameter):
    """
    Premise 4: the year from which a country answers for having used more than its share.

    Emissions above an equal per-capita share since this year are deducted from the country's
    budget. The budget's own start year (2020) means no past is counted.
    """

    name = _('Fair share: start year of historical responsibility')
    id = 'fair_share_responsibility_start_year'


# The objections to the fair-share argument (`configs/modules/fair_share/objections.md`). Each
# objection is met from a premise most people accept; what the objector and the model may
# reasonably disagree about is a setting.


class FairSharePureTimePreference(NumberGlobalParameter):
    """
    Objection 1: how much less, in per cent per year, the welfare of future generations counts.

    Selects the German Environment Agency's climate cost rate: 0 % weighs every generation
    equally (the agency's main value), 1 % weighs the present more and gives about a third of it.
    """

    name = _('Fair share objections: pure rate of time preference')
    id = 'fair_share_pure_time_preference'


class FairShareWaterbedEts1(NumberGlobalParameter):
    """
    Objection 2: the share of a saving under EU ETS 1 that the cap releases to be emitted elsewhere.

    100 % is the full waterbed, where a local saving does not change world emissions; less
    stands for allowances cancelled by the market stability reserve or a cap tightened as
    abatement succeeds.
    """

    name = _('Fair share objections: waterbed share in EU ETS 1')
    id = 'fair_share_waterbed_ets1'


class FairShareWaterbedEts2(NumberGlobalParameter):
    """Objection 2: as `fair_share_waterbed_ets1`, for the emissions trading system for buildings and road transport."""

    name = _('Fair share objections: waterbed share in EU ETS 2')
    id = 'fair_share_waterbed_ets2'


class FairShareCooperationThreshold(NumberGlobalParameter):
    """
    Objection 3: the share of world emissions that must come from acting countries before a conditional cooperator acts.

    The model compares it with the coverage of each criterion of acting, and reports whether the
    objector's own condition is met.
    """

    name = _('Fair share objections: cooperation threshold')
    id = 'fair_share_cooperation_threshold'


# The fossil endgame module (`configs/modules/fossil_endgame/`).


class FossilEndgameSmallEmitterThreshold(NumberGlobalParameter):
    """
    Position W7: the share of world fossil CO2, in per cent, below which a country counts as too small to matter.

    The module exempts every country below it and reports how much of world fossil CO2 the
    exempted countries emit together: the "we are only X % of emissions" argument applied to
    every country alike.
    """

    name = _('Fossil endgame: small emitter threshold')
    id = 'fossil_endgame_small_emitter_threshold'


# The heat transition library actions (`configs/modules/heat_transition/`).


class DistrictHeatingExtendedDeadlines(BoolGlobalParameter):
    """
    Which legal path district heating decarbonisation follows.

    False is the statutory path of the Heat Planning Act: 30 % renewable heat or waste heat from
    2030, 80 % from 2040, 100 % from 2045. True applies the extensions of § 29(2): 30 % from 2035,
    then 100 % from 2045.
    """

    name = _('District heating: extended legal deadlines')
    id = 'district_heating_extended_deadlines'


class DistrictHeatingLinearPath(BoolGlobalParameter):
    """
    Whether district heating decarbonisation follows a straight line to 100 % in 2045.

    True replaces the legal milestones with one straight line from the network's share today to
    100 % renewable heat or waste heat in 2045, a city's own path when its climate plan sets one.
    It reaches the same end as the legal paths, but earlier on average, so it removes more
    emissions in total. False follows the legal path that `district_heating_extended_deadlines`
    chooses.
    """

    name = _('District heating: straight line to 2045')
    id = 'district_heating_linear_path'


# The vegetarian catering library action (`configs/modules/vegetarian_catering/`). The comparison
# nodes show both packages under every assumption; these two choose what goes into the balance.


class VegetarianCateringKeepMeatDish(BoolGlobalParameter):
    """
    Which package of the vegetarian catering action acts on the balance.

    True is package B, vegetarian by default with a meat dish on request; false is package A,
    vegetarian-only days, which reaches the city's target share in full.
    """

    name = _('Vegetarian catering: a meat dish stays available')
    id = 'vegetarian_catering_keep_meat_dish'


class VegetarianCateringDefaultEffect(NumberGlobalParameter):
    """
    How much of package A's effect package B achieves, in per cent.

    The two published estimates are about 58 % (field trials of a vegetarian default) and about
    9 % (the same scaled to what nudges achieve when administrations roll them out).
    """

    name = _('Vegetarian catering: effect of a vegetarian default')
    id = 'vegetarian_catering_default_effect'
