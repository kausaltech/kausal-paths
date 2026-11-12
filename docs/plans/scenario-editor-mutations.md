# Scenario mutations in the model editor

*Produced by Claude Opus 5.5 on 2026-11-06; rewritten by Claude Fable 5.2 on 2026-11-12.*
*Responsible: Jouni Tuomisto.*

Status: **steps 1 to 3 are implemented** (12 November 2026); the UI (step 4) is not. The decisions in *Decided* were made in review on 12 November 2026.
*What was built* records where the implementation differs from the design below. The
*Where things stand* section describes the code before step 1.

## Goal

Expert users should be able to create, change and delete scenarios from the model editor,
and set or clear the parameter values a scenario holds. Today scenarios are edited only in
YAML, or by hand in `InstanceConfig.spec`.

The editor's users are climate experts, not programmers. A scenario must therefore be
creatable from a name alone, without typing an identifier.

## Where things stand

- `src/nodes/graphql/editor.py` declares `createScenario`, `updateScenario` and
  `deleteScenario`. All three raise `Scenario mutations not yet implemented`. Their inputs
  predate the rest of the editor: they take `instance_id` arguments, `kind` is a free string
  and `parameter_overrides` is untyped JSON. The UI calls none of them.
- `setInstanceParameter(parameterId, value, scenarioId, reset)` on the instance editor
  already sets one scenario's value for one parameter
  (`nodes.parameter_values.set_scenario_parameter`). It validates with `parameter.clean()`,
  refuses framework-owned parameters and stores only real deviations.
- A scenario has no UUID. Its `id` is its identity.
- The runtime finds the special scenarios by identifier, not by `kind`. About eight call
  sites read `context.scenarios['baseline']`. The loader derives `kind` from the id when the
  spec gives none (`_snapshot_scenarios` in `instance_loader.py`).
- On a template-derived instance, `spec.scenarios` mixes two things. An entry whose id
  matches a template scenario is a parameter override only: `compose_instance_spec`
  (`src/nodes/template_spec.py`) reads its `param_values` and `parameter_types` and ignores
  the rest, and `InstanceModelSpec.local_scenario()` creates it with an empty name. An entry
  with a new id is a scenario of its own.

### What refers to a scenario today

| Reference | Where | Names |
|---|---|---|
| The baseline, by the literal `'baseline'` | `context.py`, `node.py`, `actions/action.py`, `excel_results.py`, `calc.py`, `simple.py` (`FixedScenarioNode`), `compute_instances`, `test_instance` | always `baseline` |
| `output_with_scenario(node, 'id')` in formulas | `configs/nzc.yaml`, `modules/fair_share/objections.yaml` (2), `modules/fair_share/emissions_trading.yaml` | `'baseline'` in all four |
| `scenario_impact_reference` on `ScenarioImpactNode` | the class is used once (`modules/moral_argumentation/value_weights.yaml`); the parameter is never set | falls back to `baseline` |
| `historical_actions_scenario_id` on `ActionWithHistoryNode` | no config uses the class, and no scenario `historical_actions` exists | nothing |
| Page blocks | `scenario_id` in `src/pages/blocks.py` | any |
| Visualization `scenarios` lists | `visualizations.py`, `metric_gen.py` | any |
| Visitor session | active scenario and custom base, `src/params/storage.py` | any |
| Template override entries | matched by id in `compose_instance_spec` | template scenarios |
| Public API | `activateScenario(id)`, `model(scenario:)`, `ScenarioType.id` | any |

The scenario id is also used as a plain string that must be unique within the instance:
the category id of the scenario dimension in `metric_gen.py`, the key in provenance paths
(`scenarios/<id>/param_values/<parameter>`) and the file name in `test_instance` output.

Every reference from inside the model (the first four rows) means the baseline. The ability
to name an arbitrary scenario there is unused.

### What the production databases hold

Checked on 12 November 2026 against that day's backups of the three regional databases.

- **`output_with_scenario`:** one database-sourced node, `electricity_consumption_ratio` in
  `cork-nzc`, which has never been published. No published revision contains the function.
  Every other use reaches its instance through YAML.
- **`ScenarioImpactNode`:** one database-sourced node, in `equalia`, also unpublished.
  `ActionWithHistoryNode` and `FixedScenarioNode` appear nowhere.
- **Scenario identifiers:** every baseline is called `baseline` and every progress-tracking
  scenario `progress_tracking`. No scenario is called `bau`. The default scenario is called
  `default` except in `mainz-bisko` (`zielpfad_2045`, published) and `sedona` (`baseline`).
  Nothing else in those two instances names the identifier: no node spec and no page.

## Decided

1. **Special scenarios are reached by role.** `kind` is the role. Code asks the context for
   the scenario holding a role and never looks one up by a literal id.
2. **Scenarios get UUIDs,** persisted in the spec.
3. **The human-readable identifier becomes optional, and the editor never asks for one.**
   A scenario created in the editor has none, and `str(uuid)` stands in wherever a unique
   string is needed. Existing scenarios keep the identifier they have.
4. **A scenario with a role has a fixed identifier, the role's name.** What a scenario is
   called for people is its `name`. The default scenarios with another identifier are
   renamed to `default`.
5. **`output_with_scenario(node, 'baseline')` becomes `baseline_values(port)`,** with no
   scenario argument. It can be generalized if another scenario is ever needed.
6. **`scenario_impact_reference`, `ActionWithHistoryNode` and `FixedScenarioNode` go.**
   `ScenarioImpactNode` always compares against the baseline.
7. **`copyFrom` is a convenience.** It copies values at creation, and the relationship is
   not kept.
8. **Parameter values are set with `setInstanceParameter`,** not through scenario update.
9. **A reference to a scenario may hold an identifier or a UUID.** Page blocks and
   visualizations use the fixed identifier for a scenario with a role, so that a block
   naming `baseline` still works in a copy of the instance.
10. **The default scenario cannot be changed to another one** in this version. It decides
    which scenario a visitor lands in, and on a template-derived instance it also carries
    the municipal defaults. Revisit if the need appears.
11. **`actual_historical_years` leaves the scenario** (see below).

## Design

### Roles

| Role (`kind`) | How many | In the spec | Identifier |
|---|---|---|---|
| `default` | exactly one | yes | `default` |
| `baseline` | at most one | yes | `baseline` |
| `progress_tracking` | at most one | yes | `progress_tracking` |
| `custom` | exactly one | no: the loader creates it for each request | `custom` |
| none | any number | yes | none if created in the editor; kept if it has one |

`Context` gets one accessor, `scenario_for(kind)`, returning the scenario or `None`, with
`get_default_scenario()` kept as the non-optional form for the default. All the call sites
in the first row of the table above move to it.

The spec validates the counts when it is constructed, so a second baseline is an error at
save time and not a surprise at run time.

An instance may have no baseline. `hollywood` and `sedona` have a single scenario, which
is the default by its flag and was the baseline only by being called `baseline`. Renamed to
`default`, it holds one role, and those instances have no baseline. Code that needs the
baseline already has to handle its absence (`generate_baseline_values` returns early).

The inference of `kind` from the id moves out of the loader. A snapshot upgrader writes the
kind explicitly into stored specs, and the YAML parser does the same for YAML-sourced
instances (`default: true`, and the ids `baseline` and `progress_tracking`).

### UUID and identifier

`Scenario` gains `uuid` and its `id` field becomes optional:

- `uuid` is required and stored. The YAML parser derives it as it does for action groups
  (`_uuid_from_identifiers(['scenario', id])`), so it is stable across parses. A snapshot
  upgrader assigns one to every scenario in a stored spec. It is never generated at load.
- `identifier` is optional. A scenario with a role always has one, set by the role. The
  mutations neither accept nor change an identifier, so there is no uniqueness check and no
  rename to handle. Identifiers that exist today (`additional_actions`, `mp100_kwp`) came
  from YAML and stay.
- A scenario without an identifier is known by `str(uuid)` wherever a string is needed.
  `ScenarioIdentifier` gets a pattern of its own that allows hyphens (`^[a-z0-9_-]+$`); the
  ban on them was a YAML naming convention, and nothing that consumes the id depends on it.
- `context.get_scenario(ref)` resolves an identifier or a UUID, so a scenario that has both
  is found by either.

The public API keeps `ScenarioType.id` as that string and adds `uuid`. Editor mutations
select a scenario by `uuid`.

A scenario chooser in a page block stores the identifier for a scenario with a role and the
UUID for any other. Existing stored identifiers keep resolving. One thing follows for
copies: a copy is the export rekeyed to new UUIDs, so `copy_instance` has to repoint scenario
UUIDs held in page bodies, as it already repoints node references. Role identifiers need no
repointing, which is the reason for preferring them.

### `actual_historical_years`

The field is on `Scenario` but is not a property of a scenario. No YAML config and no
database spec sets it. The only value that ever reaches the API is derived:
`get_actual_historical_years()` returns `context.measure_datapoint_years` for the
progress-tracking scenario, which is the years that have framework `MeasureDataPoint` values
in this instance. Its only readers are the progress-tracking components of the public UI,
which intersect it with `measureDatapointYears` on each metric.

So it is a fact about the instance's observed data, read through a scenario. The plan:

- the stored field is removed from `Scenario` in the spec change of step 2, and the editor
  does not expose it;
- the instance gets a field of its own for the observed years;
- `ScenarioType.actualHistoricalYears` stays, derived as now and marked deprecated, until
  the UI reads the instance field.

### Template-derived instances

The override entries move out of `spec.scenarios` into their own list:

```python
class ScenarioOverride(BaseModel):
    scenario: UUID                      # the template scenario
    param_values: dict[ParameterGlobalId, Any]
    parameter_types: dict[ParameterGlobalId, str]
```

`spec.scenarios` then holds only the scenarios this instance defines, and `Scenario.name` is
required again. The rules follow from the split:

- create, update and delete apply to local scenarios only;
- a template scenario accepts `setInstanceParameter` and nothing else;
- hiding or renaming a template scenario locally, if it is ever wanted, becomes an optional
  field on the override.

### `baseline_values(port)`

The formula function returns the output arriving at the named input port, computed under the
baseline scenario. It replaces `output_with_scenario`, which is removed.

- The four YAML uses are rewritten.
- The one database-sourced use, in `cork-nzc`, is brought over with
  `sync_instance_to_db cork-nzc` in the same deployment. That instance has no published
  revision, so visitors see its draft, and the node fails between the deployment and the
  sync. A snapshot upgrader is not worth writing for one unpublished node.
- It must apply the edge's transformations as `get_output_pl_for_scenario(target_node=self)`
  does today. `Node.get_baseline_values()` caches the untransformed output, so check before
  reusing that cache.

Two properties of the current behaviour carry over and need a decision of their own, not
here: the baseline run keeps the visitor's own edits that the baseline does not name
(`Scenario.override()` is not isolated), and the dependency on the baseline is not visible
in the graph.

### Mutations

All three live under `instanceEditor(instanceId)` and follow the action-group pattern:
`gql_change_operation`, `refresh_from_db(fields=['spec'])`, edit a copy of the list, persist,
`record_change` with `target_uuid`, invalidate the draft runtime. A change goes to the draft
and is public after the instance is published.

```graphql
createScenario(input: CreateScenarioInput!): CreateScenarioPayload   # Scenario | OperationInfo
updateScenario(id: UUID!, input: UpdateScenarioInput!): UpdateScenarioPayload
deleteScenario(id: UUID!): OperationInfo
```

| Mutation | Input | Rules |
|---|---|---|
| `createScenario` | `name`, `id?` (UUID), `description?`, `kind?`, `allActionsEnabled`, `isSelectable`, `copyFrom?` (UUID) | `kind` is `baseline`, `progress_tracking` or absent, and a role already held is refused. A role sets the identifier; otherwise there is none. `copyFrom` copies the source's named values from the effective spec, so the copy stays sparse. |
| `updateScenario` | `name`, `description`, `allActionsEnabled`, `isSelectable`, each a `Maybe` | `kind` and the identifier cannot be changed. A template scenario is refused. |
| `deleteScenario` | | Refused for the default scenario and for template scenarios. Refused while a page block or a visualization refers to it, with the list. |

Further rules:

- `name` and `description` are written for the request's locale with `_merged_i18n_string`,
  as action group names are. The other languages are kept.
- The mutations return the scenario from the rebuilt draft runtime. `ScenarioType` has
  fields that need a context (`isActive`), and this also shows that the model still loads.
- An instance whose spec has no scenarios runs on a `default` scenario the loader invents.
  `createScenario` writes that default into the spec first. Otherwise the new scenario would
  be the only one and the instance would fail to load.
- Deleting the baseline is allowed when no node uses `baseline_values` and no
  `ScenarioImpactNode` exists. The check is a search for the function and the class, not for
  an id.
- `UpdateScenarioInput.parameter_overrides` is removed.

`setInstanceParameter` keeps its `scenarioId` string argument and gains resolution by UUID
through the same lookup. Its `next(...)` without a default on non-template instances becomes
a validation error.

## Order of work

Each step can be merged on its own.

1. **Roles.** `Context.scenario_for`, the call sites, `baseline_values`, the YAML rewrites,
   removal of the unused classes and the parameter. No spec change; `cork-nzc` is synced
   on deployment. `test_instance --compare` over all instances must show no change.
2. **Spec change,** one snapshot version: `uuid`, optional identifier, explicit `kind`,
   removal of `actual_historical_years`,
   the identifier `default` for the default scenario, `scenario_overrides`, the role-count
   validation, and the upgrader for all of them. The same rename goes into
   `mainz-bisko.yaml`, `mainz-dev.yaml`, `hollywood.yaml` and `sedona.yaml`. `mainz-bisko`
   is published, so it needs publishing again afterwards.
   `compose_instance_spec` and `set_scenario_parameter` move to the override list.
   `sync_instance_to_db --all-db`, then `test_instance`.
3. **Mutations and tests.**
4. **UI.**

## What was built

Steps 1 and 2, on the branch `feat/scenario-roles`. The current state is described in
[`docs/architecture/scenarios.md`](../architecture/scenarios.md), *Identity and roles*.

Where it differs from the design above, or adds to it:

- **Migration `nodes.0091_scenario_identity`** rewrites the drafts and also every published
  revision, and restamps the template hash that a dependant's revision records. The change
  alters a template's content, so leaving revisions to be upgraded on read would have broken
  every template pin.
- **A scenario's UUID is derived** as `uuid3(instance uuid, 'scenario:<identifier>')` by the
  YAML parser, by the migration and for the default scenario of a spec that declares none.
  So a sync from YAML after the migration keeps the UUIDs.
- **`parameter_types` is on `ScenarioOverride` only.** It was never written for an instance's
  own scenarios.
- **A copy mints new scenario UUIDs.** The UUID fields are marked `Identity('scenario')` and
  `Ref('scenario')`, so `import_instance_copy` rekeys them like any other entity. This is
  what makes repointing page references necessary in step 3.
- **The legacy `overrides` container** (pre-v13) can no longer be read by `InstanceModelSpec`
  itself, because resolving its scenario identifiers needs the template.
  `upgrade_scenarios_v20` folds it in. No stored spec or revision in the regional databases
  has one. Migrations 0082 and 0083, which run today's classes on old data, call the upgrade
  first.
- **The observed years have no field on the instance yet.** `Scenario.actual_historical_years`
  is gone from the spec, and `ScenarioType.actualHistoricalYears` is derived and marked
  deprecated. See *Observed years* at the end.
- **`baseline_values` does not use the baseline-values cache.** It evaluates through the edge
  to the formula node, as `output_with_scenario` did.

Step 3, the mutations, as designed, with these additions:

- **Every refusal comes back in the payload** as `OperationInfo`, not as a GraphQL error.
- **`allActionsEnabled` is optional on create** and defaults to the flag of the scenario
  copied from. A copy also names the `enabled` value of each action its flag would switch
  the other way, which is what makes a copy of the default scenario compute the same.
- **A copy of the default scenario leaves out what the default names,** since those values
  are every scenario's starting point already.
- **On an instance that follows a template, a copy is refused** when it would take a value
  the framework controls, naming the parameters. A local scenario cannot set those.
- **`allActionsEnabled` is refused on the default scenario,** where nothing reads it.
- **References by UUID follow a copy of the instance:** in node visualizations when the
  export is rekeyed, and in page blocks in `copy_instance`.
- **The reference check before a delete** reads the instance's pages as they are live. A
  reference that exists only in an unpublished page draft is not seen.

Consequences to know about when deploying:

- **`hollywood` and `sedona` lose their baseline.** Their single scenario is now `default`
  only, so baseline values are not generated and metrics carry no baseline series. It was
  identical to the default series.
- **The renamed default scenarios get a new translation unit.** The translated names are in
  the spec and are not affected. The instance-translation pipeline addresses a scenario's
  name by its identifier, so for `mainz-bisko`, `mainz-dev`, `hollywood` and `sedona` the next
  extraction emits the default scenario's name under a new path, with its existing
  translations, and a bundle exported before the rename no longer matches that unit.
- **A visitor's stored custom base** that names a renamed default falls back to the default
  scenario, which is the same scenario.
- **`cork-nzc`** needs `sync_instance_to_db cork-nzc` in the deployment of step 1.
- **`mainz-bisko`** needs publishing again only if its YAML is synced; the migration already
  rewrote its live revision.

Verified on copies of the German and US regional databases from 12 November 2026:
`test_instance --compare` against outputs stored from the code before step 1 shows no
difference in any instance once the renamed scenarios' reference files are renamed, and
`compare_draft_published` reports the published instances identical.

## Tests

With `PathsTestClient`, on a plain database-sourced instance and a template-derived one:

- create, update and delete round trip, with the change log entries;
- create from a name alone: the scenario activates, appears in a scenario-comparison
  visualization and survives an export and import;
- `copyFrom` copies effective values, including template ones, and a later change to the
  source does not reach the copy;
- refusals: a second baseline, kind `default` or `custom`, deleting
  the default scenario, deleting a scenario a page block names, any change to a template
  scenario, any change while the instance is locked;
- `setInstanceParameter` on a scenario created through `createScenario`, by UUID;
- the upgrader: a stored v19 spec with an inferred baseline, an override entry and a default
  scenario under another identifier loads to the same outputs.

## Open questions

1. **Reordering.** The order of `spec.scenarios` is the order of the scenario selector, and
   a scenario created in the editor is appended. Moving one needs a mutation, which could
   take `previousSibling` / `nextSibling` as the action-group mutations do.
   *Recommendation:* after the first version.

## Observed years: a separate piece of work

Decided on 12 November 2026: the observed years get no field on the instance. Whether a value
was observed is provenance of the value, and it belongs with the qualifiers that already travel
with values (`src/common/qualifiers.py`, [`metric-dataframe.md`](../architecture/metric-dataframe.md)).

- Today the per-metric years come from `Node.get_measure_datapoint_years()`, a walk up the
  input graph that skips action nodes and two hard-coded node ids. Its own `FIXME` asks for a
  "datapoint metadata" column.
- The flags it reads, `ObservedDataPoint` and `FromMeasureDataPoint`
  (`src/frameworks/datasets.py`), are dropped where the values leave the dataset node
  (`src/nodes/gpc.py`). Turning them into a qualifier there lets the existing propagation carry
  them, and each node's output then says which years have observed cells.
- The built-in `reported` qualifier is not the same thing: a provider default counts as
  reported. This needs a qualifier of its own, or a provenance with more than two states
  (observed, default, interpolated).
- An instance-wide set of years, if something needs one, belongs to a materialized form of the
  instance: regenerated when something it depends on changes, and stored with a published
  revision. The stored submission indicators follow that pattern. Here the trigger must include
  data writes, because a city entering a data point changes the observed years without changing
  the model.

Until that exists, `ScenarioType.actualHistoricalYears` stays, derived as before and deprecated.
It needs a plan of its own.
