# Implementing actions that respect the measured history

*Produced by Claude Opus 5.5 on 2026-12-17.*
*Responsible: Jouni Tuomisto.*

**Status:** plan, not started; the decisions in section 4 were made on 17 Dec 2026. It implements sections 4, 5 and 8 of
[`../architecture/actions-and-measured-history.md`](../architecture/actions-and-measured-history.md)
(the design). The opt-in counterfactual (design §6) and plan against actual (§7) are later work
and not part of this plan.


## Summary

Behind a new instance feature, every action:

- leaves the measured years alone, with the same result whether it is connected by an edge or a
  hook; and
- contributes only what it adds after the last measured year `T`, rebased to its own value at `T`.

The feature requires `maximum_historical_year` and switches on
`forecast_after_maximum_historical_year`. Instances migrate one at a time; when all have, the
behaviour becomes unconditional and the feature is removed.


## 1. Where the change goes: in the action, not in each connection

The design asks for one rule applied wherever an action's output enters its target. There are two
places it could live:

- **Per connection**: in `hook_contribution` (`src/nodes/hooks.py`) and in the edge path
  (`Node._get_output_for_target` / `_apply_edge_transforms`, `src/nodes/node.py`).
- **In the action's own output**: in `ActionNode.compute_output`
  (`src/nodes/actions/action.py`), which every action class passes through.

**Proposal: in the action.** `compute_output` already does exactly this kind of work for
`action_delay` (`_delay_effect`, added in `b744a994`). It computes the action's *effect* as the
difference between its enabled and its disabled output, so it works whether the action emits a
delta, a factor or a level, and it leaves historical years alone. The rebase is the same
operation with a different rule for the forecast years. Putting it there means:

- edges and hooks get identical input by construction, which is what the design requires;
- every consumer of the action, including `compute_impact` and the scenario impact nodes, sees
  the rebased effect without changes of its own;
- the action's own chart shows what it contributes from now on. This settles the design's open
  point about the action's chart in favour of the rebased contribution; the plan as made stays
  visible in the action's dataset.

The rebase is **idempotent**: a rebased path is zero (or one) at `T`, so rebasing it again changes
nothing. A parent action that sums rebased sub-actions therefore needs no special case.

### The effect's form

The disabled output gives the effect without knowing the class:

| Form | Effect in year `t` | Rebased output for `t > T` |
|---|---|---|
| Difference (deltas and levels) | `on(t) − off(t)` | `off(t) + e(t) − e(T)` |
| Ratio (factors) | `on(t) / off(t)` | `off(t) × e(t) / e(T)` |

For `t ≤ T` the output is `off(t)`: no effect in measured years.

Which form a metric takes:

- **Ratio** where the action's `no_effect_value` is 1 (multiplicative actions), and for a metric
  that a hook in relative mode consumes: that metric is a share `s` with `off = 0`, so the ratio
  is taken on `1 + s`, giving `(1 + s(t)) / (1 + s(T)) − 1` as in the design.
- **Difference** otherwise.

A class can override the choice with a class attribute where neither default fits. Finding the
relative hooks that consume an action's metric needs a lookup from the action to the hooks on its
targets; `ActionHook` lives on the target today (`Node.hooks`).

### The action classes, one by one

Not every `ActionNode` subclass is an effect on a quantity. Some are switches or carriers of
values (`values.Hypothesis`, `values.ValueAction`, `simple.ParameterAction` are candidates), and
some are outdated and should be retired rather than adapted (paths-data TODO 45–47:
the legacy `gpc.DatasetNode`-based actions, `gpc.SCurveAction`, `DatasetReduceAction2`,
`DatasetDifferenceAction`). **Decided: every class is reviewed on its own** (step 2b), and gets
one of three verdicts:

- **rebase**: the default, no change needed;
- **exempt**: not an effect; a class attribute `rebases_to_measured_history = False`;
- **retire**: its instances move to a current class before they migrate, and the class is
  removed. A retiring class needs no rebase support.

Use in the YAML configs on 17 Dec 2026, as a starting point (database-sourced instances and the
three production regions still to be counted, step 2b):

| Class | Actions | Files |
|---|---:|---:|
| `simple.AdditiveAction` | 372 | 35 |
| `simple.GenericAction` | 241 | 26 |
| `energy_saving.BuildingEnergySavingAction` | 70 | 1 |
| `linear.DatasetReduceAction` | 62 | 11 |
| `linear.ReduceAction` | 34 | 5 |
| `formula.FormulaAction` | 32 | 10 |
| `parent.ParentActionNode` | 26 | 5 |
| `simple.LinearCumulativeAdditiveAction` | 22 | 9 |
| `simple.CumulativeAdditiveAction` | 17 | 8 |
| `gpc.DatasetAction` | 17 | 4 |
| `shift.ShiftAction` | 15 | 7 |
| `simple.ParameterAction` | 13 | 1 |
| `gpc.DatasetAction2` | 11 | 3 |
| `simple.ValueAction` | 9 | 1 |
| `energy_saving.CfFloorAreaAction` | 6 | 2 |
| `values.BudgetingAction` | 6 | 1 |
| `gpc.SCurveAction` | 5 | 3 |
| `linear.DatasetDifferenceAction` | 3 | 2 |
| `energy_saving.EnergyAction`, `gpc.DatasetRelationAction`, `simple.SCurveAction`, `linear.DatasetReduceAction2`, `gpc.DatasetActionMFM` | 2 each | 1–2 |
| `simple.TrajectoryAction` | 1 | 1 |

Defined but not used in any YAML config: `gpc.StockReplacementAction`,
`gpc.DatasetDifferenceAction2`, `simple.EmissionReductionAction`, `simple.GpcTrajectoryAction`,
`simple.AdditiveAction2`, `values.Hypothesis`, `values.PriorityNode`, and the `kpr` module's
action. If the database count finds no use either, they are candidates for removal.

### Delay and rebase together

Apply the rebase after the delay. During a delay, `_delay_effect` holds the effect at its value
in `T`; rebased, that is zero added effect until the delay has passed, which is the intended
meaning ("progress already made is kept but goes no further").


## 2. Steps

Each step leaves `main` working and every instance unchanged until its feature is switched on.

### Step 1. One definition of the last historical year

`_last_historical_year` in `src/nodes/actions/action.py` is a copy of `last_historical_year` in
`src/nodes/hooks.py`, with a comment saying to replace it with an import once hooks are on
`main`. They are. Make it one function, in a module both can import, and use it everywhere `T` is
needed. With the feature on, it returns `maximum_historical_year` and never falls back.

### Step 2. The listing check (paths-data TODO 54)

A read-only command, `check_action_history <instance>…`, that reports per instance:

- actions whose effect is non-zero at or before `T`: these change output when the feature goes
  on (the "restatement" of design §9);
- bindings whose `forecast_from` is at or before `T`;
- bindings whose `forecast_from` equals `T + 1`, or sits on an action's dataset: redundant once
  the feature is on;
- datasets that declare a forecast year, so that projections can be found (step 5);
- the action classes each instance uses, for the review of step 2b.

It is useful before any code changes, and it is the first thing run in each migration (step 7).
It belongs next to `check_identifiers`: safe to run in production.

### Step 2b. Review the action classes

With the counts from the check, including database-sourced instances in all three regions, go
through the classes of section 1 one at a time and record a verdict for each in this plan. A
class to retire gets its own change, moving its instances to a current class, before any of
those instances migrates. Classes still in doubt can be decided when the first instance that uses
them migrates.

### Step 3. The feature and its requirements

In `InstanceFeatures` (`src/nodes/defs/instance_defs.py`): `rebase_actions_to_maximum_historical_year:
bool = False`, with a docstring pointing to the design.

- **Requires `maximum_historical_year`.** Refused at load with a message that names the setting,
  for YAML and database instances alike.
- **Implies `forecast_after_maximum_historical_year`.** In `apply_forecast_defaults`
  (`src/datasets/runtime/base.py`), the new feature joins the condition the existing two features
  already share.
- **Cache keys.** Every node hash includes `Context.instance_hash` (`src/nodes/context.py`),
  whose `timeline` already covers `maximum_historical_year`. The features are not in it; a change
  reaches the hash only through the YAML file's mtime or the database row's
  `cache_invalidated_at`. Add the new feature, and the two forecast features it relates to, to
  `instance_hash`, so that switching it can never serve outputs cached under the other setting.

### Step 4. The rebase

In `ActionNode.compute_output`, after the delay and only with the feature on:

1. Compute the disabled output, as the delay already does (`_compute_disabled_output`); reuse it
   when the delay has computed it.
2. For each metric, choose the form (section 1), compute the effect, and rebuild the output:
   `off` up to `T`, the rebased effect after it. Per cell: join on the dimension columns, as
   `_delay_effect` does.
3. Where the action has no value at `T` (its path starts later), the effect at `T` is the
   no-effect value and nothing is subtracted.

`hook_contribution` keeps its filter on years after `T`. With the feature on it is redundant, but
it keeps hooks right in instances that have not migrated.

**Tests**, in `src/nodes/tests/`:

- the design's example: path 0, −100, −200, −300, measured 920 → contributions 0, 0, −100, −200;
- a factor action, by ratio; a relative hook, by `1 + s`;
- per cell, with a dimension whose categories reach `T` with different values;
- the same action connected by an edge and by a hook gives the same target output;
- delay and rebase together;
- an action whose path starts after `T` is unchanged;
- the classes with the verdict *exempt* are unchanged;
- with the feature off, every output is as before;
- with the feature on and no `maximum_historical_year`, the instance refuses to load.

### Step 5. Action data in holding instances

This step concerns **action data only**. Ordinary nodes such as population are not touched by
the rebase. A projection they read takes its forecast years from `maximum_historical_year` like
any other data, and its description and sources say when the projection was made (design §8).
**Decided: no new dataset flag** for them.

What does have to change is how holding instances treat the data of actions. `hold_inputs_after_maximum_historical_year` cuts every input at
`T` unless the binding or its dataset declares where its forecast begins, and action datasets
declare one today precisely to escape the cut (the action wizard sets it on every dataset it
creates, `src/nodes/graphql/action_wizard.py`). Step 7 removes those declarations as redundant.
Without them, a holding instance would cut every action's future, and nothing would be left to
rebase.

- **With the feature on, an action's own input data is never cut.** An action's data describes
  the future by definition, and the rebase already ignores its values up to `T`.
  `apply_forecast_defaults` needs to know that the binding belongs to an action; today it gets the
  context but not the node.
- **The action wizard** stops setting a forecast year on the datasets it creates.

**Open: other projections in holding instances.** A few datasets that are not an action's still
rely on their declared year to keep their future values: in the configs, a master plan's trend
scenario and the national emission factor projection of the BISKO template. They keep their
declared year for now. That year goes stale like any per-binding `forecast_from` once `T` passes
it. If it causes trouble, the choice is between a marker after all, or letting a holding instance
cut only data it has a balance for.

**Population in BISKO cities is a third case, and works today.** The BISKO population defaults
(`src/frameworks/bisko/defaults.py`) write the municipality's official statistics and the Land
forecasts into `kommune/bevoelkerung`, and set the dataset's declared year to the first year the
source marks as forecast. That year keeps the Land forecast past the cut, and it labels the
statistics as history. It differs from the per-binding `forecast_from` this plan removes: it is
computed from the source each time the defaults are refreshed, not written by hand, so it does not
go stale when an inventory year is added. Leave it as it is.

### Step 6. `maximum_historical_year` in the model editor

A mutation under `instanceEditor`, for example `setMaximumHistoricalYear(year)`, writing
`spec.years.maximum_historical_year` of the draft. For a framework member the years are its own
(template inheritance: "Years remain wholly local"), so the mutation applies there too.

- Refused for a yaml-sourced instance, whose years come from the YAML.
- Validated against the instance's other years (not after the target year; not before the
  reference year).
- The result lists what moves: the number of actions rebased, and of datasets whose label shifts,
  computed with step 2's check, so that the editor can show it before the change is published.

The migration feature itself stays out of the editor: it is temporary and set by modellers.

### Step 7. Migrating an instance

For each instance, in its own change:

1. `check_action_history <instance>`: the list of what will move.
2. Record the outputs: `test_instance <instance> --store` for a yaml-sourced instance;
   the published revision serves as the record for a database-sourced one.
3. Remove redundant `forecast_from` settings; check by hand the ones at or before `T`; remove
   the declared year from projections, and put the date the projection was made in `sources:`
   and the node description (in a holding instance, see the open point of step 5).
4. Switch the feature on.
5. Compare: `test_instance --compare`, or `compare_draft_published` for a database-sourced
   instance. Every difference should be explained by the check of step 1: a double count removed,
   or a measured year no longer changed.
6. Publish, where the instance has been published before.

Start with a development instance that already has `forecast_after_maximum_historical_year`, so
that only the rebase changes, then a database-sourced one, then a framework template.
Templates move their members on the next upgrade, so a template is migrated after a member has
been checked on a copy.

### Step 8. Make it unconditional

When `check_action_history --all` reports no instance without the feature: make the behaviour
unconditional, and remove the feature (accepting and ignoring it in old specs for one release).


## 3. Not in this plan

- **The opt-in counterfactual** (design §6). It builds on step 4: the disabled output in
  measured years becomes `off(t) − r(t)`, with `r` from the action's own evidence. Its own plan.
- **Plan against actual** (design §7), a comparison of the model with a published revision.
- **`T` per target node** (design §9). This plan uses the instance's `maximum_historical_year`
  throughout, which the feature makes mandatory. A per-node boundary would need the rebase per
  connection after all, and is left until a case needs it.
- **Effects that do not persist** (design §9).


## 4. Decisions

Decided on 17 Dec 2026:

1. The feature's name: `rebase_actions_to_maximum_historical_year`.
2. The rebase is in the action, not per connection (section 1), and with it, the action's chart
   shows the rebased contribution.
3. The action classes are reviewed one by one, and outdated ones are retired (step 2b).
4. ~~The name of the dataset flag~~: no flag (decided 17 Dec 2026, step 5).
