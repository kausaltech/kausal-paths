# Actions and the measured history

*Produced by Claude Opus 5.5 on 2026-12-17.*
*Responsible: Jouni Tuomisto.*

**Status:** design, agreed in principle on 2026-12-17; not built. Sections 3, 4 and the
per-instance migration (section 8) are decided. The open points are in section 9.

An action is planned with a path of effects: zero in the year it was planned, growing towards a
target year. Every year a new inventory year is measured, and part of that path moves from the
future into the measured past. This document says what an action does with the part of its path
that has become history, for edges and hooks alike.


## 1. The example

An action planned in 2024 to cut an activity of 1000 MWh a year by 100 MWh each year:

| | 2024 | 2025 | 2026 | 2027 |
|---|---:|---:|---:|---:|
| Action's path `a(t)` | 0 | −100 | −200 | −300 |
| Plan, without the action | 1000 | 1000 | 1000 | 1000 |
| Plan, with the action | 1000 | 900 | 800 | 700 |

In 2026 the 2025 inventory arrives: **920 MWh** were measured. What are 2025 and the following
years now, with the action and without it?


## 2. What the model cannot tell

The 20 MWh between the planned 900 and the measured 920 has two explanations that the total cannot
separate:

- the activity without the action rose to 1020, and the action delivered its 100; or
- the activity stayed at 1000, and the action delivered only 80.

A Bayesian model would split the difference by the uncertainty of each part (a Kalman filter). A
deterministic model can make the same split with a fixed share, but that share is an assumption,
not a finding. Only evidence about the action itself can settle it: what was actually done
(buildings renovated, boilers replaced), deemed savings per measure, or meters on the action's
own objects. Without such evidence, the gap is unattributed.


## 3. What "action off" means

The choice behind every option is what it means to switch off an action whose effect is partly in
the measured history:

1. **"Not continued from now."** The history is what was measured, whether the action is on or
   off. The action contributes only to the years after the last measured year, and only the
   effect it adds from then on. This answers the planner's question: what do we gain by going on?
   It needs no attribution.
2. **"Never done."** Without the action, the history is the measurement minus the effect the
   action actually had: a counterfactual. This answers the monitoring question: what has the
   action achieved so far? It needs the realised effect, which is what section 2 says the model
   cannot supply on its own.

**Decided:** meaning 1 is the default, because a history that is what happened is the least
surprising. Meaning 2 is available per action, by opting in (section 6).

For an action that adds a fixed amount each year, both meanings give the same path with the
action on. They differ in what is called the path without the action, and therefore in how large
the action's impact is.


## 4. Edges and hooks behave the same

**Decided:** an action never changes a measured year, whether it reaches its target through an
ordinary edge or through a hook ([`action-hooks.md`](action-hooks.md)). How an action is connected
is a modelling choice, made for reasons of graph ownership (edges by default, hooks on template
nodes); it must not change the numbers.

Today the two differ. A hook drops every year up to the last historical year
(`last_historical_year` and `hook_contribution` in `src/nodes/hooks.py`). An edge passes the
action's whole output to the target, so an action whose `forecast_from` was not moved when the
inventory caught up subtracts its effect from a measured year. Neither of them rebases (section 5).

The rule therefore belongs in one place, applied wherever an action's output enters its target:
the hook code and the input handling of the receiving node use the same function. That function
needs to know how the action combines with the target (section 5), which a hook takes from its
mode and an edge from the target's input port or tag.


## 5. Rebasing

### Additive effects

With meaning 1, the last measured year `T` already contains whatever part of the action was
realised. Adding the action's whole path to a forecast that continues from that measurement would
count the realised part twice. The action contributes the change **from `T` onward** instead:

```
contribution(t) = 0                 for t ≤ T
contribution(t) = a(t) − a(T)       for t > T
```

The example after the 2025 inventory, `T` = 2025, with the activity without the action continuing
flat from its measured value:

| | 2024 | 2025 | 2026 | 2027 |
|---|---:|---:|---:|---:|
| Contribution | 0 | 0 | −100 | −200 |
| Without the action | 1000 | 920 | 920 | 920 |
| With the action | 1000 | 920 | 820 | 720 |

The shortfall of 2025 carries forward: 720 instead of the planned 700 in 2027. Whether it should
is a question of the action's form (section 9).

Rebasing needs no edit to the action's data. The dataset keeps the path as planned in 2024, as a
record of the plan; moving `T` moves the zero point. An action whose path starts after `T` has
`a(T) = 0` and is unchanged. `a(T)` is read with the same interpolation as every other year of
the path, and per cell: each combination of categories is rebased by its own value.

### Relative effects

A relative effect is rebased by ratio, so that the factor is 1 at `T`:

```
factor(t) = 1                       for t ≤ T
factor(t) = f(t) / f(T)             for t > T
```

As a share (a hook in relative mode, `s = f − 1`), the same is `(1 + s(t)) / (1 + s(T)) − 1`.
District heating decarbonisation in `configs/modules/heat_transition/` already does this by hand:
its index is the fossil share relative to the share in the city's latest year.

### What rebasing assumes

That the realised effect **persists**: a renovated building stays renovated, and the measured
level carries it forward. This holds for most actions on stocks. For an effect that ends when the
action stops (a campaign that changes behaviour only while it runs), "not continued from now"
would let the activity drift back, and the measured level overstates the path without the action.
Such actions are rare enough to be handled per action; see section 9.


## 6. Opt-in: the counterfactual history

An action may opt in to meaning 2. It then needs a **realised effect** `r(t)` for the measured
years. Three sources, in order of preference:

1. **Evidence about the action**: a dataset of what was done, turned into an effect by the action's
   own chain (number of renovations × saving per renovation).
2. **A hypothesis** about the split of section 2: the share of the gap the action is responsible
   for, with categories such as "the gap is the baseline's" (`r = a`), "the gap is the action's",
   and an even split. This is the fixed-gain version of the Kalman update, made explicit.
3. **The plan itself** (`r = a`), which assumes the action was delivered in full and puts the
   whole gap on the activity without it. Allowed, and the action's description must say so.

The action switched on behaves exactly as in section 5. Switched off, it contributes the reverse
of what was realised, in the measured years and, with the persistence of section 5, after them:

```
off: contribution(t) = −r(t)        for t ≤ T
     contribution(t) = −r(T)        for t > T
```

The example with `r = a` (the plan delivered in full):

| | 2024 | 2025 | 2026 | 2027 |
|---|---:|---:|---:|---:|
| Without the action (counterfactual) | 1000 | 1020 | 1020 | 1020 |
| With the action | 1000 | 920 | 820 | 720 |
| Impact | 0 | −100 | −200 | −300 |

With the action on, the numbers are those of section 5; only the path without it and the impact
change. With meaning 1 the impact in 2027 is −200, the effect from now on; here it is −300, the
effect since the action began.

**This is possible with hooks as well as edges.** Section 4 forbids an action to change the
measured history *with the action on*: that is the measured balance, and it stays as measured in
every scenario where the action is on. The counterfactual is the history *with the action off*,
which is not a measurement, and the shared function of section 4 produces it for either kind of
connection. [`action-hooks.md`](action-hooks.md), *Historical impact*, describes the same thing
for hooks and adds one requirement that applies here unchanged: a quantity that is
back-calculated from measured totals (an intensity per unit) must be held at its measured value
in the counterfactual run, or it re-fits to the same total and the impact disappears.

A scenario that switches off an opted-in action shows a history that is not the measured one. The
UI must say so wherever it shows that scenario's history.


## 7. Plan against actual

Neither meaning answers "are we on track?". That is a comparison of the current model with the
plan as it was made, which the model's own state can no longer show once it has been rebased.

The plan as it was made is already kept: a published revision of an instance is a frozen
snapshot. Comparing the current model with the revision published in 2024 gives 920 against 900
for 2025, and the future paths side by side. The NZP framework's `progress_tracking` scenario
does a narrower form of this for five aggregate quantities, running them on the city's entered
observations ([`nzc-framework.md`](nzc-framework.md)). The general version is a comparison
between revisions, not a scenario. Not designed yet.


## 8. Migrating instances one at a time

### A feature switches the behaviour on

The new behaviour is an instance feature, so that each instance is migrated and checked on its
own (the explicit migration path of [`principles.md`](principles.md), rule 5). A name in line with
the existing ones: `rebase_actions_to_maximum_historical_year`.

- **Off** (the default while instances migrate): today's behaviour. Hooks leave out the measured
  years without rebasing; edges pass the action's whole output.
- **On:** sections 4 and 5, for edges and hooks alike. Hooks change too, since they gain the
  rebase.

Once every instance has been migrated, the behaviour becomes unconditional and the feature is
removed.

Switching it on requires two things, and the feature enforces both:

- **`maximum_historical_year` must be set.** Without it, `T` falls back to the target's last
  non-forecast year. In an instance whose dataset years all count as historical, that can be the
  last year of an action's own path, 2030, and the action then quietly does nothing.
- **It implies `forecast_after_maximum_historical_year`**, in the same way as
  `hold_inputs_after_maximum_historical_year` already does. Dataset years after the boundary then
  count as forecast unless something says otherwise, so the model's boundary and the data's agree.

### Where a forecast begins, and the yearly update

`forecast_after_maximum_historical_year` exists since September 2026 (`InstanceFeatures` in
`src/nodes/defs/instance_defs.py`; the precedence is in `apply_forecast_defaults`,
`src/datasets/runtime/base.py`). The year a binding's forecast begins is taken from, first to
last: a `Forecast` column in the data, the binding's own `forecast_from`, the dataset's declared
year (`DatasetSpec.forecast_from`), and the year after the instance's `maximum_historical_year`.

With both features on, adding an inventory year needs **one change**: `maximum_historical_year`.
A per-binding `forecast_from` has to be remembered on every binding every year, and in a YAML
instance it is out of reach of the model editor. The migration removes them:

| Binding's `forecast_from` | What to do |
|---|---|
| The year after the boundary | Redundant: delete |
| On an action's dataset | Redundant after the rebase, which ignores the action's values up to `T` whatever the binding says: delete |
| At or before the boundary | Check by hand. These are the bindings counted in paths-data TODO 54, and the place where this class of error is today |
| After the boundary, on data that describes the future on purpose | See below |

### Projections: the date in the source, not a forecast label

A population projection, or any other table made some years ago that reaches into the future,
could be marked as forecast in its own data: a `Forecast` column or a declared year. That is the
clean design, and it fails in practice. A Forecast label travels downstream, so a node that
combines a measured inventory with a projection made in 2021 shows the inventory years as
forecast. Cities complain about an inventory graph that shows a forecast where they expect
history, and they cannot trace which input upstream made it so. An old projection would make
their inventories look stale for as long as it stays in the model.

**So a projection is not marked as forecast in its data.** The instance boundary decides the
label, as for any other dataset: the projection's values up to `maximum_historical_year` count as
history, and later ones as forecast. That the earlier values are projected rather than measured is
recorded where a reader looks for it:

- in the dataset's `sources:` metadata, with the date the projection was made, and
- in the description of the node that uses it, in plain words ("population from the 2021
  projection of the statistics office").

**One consequence for `hold_inputs_after_maximum_historical_year`.** That feature cuts every
dataset off at the boundary and holds its last value, except datasets that declare where their
forecast begins. Action datasets declare a year today to escape the cut. With the feature on, an
action's own input data is never cut instead, since it describes the future by definition; no
new dataset setting is needed (decided 17 Dec 2026). The few other projections that a holding
instance must keep beyond the boundary keep their declared year for now; see the implementation
plan, step 5.

### The boundary in the model editor

`maximum_historical_year` becomes the one setting a city changes every year when it adds data.
It is read-only in GraphQL today (`InstanceType.maximum_historical_year`), as are the instance
features and the dataset's declared forecast year. The migration feature can stay in the spec:
it is temporary and set by modellers. `maximum_historical_year` should be editable in the model
editor, with a warning about what moves when it changes: every action is rebased, and every
dataset's label shifts by a year.


## 9. Open points

- **The shortfall.** An action stated as a path of amounts carries a shortfall forward (720
  instead of 700). An action stated as a target value (`DatasetReduceAction`: reach 500 MWh by
  2030) re-plans from the measured level and catches up. Both are legitimate, and each action
  should be stated in the form that matches what the city decided. Whether that needs more than
  the choice of form is open.
- **Which year is `T`.** The feature requires `maximum_historical_year` (section 8). Today the
  hooks use it, or else the target's last non-forecast year. A node whose data ends earlier than the instance's (a sector
  with an older inventory) has forecast years before the instance boundary, and an action would
  then skip them. The target node's own last measured year is the better choice, and is how the
  Forecast flag is already treated (each node has its own boundary). To decide when building.
- **Effects that do not persist** (section 5): an action-level flag, or a modelling pattern in
  which the action's chain carries its own decay.
- **Restatement** (the check for each instance before its feature goes on, section 8).
  Rebasing changes the output of every existing action whose path has a non-zero
  value at `T`: it removes a double count that is there today. Before switching it on, list those
  actions (paths-data TODO 54 counted 106 bindings with `forecast_from` at or before the boundary,
  as a lower bound) and compare outputs before and after with `test_instance --compare` and
  `compare_draft_published`.
- **The action's own chart.** The action's node shows its path as planned; the impact the UI
  reports is rebased. Whether the action's chart should show the rebased contribution, or both, is
  a question for the UI. The implementation plan proposes the rebased contribution, because the
  rebase happens in the action's own output.


## Related

- [`../plans/actions-measured-history-implementation.md`](../plans/actions-measured-history-implementation.md):
  the implementation plan for sections 4, 5 and 8.
- [`action-hooks.md`](action-hooks.md): hooks, and *Historical impact*.
- [`action-design.md`](action-design.md): what an action emits and where it attaches.
- [`scenarios.md`](scenarios.md): the baseline and progress-tracking roles.
- paths-data `docs/TODO.md` item 54: actions whose `forecast_from` goes stale when the inventory
  catches up.
