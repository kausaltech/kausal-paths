# Actions acting on nodes (hooks)

An action can *act on* any node. The node computes exactly as it would
without the action, and the action's output is added to that result before it
reaches the node's consumers. In the code the connection is a **hook**; in the
UI and in modeller-facing text it is "the action acts on the node".

The problem this solves: a municipality inheriting a framework template (BISKO)
wants to connect its own measures to nodes the framework owns. Adding an input
to a framework node changes the framework's calculation, and would need an
explicit port on every node a measure might plausibly affect. A hook changes
neither: the framework node's own calculation stays intact, and the hook
belongs to the action, so the instance does not need to own the node.

## Semantics

In graph terms, a hooked output behaves like an extra additive node spliced
into the target's outgoing edges:

```
target.out ──► Σ ◄── action.out
               Σ ──► (the target's consumers)
```

At runtime there is no such node: `Node._get_output_pl()` applies the hooks
after `compute()`, see `nodes/hooks.py`. The rules:

1. **Additive only.** A contribution is an amount in the target's unit and
   dimensions, or a shift between categories that sums to zero. Multiplicative
   effects are not supported: with several actions on one cell they compound,
   and the cross term belongs to no action, so no action's impact is its own.
2. **Every hook on a node sees the same un-hooked value.** Hooks do not chain.
   Effects add up, their order does not matter, and each action's effect is
   exactly its own output.
3. **Balance years are never touched.** Contributions enter only years after
   the instance's last historical year (`maximum_historical_year`, or the
   target's last non-forecast year when that is unset). An action's historical
   values are the realised part of the measure. They are kept, not treated as
   an error, for the historical-impact view below.
4. **A relative effect is a share of the un-hooked value.** A hook with
   `mode: relative` (`hook_mode: relative` in YAML) takes the action's output
   as a dimensionless share, −0.3 for −30 %, and multiplies it with the
   target's un-hooked value where the hook is applied. The action can then be
   any class; an `AdditiveAction` reading a path of shares from its own
   dataset is the usual one. An action may also do the conversion itself. It
   can read the
   un-hooked value of a node it acts on (`Node.get_base_output_pl()`) and turn
   a relative effect into the amount it adds. `formula.FormulaAction` does this
   by name: in its formula, the identifier of the node it acts on stands for
   that node's un-hooked value, e.g.
   `district_heating_emissions_predominant_variant * (factor - 1)`. Either
   way, because of rule 2, two −20 % changes remove 40 % of the un-hooked
   value, not 36 %.

A relative effect needs a hook. An action wired in through an ordinary edge
would have to read the output of the node it feeds, which is a cycle unless the
node is split in two.

A hook is part of the action's spec (`ActionConfig.hooks`, see `ActionHookDef`),
never a binding on the target: the target's `input_nodes`, input ports and
bindings are unchanged. For graph purposes it counts as an edge from the action
to the target: `context.node_graph` contains it (cycle detection, downstream
traversal, impact paths), `get_upstream_nodes()` follows it, and a node's cache
hash includes the hashes of the actions acting on it, so toggling an action
invalidates the target and everything downstream.

A hooked node has two hashes and two cache entries: its own (base) output, and
its effective output (base plus hooks). An action reading the base hashes
against the base hash, the effective hash includes the action, so the two never
recurse; modifying the target invalidates the actions reading it. Reading the
base adds no edge to `node_graph`, so it is not a cycle. Disabled actions
contribute nothing.

## YAML

An entry in the action's `output_nodes` marked `hook: true`. The dimension
options are those of an ordinary edge; `tags` are rejected.

```yaml
- id: kwp_waermewende
  type: simple.GenericAction
  unit: MWh/a
  output_nodes:
  - id: final_energy_use
    hook: true
    to_metric: energy        # only when the target has several outputs

- id: zp_fw_erdgas_heizoel_ausstieg
  type: formula.FormulaAction
  quantity: emissions
  unit: kt_co2e/a
  input_datasets:
  - id: mainz/zielpfad_fernwaerme   # a path of factors, 1 = no change
    tags: [factor]
  params:
  - id: formula
    value: district_heating_emissions_predominant_variant * (interpolate(factor) - 1)
  output_nodes:
  - id: district_heating_emissions_predominant_variant
    hook: true
```

For an action with several output metrics, `metrics: [one_metric]` names the
one that acts.

## Verified on Mainz

Rewiring `kwp_waermewende` from an input of `final_energy_use` to a hook gives
identical `final_energy_use` and `net_emissions` (to floating-point precision)
with the action enabled and disabled; the action's impact on `net_emissions`
is unchanged. Rewriting the multiplier action `zp_fw_erdgas_heizoel_ausstieg`
as the `FormulaAction` above is equally exact, target, `net_emissions` and
impact alike. The formula's `interpolate(factor)` does what `GenericAction`
did implicitly: it fills the years between the path's support years. The
verification ran with the dataset flag `interpolate: true`, which uses the same
implementation. Where the `zielpfad_*` scenarios
enable two multiplier paths on the same cell, they compound today; as hooks
they add, and the overlap becomes visible.

## In the instance editor

GraphQL, under `instance { editor }` and `instanceEditor`:

- `editor.hooks` lists every hook with both ports resolved and its `mode`; an
  action's spec carries the same in `typeConfig.hooks`.
- `editor.actionHookTargets` lists the output ports an action of this instance
  may act on, each with its quantity, unit and, on request, its dimensions and
  the categories its output actually has (asking for those computes the node).
- `nodeEditor.addActionHook` and `deleteActionHook` add and remove a hook of an
  action. A hook is refused from a node that is not an action, on itself, on a
  port that does not exist, twice, where it would close a cycle, or where the
  shapes do not fit: the same dimensions, and a unit the target's can take, or
  no unit for a relative hook.

### Creating an action

`instanceEditor.createAction` creates an action from its effects in one step, or
nothing. Each effect names:

- **its target**, which also says how it connects. `outputPort` is a hook on that
  port. `additiveInputOf` is an ordinary edge into a node's additive input, in
  every year, as `createActionOnNodes` makes it; that mutation remains until the
  model editor has moved to `createAction`.
- **its mode.** `ABSOLUTE` is an amount in the target's unit, `RELATIVE` a share
  (only with `outputPort`).
- **its source.** By default a dataset the action owns, optionally narrowed to
  some of the target's categories; or an existing instance dataset or node.
- **its values**, for a new dataset: a target value for one year or a whole
  series. Giving a target value and giving a series are the same thing; only
  the cells differ.

The action is an `AdditiveAction` with one output port per effect, in the
target's unit and dimensions, or without a unit for a share. Its dataset gets a
zero in the start year (by default the last historical year) and the values
given. The binding interpolates between them and holds the last one; with a
hook it does not fill backwards, since a hook never touches history. The
dataset declares `forecast_from`, the year after the start year, so its future
values survive `hold_inputs_after_maximum_historical_year`.

Later changes to the numbers are ordinary edits of that dataset
(`editor.dataset(id)`). Deleting the action deletes its hook, its input
selections and its dataset. That is not recoverable, except by reverting the
whole draft to the published revision.

### Where an action may act

An instance's own nodes take hooks freely. A node it inherits from a framework
takes them only where the template says so, with `action_hooks: true` on the
node (`NodeSpec.action_hooks`). A template has hundreds of nodes and an action
makes sense on few: not on an emission aggregate, a data-quality figure, a
presence check or anything that only reports. In `bisko-base` the open nodes
are `final_energy_use_corrected`, `transport_energy` and
`end_energy_emission_factors`.

A node an action acts on must reach into the forecast. Where the target has no
value in a year, an absolute contribution becomes the whole value there, and a
relative one adds nothing.

The marker belongs to the template, so a release can close a node, remove it or
remove one of its ports. A hook that no longer holds is then a composition
error, as a stale binding is (`template_graph._drop_invalid_hooks`): the draft
still loads, the action remains without that effect, the municipality cannot
publish until it is resolved, and `deleteActionHook` removes the stored hook.

## Not built yet

- **Drawing hooks in the model editor.** The canvas does not show them (the
  planned gesture: drag from an action's output port onto another node's output
  port).
- **Sum-to-zero outputs.** Shift-type outputs such as
  `transport_energy_shares` could declare that contributions must sum to zero
  across a dimension.
- **Historical impact.** The measured history already contains a realised
  measure, so its impact is the difference to a counterfactual history without
  it: `observed − contribution`, the mirror image of the forecast
  (`baseline + contribution`). One hook serves both: its future part is added
  to form the with-action path, and its past part is subtracted to form the
  without-action history, which never replaces the balance. Before this can be
  built, calibrated nodes need marking. A per-unit intensity back-calculated
  from observed totals ("measured street-lighting electricity / number of
  luminaires") must be held at its observed value in the counterfactual run.
  Otherwise it re-fits to the same measured total and the impact vanishes.
  The terminology is measurement and verification (IPMVP): avoided energy use
  against an adjusted baseline; deemed vs measured, gross vs net savings.
  [`actions-and-measured-history.md`](actions-and-measured-history.md) places
  this in the general design, for edges as well as hooks: the counterfactual is
  opt-in per action, and by default an action's measured years are left alone
  and its future is rebased to the last measured year, which hooks do not do yet.
