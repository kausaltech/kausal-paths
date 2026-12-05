# Binding dimension check: empty dataset columns in multi-metric datasets

*Produced by Claude Opus 5.5 on 2026-12-05.*
*Responsible: Jouni Tuomisto.*

This document records which checks were added for dataset bindings that leave dataset
dimensions unaccounted for, why they were added, and when to remove them. **They are a
stopgap.** If we decide that every dataset carries only the dimensions all of its metrics
use, these checks find nothing by construction and should be deleted (see
[When to remove it](#when-to-remove-it)).

## The problem

A multi-metric dataset carries every dimension that any of its metrics uses. For a metric
that does not use one of them, the column is empty (null in every row). A binding that
reads that metric still has to account for the column: drop it, select from it, sum over
it, or use it.

The YAML and database paths treat an empty column differently:

* **YAML instances.** The loader learns from the DVC data which columns each metric leaves
  empty (`absent_key_columns`) and trims them from the binding's structural shape. At
  runtime the empty column disappears as a side effect of other transformations. Nothing
  is reported, and the model computes correctly.
* **Database-sourced instances.** The structural check sees the dataset's whole schema,
  because the database records no per-metric empty columns. A leftover column contradicts
  the node's declared input dimensions. The model editor then refuses to publish, with
  "Dimensions {…} contradict {…}". At runtime, an all-null column can also crash the
  wide-format round trip.

So an instance can be clean as YAML and fail as soon as it is synced to the database and
someone tries to publish it. King County hit this on 2026-12-04. The production publish
had three blockers (`fleet_turnover_rate`, `liquid_fuel_emission_factor`,
`electricity_emission_factor`), and all three were fixed by explicit
`filters: - column: <dimension>` drops in the YAML.

The fix that holds on both paths is to drop every empty column explicitly in the binding:

```yaml
input_datasets:
- id: king-county/on_road_wedge_mechanisms
  column: fleet_turnover_rate
  filters:
  - column: action
  - column: policy_level
```

Dropping a column the metric leaves empty changes no output.

## What was added

| Piece | Where | When it runs | Fails on |
|---|---|---|---|
| The check | `src/nodes/constraints/binding_dimensions.py` (`check_graph`) | Called by the three below | — |
| Command-line tool with `--fix` | `tools/check_binding_dimensions.py` | By hand | Findings (exit 1); load errors (exit 2) |
| Pre-push hook | `check-binding-dimensions` in `.pre-commit-config.yaml` | `git push`, when the push changes a YAML under `configs/` | Findings in any instance whose include chain contains a changed file |
| `test_instance` problem kind | `binding_dimension_finding` in `src/nodes/management/commands/test_instance.py` | `manage.py test_instance` (by hand; not in CI) | With `--compare`, a new finding fails like any new problem |
| Unit tests | `src/nodes/tests/test_binding_dimensions.py` | pytest, including CI | Changes to the classification rules |

### What the check reports

The check removes the data-derived trimming from a YAML-loaded graph and solves it the way
publication does. It then reports two kinds of binding:

1. **A binding whose structural output still has a column its metric leaves empty**,
   whatever the node declares. This test does not depend on declared output dimensions.
   That matters as nodes move to inferred dimensions: a leftover empty column would flow
   into the inferred ones.
2. **A binding of a node that declares its input dimensions and is in conflict**: any
   dimension beyond the declared ones.

Each reported dimension is classified so the author knows what to do:

* **empty:** drop it with `- column: <dim>`; no output changes. `--fix` writes these
  drops.
* **partly filled:** the metric has values in some rows only. Someone has to decide.
* **filled:** the metric uses the dimension. Declare it on the node, select categories, or
  sum over it (`flatten: true`).
* **no data:** the metric has no values at all, as in a data-entry template, so the data
  cannot tell. Decide by hand; the column is never offered for dropping.

### Structure versus data

Our principle is that model checks are structural and do not look at what data exist.
Publication's check follows it. This check reads data in two places:

* **Detection:** the first test finds the empty columns in the shape recorded from the DVC
  data.
* **Classification:** each dimension's state above also comes from the data.

This is deliberate. The check runs where a YAML is authored, and its job is to make the
author write the explicit drop that makes the structure itself correct. Once the drops are
in the YAML, the structural check at publication passes without looking at any data.

### Using it

```bash
python -m tools.check_binding_dimensions -i king-county         # report
python -m tools.check_binding_dimensions -i king-county --fix   # write the drops
python -m tools.check_binding_dimensions --all -v               # every instance
```

`--fix` inserts each drop into whichever file of the include chain holds the binding. It
never writes to an instance built on a frozen module (`configs/modules/bisko`, the
Difu-certified BISKO 1.3 module). Development happens in `bisko-base` instead.

The hook runs with `language: system`, so `python` must be the project venv's: install the
hooks with prek and push from an environment where `.venv/bin` is on `PATH`. Load errors
are printed but do not fail the hook, because their causes lie elsewhere.

### Cost

Times measured on 2026-12-05, warm dataset caches:

* **The check:** 0.04–0.5 s per instance. King County takes 0.04 s; the largest
  instances, such as athens with 691 bindings, take about 0.5 s.
* **Inside `test_instance`:** it reuses the loaded graph, so it adds that time and no
  second load. King County `--spec-only` takes about 4.5 s in total.
* **Hook, one city config:** about 3.5 s. Pushing `configs/king-county.yaml` checks its two
  instances.
* **Hook, a shared module file:** checks every instance that includes it, for example
  6 s for the 8 instances that include `modules/health/air_pollution_exposure.yaml`.
* **Finding the affected instances:** about 0.1 s, because it scans only each config's
  `include:` block.
* **Cold caches:** the first load of a dataset dominates. A full `--all` sweep then takes
  about 10 minutes.

## Limits

* **DB-backed datasets in YAML instances are not checked.** A YAML load never reads the
  database's dataset catalog, so these bindings have unknown columns. In the sweep of
  2026-12-05 there were 2,937 such bindings.
  * The tool lists them with `-v`.
  * `test_instance` logs a count but does not record them as problems. Recording them
    would change every stored reference without finding anything.
* **Database-sourced instances are not checked here.** Their graph has no recorded empty
  columns. The ordinary constraint solve already reports their conflicts, and
  publication blocks on them. The underlying gap is that the solver does not narrow a
  database dataset per metric.
* **First-time datasets in `test_instance`.** A DVC dataset that no load has read yet has
  no recorded shape, so `test_instance` reports it as unchecked. The tool loads such
  datasets and retries.
* **The model editor's message is unchanged.** City users editing in the model editor
  still see "Dimensions {…} contradict {…}". A clearer message that offers the drop is a
  separate, proposed change in the constraint solver.

## Adding it to `test_instance` baselines

The sweep on 2026-12-05 found no binding with unaccounted dimensions in any of the 74
instance configs, after the King County and fossil-endgame drops. So the new problem kind
adds nothing to existing stored references, and `--compare` against them keeps passing. A
reference stored after this change fails the next comparison if a finding appears.

## When to remove it

Juha has proposed splitting datasets so that no metric leaves a dimension empty. The
alternative is to keep similar metrics together, so city users find the values they
update in one place. If we decide on the split, and all datasets have been split, this
check is redundant and should be removed. Every one of its findings starts from a
dimension the dataset carries for some metrics but not others.

Remove together:

* `src/nodes/constraints/binding_dimensions.py`
* `tools/check_binding_dimensions.py`
* the `check-binding-dimensions` hook and its comment in `.pre-commit-config.yaml`
* in `test_instance.py`:
  * `collect_binding_dimension_problems`
  * `ProblemDetail.from_binding_finding`
  * the `binding_dimension_finding` kind
  * the two imports
* `src/nodes/tests/test_binding_dimensions.py`
* this document, and its mentions in `docs/trailhead/tools.md`

The explicit `- column:` drops in the configs have to be removed as part of each split,
not afterwards. Once a split dataset no longer has the column, the drop fails: the
structural check reports the filtered dimension as missing, and the runtime cannot drop a
column that is not there.

Until then, also remove the check if the YAML loader and the database path come to agree
on per-metric columns: either the solver narrows database datasets per metric, or the
YAML loader stops trimming. In that case the ordinary constraint solve, in publication
and in `test_instance`, reports these bindings on both paths.
