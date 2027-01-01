# Monte Carlo uncertainty in Paths

*Produced by Claude Opus 5.5 on 2026-12-19.*
*Revised by Claude Opus 5.5 on 2026-12-23.*
*Responsible: Jouni Tuomisto.*

Status: exploration. On branch `feat/monte-carlo`, steps 1–6 are built (step 5 in its hybrid
form), and so are the first two of the next steps: shared uncertain variables (A) and the DVC
format for distributions (B1). The first pass of the finland-syke pilot (C) is built, its dataset
uploaded; see §11. The note describes what exists, the
problem to avoid, the main design choices, and a proposed order of work.

The aim is to let a model carry uncertain inputs, push samples through the node graph, and
report outputs and action impacts as distributions, fast enough to use, and without the
memory blow-up that defeats naive implementations.

## 1. What exists

There was an experimental sampler in `DatasetSampler` (`src/datasets/runtime/base.py`, removed in step 3).

- A dataset cell may hold a string such as `12±3(log)` instead of a number. A regex table
  (`get_sample`) turns it into N draws from the distribution: lognormal, normal, uniform,
  loguniform, beta, Poisson, exponential or a discrete list.
- The sampled values go into a long-format column `iteration` (`UNCERTAINTY_COLUMN` in
  `nodes/constants.py`). It holds the categories `'median'` and `'0'` … `'N-1'` and is
  added to the primary keys.
- The rest of the system treats `iteration` as an exception. `node.py` skips it when
  validating dimensions, and `ActionNode` (`actions/action.py`) filters out `'median'` and
  reduces the iterations to an `'expectation'` row.

Three properties make this hard to build on:

1. **Uncertainty is found only in the data.** Whether a dataset, and so a node, carries
   `iteration` is known only once the strings are parsed. The structural layer
   (`InstanceGraph`, port constraints, validation) cannot know which nodes are uncertain,
   so it has to skip the column rather than check it.
2. **Long format multiplies every frame by N.** Every join in `multiply_with_dims` matches
   the dimension keys N + 1 times over, and every frame is N + 1 times as tall.
3. **`'median'` is a category among the samples.** A deterministic value and N random draws
   share one column, so every consumer has to remember to filter it out. It is also not the
   output's median: the median of a model output is not the model evaluated at the
   medians of its inputs.

## 2. The problem to avoid: multiply first, sum later

A typical product in a city model:

```
emissions[year, sector] = Σ over building, region, fuel of
    activity[year, sector, building, region] × emission_factor[year, building, fuel]
```

Done literally, the multiplication first builds a frame over
`year × sector × building × region × fuel`, then sums it down to `year × sector`. The node
output is small and the intermediate is huge. With an iteration axis of 1000 and modest
category counts (30 years, 10 sectors, 20 building types, 50 regions, 15 fuels), the
intermediate is 4.5 × 10⁹ numbers, or 36 GB.

This is what `multiply_with_dims` followed by a sum does today. Polars executes the join in
full before the `group_by` sees it, and has no rewrite that moves a sum below a join.

## 3. Einsum

Einstein summation is a notation for exactly this pattern: multiply arrays and sum over
some of their axes. Each array is labelled with one letter per axis, and the output names
the axes it keeps. Every letter that is missing from the output is summed over.

```python
np.einsum('ysbr,ybf->ys', activity, emission_factor)
#          y = year, s = sector, b = building, r = region, f = fuel
```

reads as: for every `y` and `s`, sum over all `b`, `r`, `f` of
`activity[y,s,b,r] * emission_factor[y,b,f]`. Familiar operations are special cases:

| Expression | Meaning |
|---|---|
| `'ij,jk->ik'` | matrix product |
| `'i,i->'` | dot product |
| `'ij->i'` | row sums |
| `'ij,ij->ij'` | elementwise product |
| `'i,j->ij'` | outer product |

The point of the notation is that the library sees **the whole expression at once**:
every operand, every axis, and which axes survive. It can then choose the order of
operations. It never needs to build the full product of all axes; it builds only what the
chosen order requires. `np.einsum_path` shows the plan it picked, and
[opt_einsum](https://github.com/dgasmith/opt_einsum) does the same with more search
strategies and other backends (JAX, PyTorch, dask).

Measured on 2026-12-19 with numpy 2.5 on a laptop, with the sizes from §2 and 1000
iterations (`'iysbr,iybf->iys'`): the largest intermediate was 3 × 10⁵ numbers, against
4.5 × 10⁹ for the literal product, and the whole contraction took 0.4 s.

Polars and other dataframe engines see one join at a time, so they cannot plan this way.
Paths knows each node's input and output dimensions, so it can supply the plan itself
(§4).

## 4. Which dimensions can be summed before multiplying

In a product of operands followed by a sum down to the node's output dimensions, every
dimension falls into one of four cases:

| Case | In which operands | In output? | What can be done | Example in §2 |
|---|---|---|---|---|
| **Kept, shared** | two or more | yes | Elementwise: rows are matched and multiplied, nothing summed | `year`, `iteration` |
| **Contracted** | two or more | no | Must be multiplied **before** summing; can be summed in the same pass, so the product over it is never stored | `building` |
| **Unique, dropped** | one | no | Sum it out of that operand **before** the multiply | `region` (activity), `fuel` (factor) |
| **Unique, kept** | one | yes | Broadcast; the output itself is as large as this implies | `sector` |

The rule that matters: **a dimension that only one operand has, and the output does not,
can be summed out of that operand first.** This is the distributive law:
Σᵣ a(r)·b = b·Σᵣ a(r), because `b` does not depend on `r`.

**A shared dimension cannot be summed first.** Σ_b a(b)·c(b) is not
(Σ_b a(b))·(Σ_b c(b)): each pair has to be multiplied before the sum. A contracted dimension
still costs the full multiplications. What a fused contraction saves is storage: it adds
each product into the result as it goes, instead of storing them all first.

In the §2 example, `region` is summed out of `activity` and `fuel` out of
`emission_factor`, and only then does the product over `building` happen. The intermediate
shrinks from `year × sector × building × region × fuel` to `year × sector × building`.

### The rule works in Polars as well

The early sum does not need einsum. Paths can apply it in long format: a `group_by` sum on
each operand over its unique dropped dimensions, then the join. Measured on 2026-12-19 with
Polars 1.43, 100 iterations, 10 years, 10 sectors, 20 building types, 20 regions and 15
fuels (4 M and 0.3 M rows; the literal join is 60 M rows):

- join, multiply, then sum: 4.0 s
- sum unique dimensions, join, multiply, sum: 0.08 s
- largest difference between the results: 2 × 10⁻¹³

This can be done inside `multiply_with_dims` (or a planner above it) whenever the node's
output dimensions are known, which they are.

### Conditions

- **Only through sums and products.** The early sum is valid for a sum of products. It is
  not valid when the operand ends up in a denominator (Σᵣ a/b(r) ≠ a/Σᵣ b(r)), inside a
  non-linear function, or under a `max` or `min`. A `FormulaNode`'s parsed expression tree
  says which case applies, so the planner can apply the rule to the parts of a formula
  where it holds and leave the rest alone.
- **Inner-join semantics are preserved.** `multiply_with_dims` joins `inner`, and rows drop
  only through the dimensions the operands share (see
  [`dropped-categories.md`](dropped-categories.md)). A unique dimension takes no part in
  the join, so summing it away first drops the same rows. The Polars measurement above
  agrees with this.
- **Nulls.** Polars' `sum` skips nulls, and a product with a null is null, so a null cell
  contributes nothing either way. A dense array implementation has to keep that rule with
  an explicit mask (§6).
- **Three or more operands.** The order of the pairwise products then matters, as in a
  chain of matrix products. This is the part opt_einsum's path search solves, and it pays
  off most when several multiplicative nodes in a row are planned together.

## 5. Should iterations be a dimension at all?

Four ways to represent samples:

**A. A dimension in long format (as now).** One mechanism for everything. But every frame
is N times as tall, every join matches the keys N times, `iteration` is a category only in
name (no labels, no groups, never filtered), and a dimension that appears from data is
invisible to the structural layer.

**B. Run the model N times.** An outer loop, one sample per run. Memory stays flat, the
existing code works unchanged, and it is trivially correct. But Paths spends much of its
time in per-node overhead (Polars calls, unit handling, frame bookkeeping), and that
overhead is paid N times. Caching nodes that have no uncertain upstream helps, but not
enough for 1000 runs of a full city model.

**C. A sample axis inside the value.** A node's frame keeps one row per combination of its
real dimensions, and the value column holds a vector of N samples instead of one number:
in Polars an `Array(Float64, N)` column, in numpy the last axis of the array. Joins match
keys once. Arithmetic broadcasts over the vector. A frame without uncertainty holds one
number, which broadcasts against a vector of N.

**D. Analytical propagation.** Means and variances (or other moments) carried through the
graph by formula. Fast, but exact only for linear models, and it cannot handle the
`max`/`min`/selection steps that models use for routing.

**Recommendation: C, with B as the reference implementation.**

Conceptually the sample index is a dimension: the output distribution is a summary over
it (mean, quantiles). But it behaves unlike every other dimension, and the design is simpler
when it is declared as such:

- **Always a kept, shared dimension (case 1 of §4).** No node ever sums over it, filters it
  or selects from it. So it never takes part in a contraction, and it cannot cause the §2
  blow-up. Summaries are taken only at the end, for display.
- **All or none, decided structurally.** A node is uncertain when any of its inputs is.
  This is a property the `InstanceGraph` can compute without data, once datasets declare
  which metrics are uncertain (§7). Validation then checks it instead of skipping it.
- **Not in `output_dimensions`, never shown as a category, never in a binding.** Model
  authors do not have to think about it.
- **No `'median'` category.** A deterministic result is its own run with point values (see
  *Two modes* in §7). The UI can show it beside the distribution, labelled for what it is.

Option C is also the hybrid that suits §6: the data-dependent, sparse structure of a node
stays in Polars rows, and the dense, uniform sample axis goes to numpy.

Polars support checked on 2026-12-19 (1.43): elementwise arithmetic between `Array`
columns works, after a join, but `group_by().agg(pl.col(...).sum())` on an `Array` column
fails with `sum operation not supported for dtype array[f64, N]`. A sum over rows needs a
numpy step (sort by the group keys, then `np.add.reduceat` over the stacked vectors) or a
workaround. This has to be measured before choosing.

Option B remains valuable as the slow, obviously correct implementation that the fast one is
tested against: the same seeds must give the same samples of every node output.

## 6. Categories come from data

Every `Dimension` declares its categories (`nodes/dimensions.py`, materialised as a
`pl.Enum`). The category **universe** is therefore known at load time. What depends on data
is which categories and combinations each node **holds**, and the years it covers. A factor
table covers every fuel; a city's activity data covers a few; an inner product keeps only the
overlap.

What this means for the design:

- **The structure is known after datasets load and before anything is computed.** That is
  late enough for the data to fix every node's row set and early enough to plan once and
  reuse the plan for all N samples. The planning layer runs per instance after loading, not
  at structure time. The structural layer can still check dimensions and uncertainty
  without data. Rows and categories are checked after loading, as they are now.
- **Scenarios mostly change values, not structure.** Actions scale or add to existing rows.
  An action that adds categories or years changes the row sets, so the plan has to be keyed
  by the scenario's structural state, or recomputed when it changes. How often this
  happens in real models has to be measured.
- **Dense arrays need full axes and a mask.** An einsum over numpy arrays needs each axis to
  span the whole declared universe (or the union of what the operands hold). A cell a node
  does not hold needs an explicit "absent" marker: a boolean mask, or NaN. An inner join
  becomes an AND of masks, an outer add an OR with zero fill. That reproduces today's
  semantics, but it is code that has to be right everywhere, including the
  dropped-categories check.
- **Sparse data makes dense arrays expensive.** A product of declared universes can be far
  larger than the data. If 5 % of `building × region × fuel` combinations exist, a dense
  array stores twenty times what Polars rows do, before multiplying by N. Sparse tensor
  libraries (pydata `sparse`, which supports einsum) exist but add a second dependency and
  are slower per element.
- **This favours option C.** Polars rows carry the sparse, data-dependent key structure,
  joined once. The sample axis is dense by nature, every uncertain node has all N samples,
  and numpy handles it. The early-sum rule of §4 works on the row level in Polars.
  Full einsum on dense arrays stays an option for subgraphs where the data is dense.
- **Distribution parameters are data too.** Which cells are uncertain, and with what
  distribution, is known when the dataset loads, so sampling happens at load time (as now)
  and the number of uncertain inputs is known before computing.

## 7. Requirements beyond the engine

These matter as much as the choice of library.

- **Distributions are objects, not text.** A distribution is a typed object with a `kind`
  and named, validated parameters, from the moment it is entered. It is stored as such: a
  JSON field beside the data point's value in the database, a column beside the metric in
  DVC. Text like `12±3(log)` leaves kind and meaning implicit (is 3 a standard deviation or
  a half-width?), cannot be checked until parsed, and gives a UI nothing to build a form
  from. The objects' JSON schema does: the kinds to choose from and each kind's fields,
  limits and labels. Some kinds are entry forms rather than textbook parametrisations
  (`normal_range`, `lognormal_range`: the range a value falls in with a given probability),
  because that is how people give an estimate, and they are stored as entered. The old text
  grammar survives only as an import format, parsed into objects at import.
- **Declared uncertainty.** A dataset metric declares that it may hold distributions, in
  its schema or the module's `datasets:` entry, so that the `InstanceGraph` knows which
  nodes are uncertain without reading data.
- **Correlation by variable, not by cell.** Today each cell is sampled independently. If the
  same uncertain quantity (a grid emission factor, a price) is used in several cells or
  nodes, it must be one sampled variable referred to from all of them. Independent draws
  understate the output variance whenever the same quantity is reused.
- **Common random numbers across scenarios.** An action's impact is the difference between
  two scenarios. Both must use the same sample in each iteration, so that the input noise
  cancels in the difference. With independent samples the impact distribution is mostly
  sampling noise. Fixed seeds per variable give this for free.
- **Fewer samples.** Latin hypercube and Sobol sampling (`scipy.stats.qmc`, already
  installed) usually reach the accuracy of plain Monte Carlo with far fewer samples for
  smooth models. A few hundred samples may do where a thousand random draws would be needed.
  This is the cheapest speed-up available.
- **Units.** Pint units are per column, not per element, so a vector value carries one unit
  and nothing changes.
- **Shared variables need structure.** Correlation by variable means a cell can say "this
  is the grid emission factor", not just carry a distribution. A reference such as
  `{kind: ref, variable: grid_factor}` is natural for an object and impossible to express
  cleanly in text. Not drafted yet.
- **Summaries for the API.** What the UI shows: mean, a central interval (for example 5–95 %),
  and possibly the probability that a goal is met. The GraphQL types need a shape for this.
  The samples themselves stay on the server.

### Two modes, and which point value the deterministic mode uses

There are two modes:

- **Deterministic.** Each uncertain input gives one number and the model runs once, as
  models do today. This is what pages show unless asked otherwise.
- **Monte Carlo.** The full sample goes through the whole model, and outputs are summarised
  from their samples: mean, median, central interval.

The deterministic mode needs a rule for its one number per input: the median or the
expectation. Neither propagates exactly through a whole model; they propagate through
different operations. Measured with 2 million samples on 2026-12-20 (x, y lognormal with
median 1 and geometric standard deviation 3; a normal 10 ± 2; b uniform 0.5–1.5; all
independent):

| Output | From medians | True median | From means | True mean |
|---|---|---|---|---|
| x + y | 2.00 | 2.53 | 3.66 | 3.66 |
| x · y | 1.00 | 1.00 | 3.35 | 3.36 |
| a · b + x | 11.00 | 11.30 | 11.83 | 11.83 |
| a / b | 10.00 | 10.00 | 10.00 | 10.99 |

- **Medians** carry over through a monotonic function of a single input, and through
  products of independent lognormals (a sum of symmetric terms on a log scale). They do not
  carry over through sums of skewed inputs: the sum of medians is not the median of the sum.
- **Expectations** carry over through every sum, correlated or not, and through products of
  independent factors. They do not carry over through division, non-linear functions,
  `max`/`min`, or products of correlated factors (a variable used twice in one product).

A Paths model is mostly sums of products, emissions = Σ activity × factor, so the
expectation is exact for more of it. It is also additive: sector values add up to the total
and action impacts add up, so stacked charts and impact breakdowns stay consistent. Medians
of the parts do not add up to the median of the total.

**Decided (2026-12-21): the deterministic mode uses each input's expectation.** Its output is then
the exact expectation wherever the model consists of sums and of products of independent
factors, and an approximation elsewhere. The Monte Carlo mode shows how good the
approximation is: the sample mean against the deterministic value. The UI should call the
deterministic value the expected value or best estimate, never the median.

**Decided (2026-12-21): where a cell has a distribution, its value is the distribution's
expectation, derived rather than typed in**, so that the two cannot disagree. A skewed input
then has a value above its "typical" one. A lognormal range of 2–8 at 90 % has median 4 and
expectation 4.37, and the form should show both.

**This differs from Analytica,** whose deterministic "Mid" mode replaces each distribution by
its median ([Evaluation modes](https://docs.analytica.com/index.php/Evaluation_modes),
[Mid](https://docs.analytica.com/index.php/Mid)). Analytica does not claim that Mid is the
output's median: its documentation gives x = Uniform(-1, 1)² with Mid 0, median 0.25 and mean
0.33. Plausible reasons for its choice, which its documentation does not state: every
distribution has a median, including heavy-tailed ones without a mean; a median is a value
the quantity can take, which matters for a yes/no or discrete uncertainty used as a switch;
and Mid is a quick view shown beside the sampled mean, not a headline figure. In Paths the
deterministic value is the headline figure, it must add up over sectors and actions, and the
models are mostly sums of products, so the expectation fits better.

The one lesson to keep: **where an expectation is not a valid value, use the median or the
most likely value instead.** That applies to a yes/no or categorical uncertainty, and to a
discrete value used as a selector rather than added up. None of the drafted kinds is such a
case, but uncertain switches or choices, if they are added, need this rule.

## 8. Tools

| Tool | What it offers | Status here |
|---|---|---|
| numpy `einsum` / `einsum_path` | Contraction planning on dense arrays | Installed |
| opt_einsum | Better path search for many operands; backends for JAX, dask, PyTorch | Not installed; small, pure Python |
| Polars `Array` columns | Sample vector per row; keys joined once | Installed; no row sum over arrays (§5) |
| xarray (+ pint-xarray) | Arrays with named dimensions, broadcasting by name; `xr.dot` uses einsum | Not installed |
| dask (with xarray) | Splits the sample axis into chunks so memory stays bounded | Not installed; only if one sample set does not fit in memory |
| JAX | `vmap` turns a one-sample model into a batched one; `jit` fuses operations; gradients for sensitivity analysis | Not installed; heavy, needs static shapes and float64 turned on |
| DuckDB | Its join output streams into the aggregation, so the full join is not stored | Not installed; bounds memory, not compute, and long format still multiplies rows by N |
| scipy `stats` and `stats.qmc` | Inverse CDFs of every distribution; Sobol and Halton sequences | Runtime dependency since `feat/monte-carlo` (it was installed only through the notebook group) |

## 9. Proposed order of work

1. **Early-sum rule in `multiply_with_dims`.** Sum unique, dropped dimensions before the
   join, whenever the caller knows the output dimensions. This helps deterministic models
   now and is a prerequisite for anything else. Verify it is value-neutral with
   `test_instance --compare` on every instance.
2. **Declared uncertainty.** Uncertain metrics declared in the dataset metadata, the
   uncertainty flag propagated in `InstanceGraph`, and the special cases for `iteration`
   in validation replaced by a check. Drop the `'median'` category.
3. **Sampling by variable**, with seeds per variable, Latin hypercube by default, and the
   same samples in every scenario.
4. **Reference implementation (option B).** An outer loop over samples, with caching of
   nodes that have no uncertain upstream. Slow, but the oracle for step 5.
5. **Prototype option C** on one real instance and N = 1000: `Array` value columns, with a
   numpy row sum. Compare memory and time against step 4 and the current long format, and
   check the outputs agree with step 4 sample by sample.
6. **Decide on wider fusion.** Only if step 5 leaves products across several nodes as the
   bottleneck: plan whole multiplicative chains with opt_einsum, and consider JAX if
   gradients for sensitivity analysis are wanted.

## 10. Open questions


- How often do actions change the row structure of a node rather than its values (§6)?
  That decides whether one plan per instance is enough.
- What N do the summaries actually need with Latin hypercube sampling? Measure on a real
  model.
- How should a distribution be entered in the admin and data studio, beyond the string
  format?
- Which summaries does the UI show for an action's impact, and how are they explained to
  city users?
- Is a sensitivity analysis (which input drives the output variance) wanted? It decides
  whether JAX's gradients are worth the dependency.

## 11. Built on `feat/monte-carlo` (2026-12-19)

scipy is now a declared runtime dependency (`pyproject.toml`; `uv.lock` gains only the
dependency entry, the version stays 1.18.0). Before, it was installed only through the
notebook group, which the Docker image does not install, so the drafts would have failed to
import in CI and in production.

### Step 1: the early-sum rule

- **`multiply_with_dims(odf, how, keep_dims=...)`** (`common/polars_ext.py`). Without
  `keep_dims` nothing changes. With it, the product is summed over every dimension outside
  `keep_dims`: unique dimensions are summed out of their operand before the join, shared ones
  after it. The result equals `multiply_with_dims(odf, how).paths.sum_over_dims(<the rest>)`
  for `how` in `inner`, `left` and `outer`, with sparse frames and nulls. Two details keep it
  equal:
  - A sum never returns null (Polars gives 0 for a group with no values), but a product
    taken after an early sum can be null where the other factor is. Such a result is filled
    with 0, which is what the literal route gives. Without the fill, 16 of the 91 test cases
    differ.
  - Frames with qualifier columns take the literal route, because the qualifier of an early
    sum is not the qualifier of a sum of products.
- **Formulas.** `sum_dim(a * b * ..., dim)`, nested sums such as
  `sum_dim(sum_dim(a * b, x), y)`, and the one-argument `sum_dim(a * b)` are planned
  together (`FormulaNode._sum_dim_of_product`). Each multiplication in the chain keeps the
  dimensions the result keeps and those a later factor still needs. Only the left spine of
  the product is split into factors, so the order of the multiplications, and the unit, stay
  as written. The literal route is taken when a factor is a number or has qualifiers, or when
  a named dimension is missing or named twice; the literal route then reports the error as
  before.

  A formula's `sum_dim` drops one dimension per call. The early sum only pays off when the
  dropped dimension is unique to one factor, or when nested calls drop several. A sum over a
  dimension both factors share (the common `sum_dim(ef * index, greenhouse_gases)`) is a
  contraction, and the rule cannot avoid the join over it.
- **Not wired:** `MultiplicativeNode2` and `multiply_operands`. Their output must have the
  union of the factors' dimensions, so a dimension the output lacks is an error today. Using
  `keep_dims` there would turn that error into a silent sum, which is a modelling decision,
  not an optimisation. The pipeline executor has no sum operation to fuse with.

Verification:

- `src/common/tests/test_multiply_early_sum.py`: 6 layouts × 3 join types × 5 random seeds,
  against the literal route, plus a check that the join sees the reduced frames.
- `src/nodes/tests/test_formula_sum_of_product.py`: 6 formulas × 3 seeds against the literal
  route, plus a check that the planned route is taken.
- Every formula node that sums over a product in the four instances available locally (11
  nodes) gives identical output on both routes. Their timing is unchanged, because their
  frames are small and they mostly sum over shared dimensions.

### Drafts of steps 3–5: `nodes/uncertainty/`

Nothing in the runtime imports these modules. Their tests are in
`src/nodes/tests/test_uncertainty_draft.py`.

- **`distributions.py`.** Distributions as frozen Pydantic models with a `kind` tag:
  `point`, `normal`, `normal_range`, `lognormal`, `lognormal_range`, `uniform`, `loguniform`,
  `triangular`, `beta`, `poisson`, `exponential`, `discrete`. `Distribution` is their tagged
  union and `DistributionAdapter` validates and dumps one; its JSON schema lists every kind
  with its fields and limits, which is what a form would be built from. Each kind has an
  inverse CDF (`ppf`), an exact `expectation` and a `median`. Invalid parameters are refused
  at construction. `parse_distribution` reads the old text grammar into these objects, for
  import only; its patterns must match the whole cell, and a decimal point is a literal point.
- **`sampling.py`.** `SampleDesign` (size, `lhs` or `random`, seed) and `UncertainVariable`.
  A variable's samples depend only on its id and the seed, which gives correlation by variable
  and common random numbers across scenarios. Sobol is left out because it would tie each
  variable's samples to the set of all variables.
- **`sample_frames.py`.** Option C helpers: `with_samples` and `samples_of` for an
  `Array(Float64, N)` value column, `sum_samples` (the row sum Polars lacks, via
  `np.add.reduceat`) and `summarise` (mean and quantiles).
- **`reference.py`.** Option B for uncertain global number parameters:
  `run_parameter_samples` sets each parameter to its sample, computes the node in its own run
  with only the run cache, and stacks the outputs with an `iteration` column. It restores the
  parameters afterwards. Uncertain dataset cells are not covered, because the runtime has no
  way to give a dataset the current iteration.

Open before any of this is used:

- `sum_samples` treats a null row as zero but does not support a null inside a vector.

### Step 2: declared uncertainty and storage (2026-12-21)

- **A metric declares it may be uncertain.** `uncertain: true` on a metric of a module's
  `datasets:` entry is parsed into `DatasetMetricMeta.uncertain` and written by
  `sync_instance_to_db` to `DatasetMetric.spec['uncertain']` (`DatasetMetricSpec.uncertain`).
  As for validation rules, the module is authoritative: removing the declaration removes the
  flag, but is refused while any data point of the metric has a distribution. The catalogue
  reads the flag back, and an export and import carries it. `DatasetMetricMeta` leaves the
  field out of its dump when it is false, so existing content hashes hold.
- **A data point's distribution** is a row of `DataPointDistribution` (in the Paths datasets
  app, table `paths_datasets_datapointdistribution`), one-to-one with the data point, holding
  the distribution as `DistributionAdapter` dumps it. It is a side table rather than a column
  on `DataPoint` because `DataPoint` is in `kausal_common` and shared with Watch;
  `DataPointEvidence` was placed the same way for the same reason. The point's `value` is the
  expectation: `datasets.distributions.set_data_point_distribution` writes both together and
  refuses a metric not declared uncertain. Removing a distribution keeps the value.
- **Snapshots** (`DataPointSnapshot.distribution`) carry the distribution, so it is in dataset
  revisions, exports, imports and copies. The field is left out of the dump when absent, so
  a dataset without distributions hashes as before. An import refuses a distribution on a
  metric that the target does not declare uncertain rather than dropping it.
- **`InstanceGraph.uncertain_node_ids`**: the nodes bound to a declared-uncertain metric and
  everything downstream of them, from declarations only. Uncertain parameters are not
  declared anywhere yet and do not count.
- `nodes.uncertainty.distributions` now imports scipy inside the three functions that need it,
  because the model module imports it and `scipy.stats` takes about 0.9 s to import.

Tests: `src/datasets/tests/test_data_point_distribution.py` (value derived from the
distribution, refusal on an undeclared metric, catalogue, hash stability, snapshot round
trip, the sync rule), one test each in `test_instance_parser.py` and `test_instance_graph.py`.

Not done in step 2:

- **The `iteration` special cases and the `'median'` category are still there.** Step 3 found
  that they serve a model dimension, not the sampler; see below.
- **Nothing reads distributions at run time yet.** The runtime uses `value`, the expectation,
  which is right for the deterministic mode. Sampling them is step 3.
- **No editor or API writes them.** Only `set_data_point_distribution` and the snapshot import
  create rows. Before an editor does, the other ways a value is written (the GraphQL editor
  mutations, the REST API, the data-entry form) must refuse to change the value of a point
  that has a distribution, or the value and the expectation can drift apart.
- **DVC format.** A DVC dataset cannot carry distributions yet. The natural format is a
  companion string column per uncertain metric, `<metric>__dist`, holding the JSON dump,
  in the way qualifiers use `__qual`; `load_dvc_dataset` would turn it into rows.

### Step 3: sampling by variable (2026-12-21)

- **A data point is a variable.** Its distribution is sampled as the variable
  `datapoint:<uuid>` (`datasets.snapshot.data_point_variable_id`). The uuid survives edits and
  revisions, so a changed distribution keeps its uniforms and its samples move smoothly; a
  copy of a dataset rekeys its points and samples them afresh. Variables shared between cells
  (`{kind: ref, ...}`, §7) are still not built.
- **`Context.sample_design`** is `SampleDesign(size=sample_size)` (Latin hypercube, seed 0), or
  None when the instance's `sample_size` is 0. The seed is fixed, so every run, scenario and
  process draws the same samples. `sample_size` keeps its name and place in the spec; its
  docstring, which said it sampled every Nth year, now says what it is.
- **`DatasetSnapshot.to_sample_frame(dimensions, design)`** is `to_frame` with samples: a metric
  declared uncertain becomes a `pl.Array(pl.Float64, N)` column whether or not any of its cells
  has a distribution, so the column type follows from the declaration. A cell with a
  distribution holds its samples, one without repeats its value, and a missing value stays
  null. Other metrics stay `Float64`. A distribution on a metric not declared uncertain, or two
  distributions for one cell, is an error. Nothing calls it from node computation yet; that
  is steps 4 and 5.
- **The old text sampler is gone.** `DatasetSampler` and its calls in the DVC, inline and
  framework dataset loaders are removed. The two instances with `sample_size` (10 and 100)
  were checked before removing it: no dataset either of them reads at its pinned commit has
  text in a value column, so the sampler returned every frame unchanged, and removing it
  changes no output.

**`iteration` is a model dimension, not only the sampler's column.** Step 2 planned to drop
the special cases for `iteration` and its `'median'` category. They turned out to serve a
dimension that real models declare with the same id: the health module, several NZC
instances, a city model and the transport module have an `iteration` dimension ("modelling basis")
with categories such as `median`, `expectation` and named sources. The validation skips in
`Node`, the `expectation` binding tag (`_expectation` in `common/polars_ext.py`), the `median`
filter in `metric_gen.py` and the action's value-of-information graph all act on it. They
stay. Monte Carlo must not use the name: samples travel in `Array` columns, and a frame that
stacks one output per sample (the reference loop, `nodes.uncertainty.reference`) now uses
`SAMPLE_COLUMN = 'sample'`. The modules that declare the dimension are to be rewritten without it
(decided 2026-12-21). Until then nothing here may break them; once they are rewritten, the
special cases and `UNCERTAINTY_COLUMN` can go.

Tests: `src/datasets/tests/test_sample_frame.py` (samples per cell and their expectation,
common random numbers across datasets, the seed, column types from the declaration,
refusals), and a `Context.sample_design` test in `test_uncertainty_draft.py`.

### Step 4: the reference loop over samples (2026-12-21)

- **`Context.active_sample`** (`ActiveSample`: a design and an index) says which sample the
  model computes; None is the deterministic model. `Context.set_active_sample` switches it.
  Only datasets with uncertain metrics (`Dataset.uncertain_columns`) read it: each drops the
  frame and hash it kept, and the nodes reading it are marked modified, through the same
  invalidation a parameter change uses. The active sample enters the hash of such a dataset
  and so the hashes of the nodes downstream of it; every other node keeps its hash.
- **The serialized DB dataset** (`SerializedDBDataset`, the path every DB dataset with a
  materialization takes) reads sample *i* of each uncertain column from the payload's
  `to_sample_frame`, which the payload store draws once per design. The row-backed fallback
  (`DBDataset`) cannot build a sample frame, so in a sample run it refuses a dataset with
  uncertain metrics instead of silently giving the expectation. DVC and framework datasets
  carry no declaration and are always certain.
- **`nodes.uncertainty.reference.run_samples(context, node, design=None, parameters=None)`**
  computes a node once per sample, by default with the instance's design, and stacks the
  outputs with a `sample` column. Dataset cells and uncertain global number parameters are
  sampled together. All samples run in one context run with only the run cache, so a node
  with no uncertain input is computed once and serves every sample, and neither the local
  nor the external cache receives the sample variants. They stay in the run cache until the
  loop ends, which bounds N by memory. It replaces the parameter-only
  `run_parameter_samples` of the drafts.

Tests: `src/nodes/tests/test_uncertainty_runtime.py` builds a database instance whose node
reads an uncertain dataset through the serialized path, and checks the deterministic value
(the expectation), the sample values against the variable's draws, that a node reading only
certain data keeps its hash and value in every sample, the same samples in two separately
loaded instances, and the refusals. `test_sample_frame.py` checks that a model dimension
named `iteration` is an ordinary dimension of a sample frame.

Not yet: a scenario comparison (an action's impact per sample, which needs both scenarios
computed with the same active sample), summaries for the API, and a timing measurement on a
real instance, which is step 5's comparison baseline.

### Step 5, first measurements (2026-12-21)

**What the reference loop costs.** One dataset was made uncertain in memory (the one whose
readers have the most nodes downstream) and the instance's main outcome node computed with
`run_samples`, N = 20, on three database instances copied from production:

| Instance | Nodes | Downstream of the uncertain dataset | Deterministic run (warm) | Per sample |
|---|---|---|---|---|
| A | 167 | 54 | 0.42 s | 223 ms |
| B | 119 | 27 | 0.31 s | 147 ms |
| C | 109 | 37 | 0.18 s | 100 ms |

So N = 1000 takes 2–4 minutes for one node in one scenario. An action's impact needs two
scenarios, and an impact overview of 20 actions needs about 40: one to three hours. That is
acceptable as a background job and far too slow for anything a page waits for. Two further
instances failed their deterministic run on the local copy's data and were left out.

**What breaks when values are vectors.** Polars already handles an `Array(Float64, N)` value
column in the elementwise core: multiply, divide, unit conversion (`ensure_unit`,
`multiply_quantity`), the inverses, filters, `concat_vertical`, `to_wide`/`to_narrow`, and
`multiply_with_dims` with one or both sides vectors. It refuses `fill_null` with a scalar,
row sums (`group_by().sum()`, `cum_sum`), `diff` and `max_horizontal`/`min_horizontal`.

Running every node of instance A with every DB dataset's metrics as 8-sample vectors (and the
output type check relaxed) failed 148 of 167 nodes, from 34 root causes; the first layer is
`fill_null` in `extend_last_historical_value_pl` (22 roots) and formula outputs (3). Each
layer fixed uncovers the next. Across `src/nodes`, `src/common`, the dataset runtimes and
`src/frameworks`, the primitives that break appear about 350 times in 28 files: `interpolate`
123, `fill_null` 96, `group_by` 45, `.sum()` 25, `fill_nan` 20, `to_pandas` 15, and fewer of
`diff`, `max_horizontal`, `shift`, `cum_sum`, `to_numpy`. The `to_pandas` paths cannot carry
vectors at all.

### Step 5: every sample at once, hybrid (2026-12-21)

Of the two ways forward, porting every primitive before anything runs, or running every node
once per sample until it is ported, the second was built: each node is vectorised when it can
be and looped when it cannot, so the result is always right and gets faster as classes are
ported.

- **The mode.** `AllSamples(design)` beside `ActiveSample` (`nodes/uncertainty/sampling.py`);
  `Context.active_sample` holds either. `run_all_samples(context, node)`
  (`nodes/uncertainty/vectorised.py`) computes a node in it and returns sample vectors
  wherever a value differs between samples, plain values elsewhere. A dataset hashes the
  mode as index `all`, so the deterministic, per-sample and all-samples results never share
  a cache entry.
- **Datasets.** `SerializedDBDataset` reads its stored sample frame and runs the dataset
  pipeline (filters, interpolation, extension) once per sample, stacking the results: the
  pipeline has not been checked with vectors yet.
- **Nodes.** `Node.vectorised` says that a class's `compute()` handles vectors. It is not
  inherited, because a subclass may compute differently (`kpr.SectorEmissions` derives from
  `AdditiveNode` and computes in pandas). A node that is not vectorised and reads vectors is
  computed once per sample with `Context.sample_slice` set: every node output and dataset it
  reads is cut to that sample, while those inputs are still computed, and cached, for all
  samples at once. Action hooks are applied in the same way when their contributions or the
  base output hold vectors.
- **Helpers** (`nodes/uncertainty/sample_frames.py`): `slice_samples` and `stack_samples`
  (a row some samples lack is null there, a row null in all is a null row), `sum_sample_groups`
  (numpy, a null counts as zero), and `fill_null` and `forward_fill`, which fill single null
  samples as well as null rows.
- **Primitives ported:** `sum_over_dims`, `add_with_dims`, `extend_last_historical_value_pl`,
  and arithmetic in `multiply_cols`, `divide_cols`, `sum_cols`, `subtract_cols`,
  `multiply_with_dims` and `divide_with_dims`. The arithmetic needed `keep_null_rows`
  (`common/polars.py`): Polars broadcasts a null float into a vector of nulls, not a null row,
  so `drop_nulls` kept rows a deterministic run drops. A null operand is missing in every
  sample, so the row is.
- **Vectorised classes:** `AdditiveNode`, `MultiplicativeNode`, `SectorEmissions`.

**Checked against the loop.** `run_all_samples` equals `run_samples` sample by sample on the
three instances of the first measurement (N = 20, largest absolute difference
2e-10, rounding), and in `test_uncertainty_runtime.py` on a small database instance.

**Timing**, per sample, N = 20 (instance A also at N = 1000):

| Instance | Loop | Hybrid, nothing vectorised | Hybrid, three classes vectorised |
|---|---|---|---|
| A | 225 ms | 238 ms | 73 ms (N = 1000: 57 ms, against 228 ms) |
| B | 132 ms | 152 ms | 83 ms |
| C | 94 ms | 102 ms | 77 ms |

With nothing vectorised the hybrid costs 5–15 % more than the loop (slicing and stacking).
Instance A at N = 1000 takes 57 s instead of 228 s. What is left in it is the formula nodes and
actions still computed per sample, and the dataset pipeline run per sample; in instance C,
formula nodes account for most of the remainder.

**Next.** `FormulaNode` (a formula's output must currently be numeric) and the action classes;
the dataset pipeline (`interpolate`, `fill_null`); then the remaining primitives by call count.
Each class is marked vectorised only after the comparison with the loop passes on instances
that use it.

### Step 5, second round: formulas, actions and frame operations (2026-12-21)

- **Frame operations run per sample unless checked.** `PathsExt.get_operation`, through which
  every edge tag, binding operation and formula operation passes, applies an operation to
  each sample on its own (`sample_frames.map_samples`) unless it is in `_VECTOR_OPERATIONS`
  (the inverses, the complement, and filters by year or forecast flag). So a vectorised node
  no longer fails on an unported edge tag; it just pays for a loop there.
- **Formula nodes decide from their formula** (`FormulaNode.takes_sample_vectors`, which
  replaces the class flag for them; `Node.takes_sample_vectors` returns the flag for other
  classes). A formula takes vectors when it uses only arithmetic (with unary minus and powers
  ported: Polars has neither for vectors), names, numbers, frame operations, and `sum_dim`,
  `select_category` and `from_year`. Comparisons and the other functions are computed per
  sample.
- **Additive actions are vectorised**, including the action delay (`_delay_effect`).
- **More primitives:** `coalesce_df` (and so the impute overlay) chooses per sample where a
  vector is null in only some samples (`coalesce_samples`); `complement_index_from` (partial
  factors) and the early-sum fill in `multiply_with_dims` and in formulas take vectors.

**A Polars defect that also affected step 4.** A row made null with `when/then` keeps its
values underneath, and `arr.get` and `Series.to_numpy` read them (Polars 1.43.2); arithmetic,
`arr.eval`, `explode` and the aggregations respect the null. `DatasetSnapshot.to_sample_frame`
makes an empty cell such a row, so in the reference loop an empty cell of an uncertain metric
read as NaN instead of null. Every read of one sample now goes through
`sample_frames.sample_element`, which checks for the null itself, and
`test_uncertainty_runtime.py` covers the empty cell. It was found because the comparison
failed with every action dataset uncertain, in the loop itself.

**Checked against the loop** on the same three instances with one dataset uncertain, with
every dataset an action reads uncertain, and with every database dataset uncertain (15–22
per instance), N = 8: equal to rounding in all nine runs.

**Timing**, instance A, N = 1000:

| Uncertain datasets | Loop (per sample) | Hybrid, previous round | Hybrid, now |
|---|---|---|---|
| 1 | 228 s (228 ms) | 57 s | 10 s |
| all 15 | about 650 s (650 ms, from N = 8) | — | 127 s |

With one dataset uncertain, the hybrid is now 23 times faster than the loop. With all of them
it is 5 times faster, and the remainder is mainly the dataset pipeline, which still runs once
per sample for each of the 15 datasets.

**Next.** The dataset pipeline (`interpolate`, `fill_null` and the temporal fills), then
`GenericNode` (most of what still falls back in instance C) and the remaining action classes.

### Step 5, third round: the dataset pipeline and `GenericNode` (2026-12-21)

- **A dataset is processed once, not once per sample.** `SerializedDBDataset.load_internal`
  passes the whole sample frame through the binding's transformations. Each transformation
  takes the vectors when it is in `transforms._VECTOR_KINDS`; any other is applied to each
  sample on its own (`apply_operation`). Most kinds work on rows or the year column and
  needed nothing. `interpolate` is ported (`sample_frames.interpolate_samples`, linear by
  position in each sample, computed in numpy), and the NaN rows dropped before a flatten are
  dropped per sample only when some sample has one (`_sum_without_nans`).
- **The year fills of `GenericNode`'s datasets** (`add_missing_years`, `extend_values`,
  `drop_unnecessary_levels`) take vectors.
- **`GenericNode` decides for each operation**, as `PathsExt.get_operation` does for frame
  operations. Node operations listed in `GenericNode._VECTOR_NODE_OPERATIONS` (dataset, add,
  multiply, multiplier, impute, goal gap and a few others) take the vectors. Any other runs
  once per sample through `Node.per_sample`, which slices the incoming frame and the node's
  inputs and stacks the results. `GenericAction` and `ScenarioImpactNode` are vectorised.
  So is `MixNode`, with a vector clip and fill.
- **Scenario impact** with vectors: one scenario can compute vectors where the other computes
  plain values (an uncertain action that is off in the reference), so the plain side is
  broadcast before the blocks are stacked. The tolerance below which a difference counts as
  none is applied element by element.

**Checked against the loop** on instances A, B and C in all three modes (one dataset,
action datasets, all database datasets uncertain), N = 8: equal to rounding in all nine runs.
The outcome varies across samples in every instance (a spread of up to a third of its
value), so equality is not trivial.

**Timing**, N = 1000, all samples at once:

| Instance | Uncertain datasets | Previous round | Now |
|---|---|---|---|
| A | 1 | 10 s | 5 s |
| A | all 15 | 127 s | 6 s |
| B | all | — | 1.3 s |
| C | all | — | 37 s |

At N = 200, instance C went from 30.5 s to 4.5 s. What remains there is five formula nodes
that use functions not yet ported, and `add_to_existing_dims`, which runs per sample.

**Next.** The formula functions instance C uses and the split operations of `GenericNode`;
then action impacts per sample and summaries in the API.

### Step 5, fourth round: action impacts and summaries (2026-12-22)

- **An action's impact for every sample at once** (`vectorised.run_all_action_impact`, with
  the loop `reference.run_action_impact_samples` beside it). Actions and scenarios now share
  one impact computation (`calc.with_impact_columns`). When one side gives sample vectors and
  the other plain values (the action off, its uncertain input then unused), the plain side
  is repeated in every sample, and the tolerance below which a difference is no impact is
  applied element by element. Both sides use the same samples, so the impact varies only
  with the uncertainty that the action itself touches.
- **`sample_frames.summarise`** gives the mean, the standard deviation and chosen quantiles
  (by default 5 %, 50 % and 95 %) of a column, keeping its unit. A plain value is its own
  mean and quantiles, with no spread; a sample in which a value is missing is left out of
  its statistics.

**Checked against the loop** on instances A, B and C in all three modes, for every action's
impact on the outcome (69 actions): equal to rounding in all nine runs, and the impact
varies across samples for 18 of 18 actions in A and 36–38 of 41 in B.

### Step 6, proposal: distributions in the API (2026-12-22)

**On request only.** The model is computed with expected values as now. A sampled run
happens only when a client asks for a distribution field, and GraphQL resolves a field only
when the query names it, so existing clients pay nothing.

**`sample_size` is the switch.** 0 (the default) means Monte Carlo is off: every
distribution field refuses with an error, whatever the client sends, and the instance
reports `monteCarlo: null`. Above 0, it is the number of samples, and the client cannot
choose another. Distributions can be entered while it is off.

**Fields:**

| Field | Returns |
|---|---|
| `InstanceType.monteCarlo` | `{ sampleSize }`, or null when off, so the UI knows whether to offer distributions |
| `NodeType.metricDistribution(goalId, quantiles)` | the node's default metric, summed over its dimensions as `metric` is, per year |
| `NodeType.impactDistribution(targetNodeId, goalId, quantiles)` | the action's impact, with the target chosen as `impactMetric` chooses it |

Each returns `{ unit, values: [{ year, forecast, mean, sd, quantiles: [{ p, value }] }] }`.
`quantiles` defaults to 0.05, 0.5 and 0.95. Normalisation and goal filters apply as they do
to the deterministic fields. Distributions over dimensions, and other targets such as
impact overviews, come later.

**Cost and caching.** A request holds the instance's lock for its whole duration
(`schema_context`), so a sampled run cannot leak into another request, but it blocks every
other request for that instance in that process while it runs: 1–6 s for instances A and B,
about 37 s for C at N = 1000. So:

1. **Cache the summary, not the samples.** The key is the deterministic hash of the node
   (or the action and its target), which already covers the scenario, the parameters and
   the data, together with the design and the quantiles. The summary is a few numbers a
   year, so it can go in the shared external cache, and a repeated view costs nothing. The
   sample frames stay in the run cache only, as now.
2. **First version synchronous**, with the summary cache. That is adequate for A and B.
3. **Then a background computation** for slow instances: the field returns a status
   (pending, ready) and the summary when ready, computed by a worker with an instance of its
   own, so it does not hold the request lock. This needs a decision on where the worker runs.

**Decided (2026-12-22):**
- **Saved scenarios only.** A custom scenario gets no distributions for now. A visitor's own
  parameter values give a new hash, so they would either fill the cache with scenarios
  visited once, or be recomputed again and again. A button that asks for distributions of a
  custom scenario may come later.
- **A management command** fills the summary cache for the saved scenarios, in place of a
  background worker for now.

### Step 6: distributions in the API, built (2026-12-22)

As proposed above, with the decisions taken:

- **`nodes.uncertainty.summaries`**: `node_distribution` and `impact_distribution` give a
  summary per year (mean, standard deviation, quantiles) processed as the deterministic
  `metric` and `impactMetric` are (goal filter, normalisation, sum over dimensions). They
  refuse (`DistributionUnavailable`) when `sample_size` is 0 or the active scenario is the
  custom one. A summary is cached for 30 days, renewed on each read, under a key made of the
  deterministic hashes of the nodes involved, the goal, the normalisation, the design and the
  quantiles.
- **GraphQL**: `InstanceType.monteCarlo { sampleSize }` (null when off),
  `NodeType.metricDistribution(goalId, quantiles)` and
  `NodeType.impactDistribution(targetNodeId, goalId, quantiles)`, returning
  `DistributionType { sampleSize, unit, values { year, forecast, mean, sd, quantiles { probability, value } } }`.
  The two fields are null in a custom scenario, an error when Monte Carlo is off. The target
  lookup of `impactMetric` is now shared with `impactDistribution`.
- **`manage.py compute_distributions <instance>... | --all`** fills the cache for the
  published model in each saved scenario: each outcome node, and each action's impact on each
  outcome node it reaches. `--scenario` limits it to named scenarios; `--no-impacts` to the
  outcome nodes.
- **Runs nest.** A sampled computation inside a request starts a cache run of its own, and
  the request's run cache is back when it ends (`Cache.start_run` keeps the outer run).
  Before, an inner run silently ended the outer one. `PerfContext` does not nest, so inside a
  run only the cache run is nested.

On instance A with every dataset uncertain (set in memory), N = 1000: the outcome's
distribution takes 7.9 s on the first request and 15 ms from the cache afterwards, and the
request's deterministic results are unchanged after it.

**A known gap in the cache key.** An impact measured from the baseline
(`action_impact_from_baseline`) also depends on the baseline scenario's settings, which the
key does not cover. The setting is rare and normally chosen once, during setup, so it is left
out: after changing it or the baseline scenario, run `compute_distributions --refresh`, or
impact summaries can stay stale for up to 30 days.

**Not yet:** distributions over dimensions, impact overviews, a button that asks for a custom
scenario's distributions, and the UI.

### Next steps (planned 2026-12-22)

Decided by Jouni: shared uncertain variables come next; entry by GraphQL mutation and by a
DVC format are planned side by side; the pilot is **finland-syke**, the national emissions
model with the national action plans, where the need for probabilities arose. Not
arlandria and no other NZP city.

**What the pilot implies.** finland-syke is a yaml-sourced instance. It reads every dataset
from DVC, produced by the extract scripts in `paths-data/models/finland/scripts/`
(`extract_kaisu3.py`, `extract_measures.py`, `extract_statfin.py`, `extract_finland.py`),
and holds no dataset rows in the database. Everything built so far samples only database
datasets (`SerializedDBDataset`), so the pilot needs the DVC route at least: DVC datasets must
carry distributions, and their runtime must sample them. Converting finland-syke to a
database-sourced instance would avoid that, but it would also move it away from its
producer scripts, so it is not the plan.

#### A. Shared uncertain variables (built 2026-12-23, below)

Today every data point with a distribution is a variable of its own, drawn independently.
Real uncertainty is usually shared (one emission factor for every year and region, one
assumption about an action's effectiveness for a whole series), and independent cells cancel
in sums: ten cells with independent 10 % errors give about 3 % on their total where a shared
error gives 10 %. Without sharing, totals look more certain than they are.

1. **The entity.** An uncertain variable belongs to an instance (later also to a framework or
   a module, so that cities or regions can share national factors). It has an id, a UUID, a
   name, a description, its sources and a typed distribution. Two roles:
   - a *factor*, a distribution with mean 1 (for example log-normal), which multiplies the
     cell's expected value: "the emission factors of heating fuels are uncertain by ±15 %";
   - a *value*, whose expectation is the cell's value; used where one number appears in
     several places.
2. **The reference.** A data point either has a distribution of its own (as now) or refers
   to a variable with a role. Variable ids become `variable:<uuid>` beside `datapoint:<uuid>`,
   so the sampler draws each variable once per sample and every cell that refers to it uses
   that draw. The seeds keep working as now, so every scenario still sees the same samples.
3. **Uncertain global parameters.** The national action plans are largely assumptions
   (effectiveness, uptake, timing) held in parameters rather than data. `run_samples` already
   takes parameter distributions; the vector path does not. Plan: a number parameter may
   refer to a variable, and in an `AllSamples` run its value is a sample vector. Nodes that
   read parameters as scalars run per sample until they are ported, by the existing fallback.
4. **Correlation between different variables** (a rank correlation) is left for later.
   Sharing covers the common case, perfect correlation.
5. **Tests.** The spread of a sum with shared against independent cells; the same samples in
   every scenario; a parameter variable against the loop.

#### A, built (2026-12-23)

As planned, with three choices the plan left open:

- **Variables live in the instance spec**, not in a table of their own:
  `InstanceModelSpec.uncertain_variables`, a list of `UncertainVariableSpec` (`nodes.uncertainty.variables`:
  uuid, id, name, description, distribution, sources). A YAML instance declares them under
  `uncertain_variables:`, a module declares them for every city that includes it (merged as global
  parameters are: the city's fields win, two includes declaring one id is an error), a template
  gives them to its members (composed by uuid, like shapes), and a database instance stores them
  with its spec. One path serves the yaml-sourced pilot and database instances alike. A YAML
  variable's uuid is minted from the instance and the identifier unless given.
- **The role is on the reference, and only `factor` exists.** A reference is
  `{kind: variable, variable: <id>, role: factor}` (`VariableReference`). As a factor, the variable's
  draws are divided by its expectation (`factor_samples`), so the value it multiplies stays the
  expectation exactly. A range form rarely has an expectation of 1 (a lognormal range of 0.85–1.15
  has 1.0016), so normalising is better than requiring it. The draws need not be continuous: a Poisson count
  of 2 gives factors 0, 0.5, 1, ..., which turn a cell holding two plants' expected total into the
  total of 0, 1, 2, ... plants. Only an expectation of zero is refused, because no factor of it
  keeps a nonzero value as the expectation.
  The *value* role is left out: a data point's value would then be derived from the variable, and
  every referring point would have to be rewritten whenever the variable changes, which needs the
  write path of B2. `role` is a field, so adding it changes no stored reference.
- **A reference names the variable by identifier**, resolved against the instance that reads the
  data. A framework's or a module's dataset can then refer to `fuel_factor` and each instance
  supplies its own. The draws are keyed by the variable's uuid (`variable:<uuid>`), so they survive
  a rename of the variable, though the references must then be renamed too.

What reads them:

- **Data points.** `DataPointDistribution.spec` and `DataPointSnapshot.distribution` hold a
  `DataPointUncertainty`: a distribution of its own or a reference (the field keeps its name, so
  snapshots and hashes from before are unchanged). `set_data_point_distribution` accepts a
  reference and leaves the value as entered. `DatasetSnapshot.to_sample_frame(dimensions, design,
  variables)` gives a referring cell its value times the factor; the payload store passes the
  context's variables and keys its sample frames by them. An unknown variable is an error when the
  dataset is sampled (`UnknownVariableError`), not when the reference is written, because the
  dataset may be read by several instances.
- **Parameters.** `NumberParameter.uncertainty` holds a reference (left out of the dump when
  absent). The parameter's value, whichever scenario or visitor set it, is the expectation, and
  sample *i* multiplies it by factor *i* (`nodes.uncertainty.parameters`). The reference loop sets
  it per sample and notifies, as any parameter change does. In a run of every sample at once, a
  node that reads one (`Parameter.is_read_by`: its own, or a global one it subscribes to) is
  computed once per sample with the sample's value set, whether or not its class is vectorised,
  and its output is then a sample vector like any other. The parameter's hash names the sample
  mode rather than the value of the sample being computed, so a hash worked out inside that loop
  is the all-samples hash. The YAML parser refuses a global parameter that refers to an undeclared
  variable.
- **Summaries.** A factor changes the samples without changing any deterministic value, so the
  summary cache key now includes `Context.uncertain_variables_hash` (key version 2).

**Not covered yet:**

- A dataset transformation (in a binding) that reads an uncertain parameter is refused in a run
  of every sample at once, because the dataset is processed once for all samples there and would
  read the expectation. The reference loop handles it. An edge transformation that reads one is
  not detected.
- A node class that reads a global parameter without declaring it in `global_parameters` is not
  found by `is_read_by`, so in a run of every sample at once it would read the expectation.
- `InstanceGraph.uncertain_node_ids` does not count nodes that read uncertain parameters: which
  nodes read a global parameter is known only from the runtime subscriptions.
- No GraphQL type or mutation exposes variables yet (B2). DVC datasets refer to them since B1.

Tests: `src/nodes/tests/test_uncertain_variables.py`. A sum of ten cells sharing a variable keeps
the variable's relative spread, where ten independent cells give about a third of it. A factor
keeps each value as its expectation, and the cells referring to it move together. The YAML
declares variables, mints stable uuids, and refuses a reference to an undeclared one. A module's
variable merges into the city's. A parameter referring to a variable gives the same samples in
the loop and in a run of every sample at once, keeps its draws when a scenario changes its value,
and leaves the deterministic value and hash as they were. A database instance samples two
datasets referring to one variable with the same draws. The summary key changes with a variable.

#### B. Entering distributions: two routes

Both routes use one canonical form: the typed distribution (`nodes.uncertainty.distributions`,
a `kind` with named parameters) serialised as JSON, and the variable entity of A. Validation
lives in one place, so a distribution entered by either route is the same object.

**B1. DVC format** (needed for the pilot; built 2026-12-23, see *B1, built* below)

- **Shape.** For each uncertain metric, a companion column `<metric>__dist` holding the
  distribution as JSON, or a reference `{"variable": "<id>", "role": "factor"}`; null where
  a cell is certain. Variables are declared in the dataset's metadata (`variables:` beside
  `metrics:`), or, when several datasets share them, in a dataset of their own that the
  others refer to. The metric's metadata says `uncertain: true`, as the database side does.
- **Producers.** The extract scripts write the companion columns, for example from the
  ranges SYKE publishes or from documented expert judgement, with sources in the metadata as
  for any value.
- **Runtime.** The DVC dataset runtime builds a sample frame from the companion column, as
  `DatasetSnapshot.to_sample_frame` does for database rows, so a yaml-sourced instance samples
  without a database.
- **Import.** `load_dvc_dataset` carries the distributions into `DataPointDistribution`, so a
  database-sourced instance that imports the dataset keeps them. `upload_new_dataset` and
  `dataset_status` learn the companion columns.
- **For:** bulk, reproducible, reviewed in git, fits the producer scripts of the pilot.
  **Against:** a second runtime path beside the database one, and a file format to version.

**B1, built (2026-12-23).** `datasets/dvc_distributions.py` defines the format; the runtime,
the import and the upload use it.

- **Format.** A string column `<metric>__dist` beside a metric holds, per row, the JSON of one
  of the forms `DataPointDistribution` stores (`DataPointUncertaintyAdapter`): a distribution
  of the cell's own, or a reference `{"kind": "variable", "variable": "<id>"}` (`role` defaults
  to `factor`). The reference needs `kind`, unlike the sketch above, so that both forms are
  one discriminated type on every route. A null is a certain cell.
- **The companion column is the declaration on the DVC side.** A metric with one is sampled in
  a Monte Carlo run, whether or not any of its cells has a distribution, as a metric declared
  uncertain is on the database side. A companion column of no metric is an error.
- **Variables are the instance's**, not declared in the dataset's metadata as sketched above:
  A resolves references against the reading instance, so a YAML instance (or a module it
  includes) declares them in `uncertain_variables:`. A dataset can then be shared by several
  instances, each with its own variables.
- **The value is the expectation.** Beside a distribution of the cell's own, the value may be
  left empty, and is then filled with the expectation; a value that is given must agree with
  it within a relative 1e-6, or loading refuses it. Beside a reference, the value is the one
  the variable multiplies.
- **Draws by cell.** A cell's own distribution is sampled as
  `dvc:<dataset>:<metric>:<index column=value|...>` (`cell_variable_id`), so every binding of
  the dataset, every scenario and every row order reads the same draws. A dataset without
  index columns cannot carry one, and two rows giving a distribution for one cell are an error.
- **Runtime** (`DVCDataset._convert_dvc_dataset`). The deterministic model reads the values
  with the companion columns dropped. A run of every sample reads each uncertain metric as
  sample vectors, and a run of one sample its element of them, drawn once per design and set
  of variables. The prepared-dataset cache is skipped in a sample run. Both stores build
  their sample columns with `nodes.uncertainty.cells`, which `DatasetSnapshot.to_sample_frame`
  now uses too, so the database and DVC routes cannot come to sample differently. Only
  `DVCDataset` itself samples: a subclass with a pipeline of its own (`GenericDataset`, the
  framework datasets) has not been shown to carry vectors, so it refuses a source with
  companion columns in an instance that samples at all, rather than computing from
  expectations (`samples_distributions`, off for each subclass that does not set it). The
  source shape (`dvc_shapes`) leaves the companion columns out.
- **Import.** `load_dvc_dataset` writes each cell's distribution to `DataPointDistribution`,
  with the value as the expectation. The DVC data is the dataset's data: a data point without
  a distribution in it loses the one it had, because a distribution left behind would
  disagree with the value the import wrote. A distribution for a metric that the dataset does
  not declare uncertain is refused, with the instruction to declare it in the module and
  sync first; the module's declaration decides, as on every route.
- **Upload.** `upload_new_dataset` takes an optional `Distribution` column in the long format
  (one row per cell, with a `Year` column; refused in the wide format, where a row holds a cell
  per year). It pivots the column into `<metric>__dist` beside the values, keeps it out of the
  index and of snake-casing, checks it and fills the empty values with expectations before the
  push.

Not done in B1:

- `dataset_status` and `dataset_inventory` do not compare distributions between the database
  and DVC: they count cells, and a change of distribution alone shows as `current`.
- `InstanceGraph.uncertain_node_ids` still reads declarations only, so a DVC dataset whose
  metric has a companion column but no `uncertain: true` in the module is sampled at run
  time without the graph knowing. Recording the uncertain metrics in the source shape would
  let the graph know without loading.
- The other subclasses of `DVCDataset` cannot sample; each needs its pipeline checked with
  vectors, as `DVCDataset`'s was in step 5.
- A database-sourced instance that imports the dataset samples its cells as data points
  (`datapoint:<uuid>`), so its draws differ from the DVC route's, as a copy's do.

Tests: `src/datasets/tests/test_dvc_distributions.py`. The deterministic frame holds the
expectations; a value disagreeing with its expectation, unreadable JSON and a companion column
of no metric are refused with the cell named. The sample frame draws own distributions by cell
(the same whatever the row order) and references as the variable's factor, keeps an empty cell
empty, and refuses an undeclared variable and a cell given twice. A node reading a DVC dataset
gives the expected samples in the loop and in a run of every sample at once, and the
deterministic value afterwards; `GenericDataset` refuses. `load_dvc_dataset` writes and removes
distributions and refuses an undeclared metric. The upload pivots the column and refuses a
wrong value.

**B2. GraphQL mutation** (for city users and the data studio)

- `setDataPointDistribution(dataPoint, distribution | variable reference)` and its clearing;
  create, edit and delete for variables; `uncertain` on a metric; a query that describes the
  distribution kinds and their fields, so that the entry form is built from the schema.
- **The value follows the distribution.** With a distribution, a data point's value is its
  expectation. Editing the value of such a cell is refused, or clears the distribution after
  confirmation, so that the two never disagree (the editor guard on the later list).
- **Audit.** The distribution is part of the dataset snapshot, so its changes are recorded in
  revisions like the value's.
- **For:** database-sourced instances, city users, immediate validation, audit.
  **Against:** UI work in the data studio (another repository); not for bulk entry.

**Order.** The canonical form and A first; then B1, because the pilot needs it; then B2,
when a database-sourced instance or city users need to enter distributions. B2's backend is
small once the canonical form exists, and can be built earlier if the data studio is ready.

#### C. The finland-syke pilot

1. Choose the uncertain quantities with the SYKE material: emission factors, activity
   projections, the effects of the action plan's measures. Each becomes a variable (A) with a
   source, documented in `paths-data/models/finland/`.
2. Extend the extract scripts to write them (B1); upload; bump the pin.
3. Set `sample_size` for finland-syke (1000 to start); check the run against the loop in all
   modes as for instances A–C; measure the time and port whatever falls back to per-sample.
4. `compute_distributions finland-syke` after each deploy; a first view in paths-ui: a band
   on the outcome and an impact range for each measure.
5. Questions that the pilot should answer: which uncertainties dominate the national total
   (a first step toward value of information, which is a discussion of its own), and how
   likely the national targets are met.

#### C, first pass (2026-12-23)

**What is uncertain.** Only the ranges the mid-term climate plan prints itself (YM 2025:33
Table 4, the government programme's transport measures that raise emissions): lowering the fuel
tax 0.06–0.14 Mt a year, and three measures whose lower bound is zero, which the model had left
out: the flexibility mechanism of the distribution obligation 0–0.5, its lower penalty fees
0–0.15 (2026) and 0–0.45 (2027), and ending the climate-based grant for public transport
0–0.05. Each is uniform over the printed range. Emission factors and activity projections wait
for sources.

- **One variable per measure, as a factor on the midpoint.** The dataset stores the midpoint,
  and every year of a measure refers to the same variable (`{kind: variable, variable: …}` in
  `emission_change__dist`), so the years move together: a measure's effect is uncertain, not
  each year's separately. The extractor checks that a range keeps one proportion between its
  ends in every year, which is what lets a single factor carry it, and writes the variables to
  a file that the instance's `uncertain_variables:` repeats. A zero year has no reference.
- **The deterministic model uses the expectations** (decided 2026-12-23). The plan itself
  counts the lower bounds; the model now counts the midpoints, so `kaisu_programme` is
  0.315 Mt higher in 2030 (28.88 → 29.19 Mt without land use, against the Climate Act's
  28.79), 0.39 in 2026 and 0.54 in 2027.

**Verified** against the dataset the uploader would write (its own `build_dvc_frame`, put in
the context instead of the pinned copy):

- 1040 outputs (130 nodes, 8 scenarios) compute. The other seven scenarios are unchanged in
  every node, and in `kaisu_programme` only the fuel tax action and the three totals it feeds
  change, by the sums above.
- Every sample of the vectorised run equals the loop's (N = 40, four years). N = 1000: 2030
  is 29.19 ± 0.15 Mt (5–95 %: 28.97–29.42; the analytic standard deviation of the three
  uniforms is 0.147). The smallest sample, 28.91, is above the limit: with these ranges alone
  the programme misses 2030 in every sample, since even the lower bounds give 28.88. Each
  measure's impact reproduces its printed range (fuel tax 0.06–0.14, flexibility 0–0.5,
  penalty fees 0–0.45 in 2027 and zero from 2028).

**Ported for the pilot.** The first N = 1000 run took 90 s. Two things still fell back to a
loop over samples:

- `AdditiveNode2` was not marked vectorised, though everything it does (`add_with_dims`,
  `coalesce_df`, unit conversion) takes vectors. Marked; 46 s.
- `extend_future` on a binding ran per sample, in each of the 25 actions reading the uncertain
  dataset. It decides by whether a value is null, which for a vector means null in every
  sample, so it now takes vectors unless a vector is null in only some samples
  (`_WHOLE_ROW_VECTOR_KINDS` in `nodes/transforms.py`; the test shows the per-sample result
  differs there once the frame carries a `reported` qualifier). 2.3 s, against about 190 s for
  the loop.

An action's impact at N = 1000 takes about 4 s.

**Uploaded** (2026-12-23): with the dataset pinned, all 1040 outputs equal the verified run,
to rounding (1e-15).

**Found while testing.** `instance.monteCarlo` was null for a yaml-sourced instance: the
minimal spec stored for one had no `sample_size`. It now carries it (`YAML_SPEC_VERSION` 7).

**The probability of meeting a goal** (2026-12-23). Each year of `metricDistribution` has
`probabilityAtOrBelowGoal`, the share of samples at or below the goal, among the samples that
have a value. The goal is the one `goalId` names, or else the node's goal without dimensions,
as the `goals` field chooses; its values are those `NodeGoalsEntry.get_values` gives
(interpolated and normalised as there). Goals do not say which side meets them, so the field
names the side it counts: for an emission goal it is the probability of meeting it, for a goal
met from above one minus it. It is null in years the goal has no value for and in impact
distributions. The goal's values are part of the summary's cache key, since editing a goal
leaves its id unchanged. On finland-syke, `keito_emissions_excl_lulucf` in `kaisu_programme`
has 0 in 2030, 2040 and 2050.

**Left for later in C.** A view in paths-ui (C4); uncertainties with sources beyond Table 4,
above all the WEM projection itself, and the question of which dominate (C1, C5). The WEM
projection is done in the second pass, below.

#### C, second pass: the baseline's own uncertainty (2026-12-23)

**Where the spread comes from.** The best evidence for the error of today's baseline is the
error of earlier ones. Finland's biennial reports to the UNFCCC (2013, 2015, 2019) print their
WM projection by sector, and Statistics Finland's inventory gives what happened. Measured ÷
projected change since each report's base year, root mean square of its logarithm at 7–9 years
ahead: energy excluding transport 0.47, industrial processes 0.22, transport 0.13, waste 0.12,
agriculture 0.02. Every error went the same way (emissions fell faster than projected), and the
EEA's *Projections in hindsight* (2015) shows the same for 2010. The analysis, its caveats and
the decision are in paths-data (`models/finland`, `scripts/wem_hindsight.py`, finding F22,
decision 16); this section records what the model needed.

**The decision.** A lognormal factor with mean 1 per sector, so the deterministic run stays the
published scenario and the past bias counts as spread rather than shift; the spread grows with
the square root of the years ahead. The square root fits the record: one report's total errors at
4, 9 and 14 years grow about that fast.

**`VariableReference.exponent`.** A spread that grows over a series, with every year moving
together, is one draw used with a different width in each year. A reference may now raise its
variable to a power k before the factor is taken: X^k / E[X^k]. For a lognormal X with log-scale
parameters mu and sigma, X^k is lognormal with log-scale sd k sigma, and E[X^k] =
exp(k mu + k² sigma² / 2) is exact, so the factor keeps mean 1. Other distributions refuse an
exponent: their powers have no closed-form expectation, and a non-positive draw has no power. An
exponent of 1 is not stored, so no existing reference changes; 0 gives exactly 1. Cells with the
same variable and different exponents share the draw (`cells.draw_cells` keys factors by both),
which `test_uncertain_variables.py` checks.

**finland-syke.** `vtt/keito/keito_wem_wam_sector_emissions` refers, in each scenario year of WEM
and WAM, to the variable of its sector with k = sqrt((year − 2023) / 8): 2023 is the last
inventory year the KEITO runs start from, 8 the mean horizon the spread was measured at. Five
variables, independent of each other; technical sinks stay certain. N = 1000, 2030:

| Scenario | Deterministic | 5 % | Median | 95 % |
|---|---|---|---|---|
| `baseline` (WEM) | 29.42 | 20.5 | 28.2 | 42.5 |
| `kaisu_programme` | 29.19 | 20.3 | 27.9 | 42.0 |
| a long-term scenario (FIN), first | 29.50 | 29.50 | 29.50 | 29.50 |

The deterministic outputs are unchanged (all 1040), the sample means equal them, and the loop
equals the vectorised run. `probabilityAtOrBelowGoal` for `kaisu_programme` in 2030 goes from 0
to 0.56. The long-term scenarios come out certain: their sector pathway actions are the scenario
minus WEM, read with the same draws, so the error cancels. That fits scenarios that state where
each sector ends up; if they should carry the baseline's error too, a pathway would have to read
WEM's expectation, which nothing offers yet. With the sectors independent, the total's log-scale
sd in 2030 is 0.23, where the record gives 0.28 at that horizon; the past errors all went the same
way. Both are left to the modeller (paths-data F23).

**Two formula fixes it needed.** The pathway actions made a sampled run take 104 s for N = 1000
(2.3 s before), because they ran per sample. `FormulaAction` had inherited `vectorised = False`
from `ActionNode`, first among its bases, so its formula was never checked; it now decides from
its formula as `FormulaNode` does (the disabled action's constant is the same in every sample, as
in `GenericAction`). And `coalesce_df`, which `PathsExt.coalesce_df` already handles for vectors
(step 5, second round), is now among the formula functions that take them. Both are covered in
`test_formula_sample_vectors.py`, a formula node and a formula action each equal to the formula
on each sample. The run now takes 5.3 s.

**The long-term scenarios carry the error too** (2026-12-24). The modeller chose to give the
scenario years of `vtt/keito/keito_lts_emissions` the same references, sector by sector, so a
pathway is LTS × X − WEM × X and a long-term scenario comes out as LTS × X: the error a proportion
of each scenario's level. The alternative, a pathway reading WEM's expectation, would have given
every scenario WEM's error in Mt and needed a mechanism that does not exist. `keito_fin` in 2030 is
now 20.6–42.4 Mt (90 %); the deterministic outputs are unchanged. The smaller spread of the total
(independent sectors) is accepted: correlations could only be guessed.

That made the run 21 s, because both scenario datasets use the `extend` transform, which ran per
sample. Its implementation (`extend_last_historical_value_pl`) already fills each sample on its
own through `sample_frames.forward_fill` and `fill_null`, so `extend` is now in `_VECTOR_KINDS`;
`test_sample_vectors.py` runs the extension test for it as for `extend_future`, with whole-row
and single-sample nulls, and checks that it takes the vectors. The run takes 1.0 s for N = 1000.


