# Notation Keys: Why a Value Is Missing, Carried Through the Model

*Produced by Claude Opus 5.5 on 2026-12-09.*
*Responsible: Jouni Tuomisto.*

## The need

GHG inventory frameworks do not let a gap pass as a zero. The GPC (Global Protocol for
Community-Scale Greenhouse Gas Inventories) marks every cell that has no value with a
**notation key**:

| Key | Meaning |
|---|---|
| **NO** | Not occurring: the activity does not happen in the city. |
| **IE** | Included elsewhere: the emissions are counted in another row, which the key names. |
| **NE** | Not estimated: the activity occurs, but no estimate was made. |
| **C** | Confidential: the value exists and is in the totals, but it may not be shown on its own. |

A model has to keep these keys through its arithmetic. A sector total containing an NE row is
incomplete, and the reader must be told so. A total made only of NO rows is NO, not zero. A C
value is summed but never displayed by itself.

The first GPC city model is being built without notation keys, on purpose: comparing its values
with an existing inventory is worth doing before the machinery exists. This plan is for the
round after that.

## What exists

**Evidence per data point.** `frameworks.models.DataPointEvidence` stores, for each data point,
a `kind` and an optional quality grade. `DataEvidenceKind` has four values: `observed`,
`estimated`, `explicit_zero` and `provider_default`. `explicit_zero` ("confirmed zero") is
already the NO key under another name.

**Qualifier propagation.** `common.qualifiers` carries meta columns through every node
operation, with one rule per kind of column (`docs/plans/qualifier-propagation.md`). There are
three kinds:

- `REPORTED`: any/all flags;
- `COVERED_SCORE`: a score weighted by |value|, the BISKO data-quality rule;
- `SOURCES`: a union of provenance.

**Evidence reaches the model only partly:**

- `attach_evidence_qualifiers` turns a data point's quality grade into a `COVERED_SCORE`
  qualifier.
- The evidence **kind** is stored but never propagated.

**Evidence enters only through the database.** The wide CSV format
(`docs/dataset-csv-format.md`) has reserved per-row columns `Source` and `Comment`, but no
evidence column. Neither `upload_new_dataset` nor `load_dvc_dataset` writes `DataPointEvidence`.
An instance that reads its datasets straight from DVC therefore has no evidence at all.

**The catalogue comes from a framework.** `frameworks.qualifiers.qualifier_catalog_for_instance`
returns only the built-in `reported` qualifier for an instance that is not a framework member
or template.

## Proposal

### 1. Notation keys are evidence kinds; confidentiality is a separate flag

NO, IE and NE say **why there is no value**. `observed`, `estimated` and `provider_default` say
**how a value was obtained**. The two sets are mutually exclusive for a single cell, so they
belong in one field. Extend `DataEvidenceKind`:

| Kind | Notation key | Value |
|---|---|---|
| `observed`, `estimated`, `provider_default` | — | present |
| `explicit_zero` | NO | zero or null |
| `included_elsewhere` (new) | IE | null; a `Comment` names the row that holds it |
| `not_estimated` (new) | NE | null |

**C is not a kind.** A confidential value is still observed or estimated. Confidentiality is a
statement about disclosure, so it is a separate boolean, `confidential`, on `DataPointEvidence`.

The NO, IE, NE and C labels belong to the GPC vocabulary. They are a display mapping over these
kinds, so another framework can label the same states its own way.

### 2. A built-in `evidence` qualifier, independent of frameworks

Kinds are not framework vocabulary: they mean the same thing in every instance. So the
qualifier that carries them is **built in**, like `reported`, and works for a standalone
instance with no framework. That closes the catalogue gap for notation keys without changing
the instance spec. Quality schemes stay framework-owned.

**Payload**, per cell: which kinds occur among the cell's contributions, plus whether any
contribution is confidential. This is a struct of booleans, in the same family as `REPORTED`'s
any/all.

**Propagation** is a new strategy. This is the fourth kind, which is the trigger for
`qualifier-propagation.md` item 1: replace the closed enum with registered strategy classes
first, then add this one as a class.

| Operation | Rule |
|---|---|
| Sum, and reduction over a dimension | OR of each flag. |
| Product (activity × factor) | OR of each flag. In the derived state, an NO activity makes the product NO, whatever the factor. |
| Choose (`prefer_by_year`, coalesce) | The chosen side's flags. |
| Fill and carry-over | The source cell's flags, plus `estimated`, because a filled value is an estimate. |
| Subtraction of a subset | The minuend's flags. |

**The state shown to the reader** is derived from the flags, not stored:

- every contribution `explicit_zero` → **NO**;
- any `not_estimated` → **incomplete**, listing the NE rows;
- any `confidential` → the value is shown at this level, but not at the confidential component's level.

**A value-weighted share comes later, if needed.** An example is "share of this total that rests
on provider defaults", which is what a comparison of two models' data needs would use. It is the
`COVERED_SCORE` arithmetic applied per kind, so it can be added without changing the payload's
meaning.

### 3. Completeness as a shape requirement

Required groups in a shape already carry qualifier requirements
(`QualifierRequirement` in `nodes/shapes.py`). A GPC reporting level then declares: "every
required cell has a value or one of `explicit_zero`, `included_elsewhere`, `not_estimated`." A
missing key becomes a structural problem, reported like other shape violations, rather than a
separate check.

### 4. The CSV → DVC → database path

Evidence has to travel the standard path, not only through the database:

1. **CSV.** A new reserved per-row column, `Evidence`, holding a kind identifier. The GPC keys
   are accepted as aliases. A second reserved column, `Confidential`, holds a boolean. Both
   follow the granularity rules `Comment` already has (per dimension combination and per
   metric; see "Granularity" in `dataset-csv-format.md`). An NE or IE cell is a row with an empty
   value and a key.
2. **`upload_new_dataset`** validates the identifiers and writes the columns to the parquet file
   beside `Source` and `Comment`.
3. **`load_dvc_dataset`** creates a `DataPointEvidence` row for each cell that carries a key.
   Null-valued data points are already imported for template cells, so NE and IE cells have a
   data point to attach to. Re-import keeps existing evidence in the same way it keeps comments.
4. **DVC-read datasets** (YAML instances) attach the `evidence` qualifier straight from the
   parquet columns. Otherwise the same model would compute different qualifiers depending on
   where its data happens to live.

### 5. Display

Showing NE as "not estimated" rather than as an empty cell, an incomplete total with its
marker, and a suppressed confidential cell is all frontend work. It needs Juha's design, both in
data studio entry (choosing a kind for an empty cell) and in the public graphs and tables.

## Sequence

1. Strategy refactor of the combiners (`qualifier-propagation.md` item 1). No behaviour change;
   the existing conformance test (`test_qualifier_conformance.py`) must stay green.
2. Extend `DataEvidenceKind` and add `confidential` (migration).
3. The built-in `evidence` qualifier and its strategy, with unit tests for every operation in
   the rule table. Add it to the conformance test.
4. CSV, upload and import (§4), including the DVC-read path.
5. Shape qualifier requirement for completeness.
6. Frontend display and entry.
7. The GPC module adopts it: keys on its city datasets and the completeness requirement on its
   BASIC shape.

Steps 1–3 can be reviewed and merged on their own. Step 4 depends on 2. Step 6 depends on 3.

## Open questions

- **Q1. `explicit_zero` as NO.** Is a confirmed zero always "not occurring"? A city that measured
  zero (a closed landfill, say) is NO in GPC terms. Before reusing the kind, check that no
  current use of `explicit_zero` means something else.
- **Q2. Where IE points to.** A `Comment` is enough for a human reader. A machine-checkable
  reference to the row that holds the value would let the model verify that the row exists, but
  it needs a cell address format the model does not have yet.
- **Q3. Moving `DataPointEvidence`.** It lives in `frameworks` because quality levels are
  framework-owned. If kinds become a framework-independent concept, the model may belong in
  `datasets`, with only the grade staying framework-specific.
- **Q4. Can data studio already set the kind?** I have not checked whether the evidence
  mutations expose `kind` in the user interface.
