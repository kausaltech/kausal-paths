# Framework sector dimensions built on shared facets

*Produced by Claude Opus 5.5 on 2026-12-09.*
*Responsible: Jouni Tuomisto.*

Paths models report emissions by sector in several frameworks: the GPC, the Covenant of Mayors,
BISKO, the Finnish ALas, Hinku and HSY methods, Ireland's LACAP. Each framework has its own sector
list, and today each list exists as an ad hoc dimension: `gpc_sector` in
`configs/frameworks/standard_dims.yaml`, `sector` in the BISKO module, `alas_sector` and
`emission_sector` in individual instances. Nothing states how the lists relate, so a figure cannot
be carried from one framework to another without reading the methods again.

This plan defines a registry of framework sector dimensions with fixed categories, and a way to
convert data between them that is exact wherever the frameworks allow it and says so where they
do not.

The comparison it builds on is the sector crosswalk in paths-data
(`modules/gpc/docs/sector-crosswalk.md`), which maps every GPC subsector to IPCC 2006, the
Covenant of Mayors, BISKO, LACAP, ALas/Hinku and HSY from the primary sources.


## 1. Decisions already made

- **No dimension is renamed.** A dimension id is a column name in every dataset that uses it, in
  DVC and in the database, so a rename spills into data. Existing dimensions keep their ids and
  *declare* which framework dimension they are (§4).
- **Framework dimensions are copied into instances, not referenced.** A change to a shared
  dimension that reaches every instance at once is what made `standard_dims.yaml` a problem.
  Framework models copy the dimension once, cities inherit it from the framework model, and
  updates are pulled on purpose. The registry is the source to copy from and to check drift
  against, never a live dependency.
- **Facets are only as fine as some framework requires.** A facet exists because a framework
  draws a boundary along it, and its categories are the ones some framework needs. Nothing is
  added for completeness.
- **Scope comes out of the GPC id** (§3).
- **Hinku offsets are a category** of `alas_sector`, as `emission_compensation` is today (§3).
- **A conversion that needs a split crashes.** How models will supply split shares is not known
  yet, so the first version refuses to convert a category that a facet must split, and names the
  facet (§7).
- **Framework categories are not shapes** (§5, *Relation to shapes*).
- **Facets are ordinary dimensions**, with a required English label like any dimension, and
  optional labels in other languages.
- **Conversion errors are in English only**, like the other model errors.
- **Plan first, then implement**, starting with a pilot (§8).


## 2. Why pairwise mappings do not work

The obvious design is a mapping table per pair of frameworks, with a helper dimension wherever one
category is broader than the other. The crosswalk shows that most relations are not of the
broader-narrower kind; the frameworks cut across each other:

- BISKO's *commerce, trade, services* (GHD) is part of GPC I.2, plus the manufacturers of I.3 with
  fewer than 20 employees, plus I.5. GPC I.2 is in turn split between GHD and BISKO's *municipal
  facilities*. Neither side is broader.
- ALas sorts by how energy is used (district heating, oil heating, electric heating, consumer
  electricity, …) and then by user; the GPC sorts by user. ALas *district heating* spans GPC I.1,
  I.2, I.3 and I.5, and GPC I.1 spans six ALas sectors.

Pairwise tables would need a different helper for each pair, and the number of tables grows with
the square of the number of frameworks.


## 3. Concepts

### Facets

A **facet** is an ordinary dimension that describes one property of an emission source. A
combination of one category from every facet is an **atom**: the finest unit any framework
distinguishes. The candidate facets, each with the frameworks that force it:

| Facet | Categories (indicative) | Needed by |
|---|---|---|
| `activity` | IPCC 2006 categories, coarsened to what the frameworks use (1A1, 1A2, 1A3a–e, 1A4a–c, 1B, 2, 3A, 3B, 3C, 4A–4D, upstream chains, and a non-IPCC value for credits) | All; the backbone. The credit value exists for Hinku |
| `user_sector` | residential, commercial and institutional, manufacturing and construction, agriculture/forestry/fishing, energy industries, transport | GPC I.x, BISKO, ALas and HSY subsectors |
| `energy_delivery` | direct combustion, grid electricity, grid heat, none (non-energy) | GPC scope 1 vs 2; ALas, HSY |
| `energy_carrier` | district heat, electricity, heating oil, gas, wood, other fossil, ambient heat | ALas and HSY sector lists |
| `end_use` | space heating, other | ALas and HSY separate heating electricity from consumer electricity |
| `boundary` | inside, outside, transboundary | GPC scope 1 vs 3 (waste, transport) |
| `ets` | ETS, effort-sharing | Covenant of Mayors, ALas, Hinku |
| `municipal` | municipal, other | Covenant of Mayors, BISKO |
| `firm_size` | under 20 employees, 20 or more | BISKO only |
| `traffic_origin` | own, through-traffic | Hinku |
| `waste_origin` | municipal, industrial | Hinku |

The pilot (§8) settles the list. A facet a framework needs only inside one sector is still a facet;
it simply has a single `any` value everywhere else.

### Framework dimensions

A **framework dimension** is a fixed list of categories, each defined as a **selection over
facets**: for each facet, the categories it covers, or all of them. For example:

- BISKO `commerce_trade_services` = `user_sector` ∈ {commercial and institutional, agriculture/forestry/fishing}
  and `municipal` = other, ∪ `user_sector` = manufacturing and `firm_size` = under 20.
- ALas district heating, residential = `energy_carrier` = district heat and `user_sector` = residential.
- GPC I.2 = `activity` = 1A4a, whatever `municipal` is.

Registry ids carry the framework as a specifier: `gpc_sector`, `com_sector`, `bisko_sector`,
`alas_sector`, `hsy_sector`, `lacap_sector`. A dimension called plain `sector` that declares no
framework is outside the system: the model may use it freely, and nothing converts it.

Offsets are categories too. Hinku's credits (local wind, solar and biogas, plants owned or bought
elsewhere, additional land-use measures) are categories of `alas_sector`, defined over an
`activity` value for credits. Every other framework excludes that value, so a conversion from
`alas_sector` reports the credits as **excluded by B** and never nets them into another
framework's total.

Every framework dimension holds **all** of its framework's categories, used or not, so that a
missing category means the framework has none. For the GPC that adds I.4.4, the III.x.3 lines
and VI.1, which `gpc_sector` lacks today.

### Scope is a facet, not part of the GPC id

The current `gpc_sector` ids fold the scope into the sector (`i11` is I.1 scope 1), which is how
Paths came to have `ii53`, a line the GPC does not have, and to lack III.x.3. The registry's
`gpc_sector` is the GPC subsector (I.1 … VI.1), and scope follows from `energy_delivery` and
`boundary`. The scope-specific reporting lines (`i11`, `i12`, …) become a second framework
dimension, `gpc_reporting_line`, defined over the same facets. Existing models keep using it under
their current dimension id `gpc_sector` (§4).

### Mapping verdicts

For each category of A against framework B, the registry computes one of:

| Verdict | Meaning | Conversion |
|---|---|---|
| **exact** | the A category lies inside one B category | relabel, then sum |
| **split by facet F** | the A category overlaps several B categories, and facet F separates them | possible only if the data carry F; F is the helper dimension |
| **excluded by B** | B leaves the source out on purpose (ALas aviation, BISKO's side balance, Hinku's ETS industry) | dropped, and reported as excluded |
| **no category in B** | B has no place for it, and no rule excludes it | an error: a gap in the registry or in B |

"Excluded" and "no category" are kept apart because the first is a statement about B and the
second is a defect.

### Method differences

A mapping converts categories, not numbers. Some frameworks measure the same category in different
ways:

- ALas counts cars by where they are registered; HSY and the GPC's geographic method by where they
  drive.
- BISKO's factors include the upstream chain; the others do not.
- HSY uses five-year moving averages for the electricity factor and heat consumption.

A category pair can carry a **method note**. A conversion passes the note on, so that a converted
figure is not read as comparable with one measured by B's own method.


## 4. How instances use framework dimensions

### Copying

A command copies a framework dimension into an instance or framework model, in YAML or in the
database spec. The copy records where it came from:

```yaml
dimensions:
- id: sector                  # the id this instance's datasets use; never renamed
  conforms_to:
    dimension: bisko_sector
    version: …                # what identifies the registry version is open (§9)
  categories:
  - id: private_households    # BISKO has no codes of its own; the GPC would give I.1 here
    facets: {user_sector: residential}
  - id: commerce_trade_services
    facets: ...
```

- `conforms_to` declares which framework dimension this is. Without it a dimension is outside the
  system.
- `facets` on each category is copied with it, so that conversions run inside the instance from
  its own copies, and the registry is never read at runtime.
- An existing category whose id differs from the registry's states the correspondence
  (`registry_id: …`), so that no category is renamed either.

### Drift

A status command compares each declared dimension with the registry: categories added or removed,
facet selections changed, labels changed. It reports, as `dataset_status` does; pulling an update
is a separate, deliberate step. For framework models the update goes into the framework model, and
member cities receive it through the existing framework sync.

### `DimensionCategory` changes

`DimensionCategory` (`src/nodes/dimensions.py`) gains `framework_code`, `facets` and `registry_id`,
all optional; `Dimension` gains `conforms_to`. A dimension without them behaves exactly as today.


## 5. Registry format and location

The registry lives in kausal-paths, because the copy command and the validation need it and the
framework definitions are public:

```
configs/sector_registry/
  facets.yaml                 # every facet and its categories
  gpc_sector.yaml             # one file per framework dimension
  gpc_reporting_line.yaml
  bisko_sector.yaml
  ...
```

A framework dimension file:

```yaml
id: bisko_sector
framework: BISKO
source: Agentur für kommunalen Klimaschutz, BISKO method paper, July 2024, §3.1–3.2
version: …                    # open (§9)
excludes:                     # sources the framework leaves out on purpose
- selection: {activity: [2, 3A, 3B, 3C, 4A, 4B, 4C, 4D]}
  note: Outside the Basisbilanz; at most estimated in the side balance.
categories:
- id: private_households
  label_de: Private Haushalte
  label_en: Private households
  selection: {user_sector: residential}
- id: commerce_trade_services
  label_de: Gewerbe, Handel, Dienstleistungen
  label_en: Commerce, trade, services
  selection:
    any_of:
    - {user_sector: [commercial_institutional, agriculture], municipal: other}
    - {user_sector: manufacturing, firm_size: under_20}
method_notes:
- with: gpc_sector
  note: BISKO factors include upstream chains (GPC VI.1).
```

A Pydantic model loads and validates the registry. Category ids follow `^[a-z0-9_]+$`.

### Relation to shapes

A framework category over facets resembles a shape combination
(`docs/architecture/shapes.md`), and reusing the shape machinery is tempting: shapes already have
framework ownership, inheritance through the template pin, copies per instance, GraphQL and a
static check that projects combinations forward through binding filters. Framework categories
are nevertheless **not** shapes, for these reasons:

- **A combination is a point, a category is a region.** `ShapeCombinationSpec` names exactly one
  category in each of the shape's dimensions (`ShapeSpec.validate_own_content`), with no
  wildcard, set or union. A framework category says "residential, whatever the carrier, inside the
  boundary, municipal or not". Writing it as points means enumerating atoms: over the candidate
  facets the full product is several hundred thousand tuples, and even the atoms that occur run to
  thousands.
- **Widening combinations changes behaviour that is in production.** The entry grid renders one row
  per combination (`dataset_category_domain()`), closed shapes refuse values outside the points,
  required groups are satisfied per point, and the static check compares point sets. All of them
  serve `bisko-base` instances today. Set-valued combinations would have to be given a meaning in
  each of these places, and any mistake would show up as wrong entry forms or wrongly blocked
  submissions in BISKO.
- **A shape needs its dimensions in the instance.** Combinations refer to dimension and category
  identities of the instance's catalogue, so every instance that declared framework categories as
  shapes would also carry every facet dimension, whether it converts anything or not.
- **Shapes surface to users.** The editor lists all of an instance's shapes, local and inherited.
  Dozens of framework-category shapes would appear beside the BISKO entry shapes city users work
  with.
- **The registry's concepts have no place in a shape:** the `excludes` list, the four verdicts and
  method notes.

What is reused instead:

- **Conventions**: framework ownership, copying with provenance, and the rule that a
  municipality's record holds references, not copies, where inheritance is wanted.
- **The forward projection** in `nodes/constraints/shape_check.py` (filters restrict, assignment
  adds a coordinate, flattening merges). A static check that a conversion will not hit a split can
  push a dataset's declared categories forward through a binding the same way. The code is to be
  factored out rather than duplicated.
- **Shapes as an output of the registry.** Where a framework *requires* data (GPC BASIC
  completeness, the CoM key sectors), the registry can generate an ordinary shape over the
  framework dimension, whose combinations are points: the lines of `gpc_reporting_line` that BASIC requires, for instance.
  Shapes then keep doing what they do, entry grids and requirements, and the registry does
  classification.

## 6. Validation

Tests fail when:

- two categories of one framework dimension overlap;
- a framework dimension, together with its `excludes`, does not cover the whole facet space within
  the framework's scope;
- a selection names a facet or facet category that does not exist;
- a category id is invalid, or two categories share one;
- a mapping between two registered dimensions yields **no category** anywhere, unless the gap is
  listed as known.

The crosswalk table in paths-data is then **generated** from the registry, with the method notes,
instead of being maintained by hand.


## 7. Converting data at runtime

A conversion from A to B is a binding transformation or a node (to be decided in the pilot):

- **exact** categories are relabelled and summed;
- **split** categories need the helper facet in the data. If the data lack it, the conversion
  **fails loudly**: an exception that names the category, the target categories it overlaps and the
  facet that would separate them. There is no fallback to shares, defaults or proportional
  allocation in the first version, because how models will supply splits is not yet known (§9);
- **excluded** rows are dropped, and the dropped total is reported, not silently discarded;
- **no category** is an error.

The conversion reads the facets from the two dimension copies in the instance, so it works the same
in YAML and DB instances.


## 8. Pilot

GPC, BISKO and ALas over stationary energy (GPC I.1–I.8), because it contains both hard cases:

- BISKO GHD against GPC I.2/I.3/I.5 (needs `municipal` and `firm_size`);
- ALas district heating and electric heating against GPC I.x (needs `energy_carrier`, `end_use`
  and `energy_delivery`).

The pilot is done when:

1. the facets for stationary energy are fixed;
2. the three dimensions are written and pass validation;
3. the computed verdicts reproduce the stationary-energy rows of the hand-written crosswalk, and
   every difference is explained either as an error in the crosswalk or as a facet to add;
4. one conversion runs on real data: an ALas-sorted dataset to `gpc_sector`, and a BISKO end-energy
   dataset to `gpc_sector`.

Then the rest of the GPC sectors, then the Covenant of Mayors, HSY, Hinku (as ALas plus
exclusions and offsets) and LACAP.


## 9. Open questions

1. **How splits are supplied.** Once models need to convert into a framework whose categories a
   facet must split, the shares have to come from somewhere: a dataset of shares, an action or a
   node. Until a real case shows which, a split crashes (§7).
2. **Versions of frameworks.** GPC 1.1, BISKO 2024 and ALas 1.6 will change, and so will the
   registry's own definitions of them. Undecided: one file per framework version or one file with
   a history, and what a copy in an instance records to say which version it came from. Facts to
   take into account:
   - Framework templates are pinned to database revisions (`docs/architecture/template-inheritance.md`),
     not to anything in git.
   - Production images contain no git history (`.git/` is in `.dockerignore`); a deployment knows
     only its own commit, through `GIT_REV`. A server can therefore compare an instance's copy with
     the registry file it has, but not with an earlier version of that file.
   - A copy made from a working tree with uncommitted changes would record a version that does not
     contain what was copied, whatever the identifier is.

## 10. Steps

1. Write `facets.yaml` and the Pydantic models for facets and framework dimensions, with the
   validation tests.
2. Pilot: stationary energy for GPC, BISKO and ALas; compare the verdicts with the crosswalk.
3. Add `conforms_to`, `facets`, `framework_code` and `registry_id` to the dimension models, and the
   copy and status commands.
4. Declare the existing `gpc_sector`, BISKO `sector` and `alas_sector` dimensions, without changing
   any id.
5. The conversion transformation, on the pilot's data, crashing on splits; factor the forward
   projection out of `shape_check.py` for its static check.
6. The remaining sectors and frameworks; generate the crosswalk from the registry.
7. Retire `standard_dims.yaml` once nothing includes it.
