# Dataset contributors: topic groups and a datasets-only editor

*Produced by Claude Opus 5.5 on 2026-12-01.*
*Responsible: Jouni Tuomisto.*

Status: draft. Decisions 1–6 are Jouni's (2026-12-01). To be discussed with Juha before
any work starts; the questions for him are at the end.

## Why

A city admin should be able to hand a set of datasets to the people who know the
data (the building office, the energy utility contact, the transport planner) without
giving them the model. Those people should see only their datasets, edit the numbers,
and see what their edits do. An admin reviews and publishes.

The backend for this exists. The way to use it does not:

- An admin cannot grant a dataset to anyone. The only grant UI was removed in September
  2026 and nothing replaced it.
- A person who holds only dataset grants cannot open the model editor at all.

One production instance already uses the intended structure: a city's development
instance organises its datasets into eleven topic groups (buildings, mobility,
electricity, district heating, waste, targets, ...) with 113 editor grants over 77
datasets. Its groups have no members who are not admins already, so nothing is
broken for anyone today, but nobody can extend the setup either.

## Current state (2026-12-01)

**History.**

1. Jun–Jul 2025: person and group roles (`viewer`, `editor`, `admin`) on
   `DatasetSchema`, with "Person permissions" and "Group permissions" inline panels on
   the dataset schema's Wagtail admin form (`kausal_common` 2116de9).
2. Oct 2025: the permission policy, the `adminable_instances` check and the admin menu
   honour the grants, so a grantee with no instance role still reaches the admin.
3. 24–25 Sep 2026 (`kausal_common` ec30ae0, kausal-paths f0383767): grants moved from
   the schema to the dataset (`people/0008` copies them), so that a dataset's data can be
   delegated without its structure (`docs/plans/node-owned-datasets.md`, decision 12).
   The panels were removed. `Dataset` is not a `ClusterableModel`, so the same inline
   panel cannot simply be put back.

Kausal Watch has no equivalent. Its datasets inherit access from their scope (the
action's or indicator's contact persons and organisation admins), and the concrete grant
models in `kausal_common` exist only under `IS_PATHS`.

**What already works.**

| Piece | Where |
|---|---|
| Grant models `DatasetGroupPermission`, `DatasetPersonPermission` | `src/people/models.py` |
| Grants honoured for dataset view and change | `_dataset_grant_q`, `src/paths/dataset_permission_policy.py` |
| A grant makes the dataset's instance *viewable* | `InstanceConfigPermissionPolicy.construct_perm_q`, `src/nodes/models.py` |
| Grantees get admin access (`SubsectorAdminRole`) | `src/people/signals.py`, `src/users/signals.py` |
| Person groups, managed in Wagtail settings | `src/people/person_group_admin.py` |
| Editor dataset list filtered by `viewable_by(user)` | `InstanceEditorFields.datasets`, `src/nodes/graphql/types/instance.py` |
| Dataset writes checked per dataset (`for_action='change'`) | `dataset_editor`, `src/nodes/graphql/editor.py` |
| Dataset UI follows per-dataset `userPermissions` | `DatasetList.tsx`, `DatasetEditor.tsx`, `useIsEntityReadOnly` |
| Data edits reach only the draft; visitors see the published revision's pinned dataset revision | `src/datasets/editions.py` |
| Data edits run in a change operation, are recorded, and set `has_unpublished_changes`, so admins are offered Publish | `gql_change_operation` in `src/datasets/graphql/editor.py`; `change_operation` in `src/nodes/change_ops.py` |

**What is missing.**

- No GraphQL type or mutation reads or writes grants or person groups.
- The model editor's front door, `EditorAccessGate`, requires `instance.editor`, which
  requires `change` on the instance (`_instance_editor_allowed`). So does the
  `instanceEditor` mutation root (`src/nodes/graphql/editor.py`, `instance_editor`).
  A grant gives only `view` on the instance.
- Draft preview requires an instance admin or editor role (`user_can_preview_draft`), so
  a grantee cannot see the effect of their own edits anywhere.
- Grants hang on `Person`, but the editor's Users page and the invitation flow work with
  `User` and never create a `Person`. In one regional database, 17 of 68 active users
  have no `Person`.

## Decisions

1. **The grant panel comes back, in the model editor.** Instance admins manage it next to
   the dataset, not in Wagtail.
2. **Group grants only.** Person grants stay in the model and the policy, but get no UI
   until someone needs them.
3. **Two roles: `viewer` and `editor`.** Deleting a dataset stays with the instance
   admins; the UI does not offer the dataset `admin` role.
4. **Behind `enable_user_management`**, like the Users page.
5. **A separate, narrow entry point for contributors.** The existing `instance.editor`
   check is not loosened.
6. **Contributor edits reach visitors only when an admin publishes**, so that an admin
   can review them first. That is how draft and published already work. A contributor
   should be able to see what their edits do before that.

## Design

### A. Grants and groups (backend)

GraphQL, for instance admins, gated on `enable_user_management`:

- `instance.editor.personGroups`: id, name, members (as `User`s).
- `Dataset.groupGrants`: group and role. Visible to instance admins only.
- Mutations under the existing `instanceAdmin(instanceId)` root in
  `src/users/graphql/mutations.py`:
  `createPersonGroup`, `renamePersonGroup`, `deletePersonGroup`,
  `addGroupMember(groupId, userId)`, `removeGroupMember`,
  `setDatasetGroupRole(datasetId, groupId, role: VIEWER | EDITOR)`,
  `removeDatasetGroupRole(datasetId, groupId)`.

Rules:

- Members are picked from the instance's members (the Users page list). Adding a user
  creates their `Person` when there is none.
- A group belongs to one instance (`PersonGroup.instance`); a grant must stay within it.
- The existing signals keep `SubsectorAdminRole` in step with grants. Whether
  contributors still need Wagtail admin access once contributor mode exists is an open
  question.
- Every mutation records a change event, so grant changes show in the change history.

### B. The contributor entry point (backend)

A user is a **contributor** on an instance when they hold a grant on at least one of its
datasets, whatever their instance role.

- **Query:** `instance.contributor` returns `null` unless the user is a contributor (or
  has `instance.editor`). It exposes only:
  - `datasets`: the datasets the user may view, as `InstanceEditorFields.datasets` already
    builds them with `viewable_by`.
  - `dataset(id)`: one of them.
  - `effects(datasetId)`: see C.
- **Mutation root:** `instanceContributor(instanceId)`, which admits contributors and
  exposes only `datasetEditor(datasetId)`, reusing `DatasetEditorMutation` unchanged. The
  per-dataset `change` check there is the actual guard; the root only lets the request
  through.
- Schema edits stay out of reach: the schema policy already limits grantees to reading
  structure. Creating datasets and data sources is not exposed.

Nothing under `InstanceEditorFields` or `InstanceEditorMutation` changes, so the existing
editor surface keeps its single check.

### C. Seeing the effect of an edit

A contributor edits the draft and cannot preview it. Two ways to close that gap:

- **Option 1: let contributors preview the whole draft.** Extend `user_can_preview_draft`
  to contributors, and they can open the public UI in draft preview. It is little work,
  but it shows the entire draft model, including admins' unfinished work, which is the
  opposite of the focused view.
- **Option 2 (recommended): an Effects panel in the dataset editor.** For the nodes the
  dataset feeds, and for the instance's outcome node (the one the active goal is on),
  show draft against published by year, with the difference. Exposed only through
  `instance.contributor.effects(datasetId)`, and computed with the comparison that
  `compare_draft_published` already does (`compare_outputs`), moved out of the management
  command into a module both can use.

Option 2 reads the draft for a few nodes only, so nothing else of the draft is exposed.
It also serves admins reviewing a contributor's edit: the same panel tells them what
publishing that dataset would change.

### D. UI (kausal-paths-ui)

Admin side:

- **Users page:** a Groups section to create, rename and delete groups and manage their
  members.
- **Dataset details panel:** an Access section listing the groups with their role, with
  add, change and remove. Shown to instance admins only.

Contributor side:

- `EditorAccessGate` gets a third outcome, *contributor*, decided by
  `instance.contributor` when `instance.editor` is null.
- In contributor mode the nav shows only Datasets, and the dataset list and editor query
  through `instance.contributor` and `instanceContributor`. The query documents are
  shared with editor mode through fragments.
- Hidden in contributor mode:
  - `DataPointChangeHistorySection`, which shows the whole instance's change history.
    A dataset-scoped history could replace it later.
  - `ConnectedNodeChips`, which queries the node editor. The Effects panel replaces it.
  - Creating datasets and data sources, metric editing, deleting datasets.
  - The draft/published toggle and Publish.
- A short notice that edits become public when an admin publishes them.

## Steps

1. Backend A, with tests: permissions per mutation, Person creation, scope checks.
2. UI for groups and the Access section. After this, admins can set up groups, and
   grantees keep using whatever they can reach today.
3. Backend B, with tests: a contributor sees only granted datasets, can write only those
   with `editor`, and is refused by every `instanceEditor` field and mutation.
4. UI contributor mode.
5. Effects (C, option 2), backend and UI.

Steps 1–2 and 3–4 are independent and can be built in parallel. Step 5 depends on 3.

Rough size, for someone who knows the code: 2–3 days for step 1, 2–3 for step 2, 3–5
for steps 3–4 together, 2–3 for step 5. These are estimates, not measurements.

## Questions for Juha

1. Was the grant panel deprioritised, or dropped for a reason that affects this plan?
2. Is the separate contributor entry point (B) acceptable, or does he see a better place
   for it, e.g. a scoped `InstanceEditorFields`?
3. How is a contributor admitted to an instance that requires authentication? Proposal:
   they are invited as instance viewers, and the group membership adds the datasets.
4. Should contributors keep `SubsectorAdminRole` and Wagtail admin access, or should the
   model editor be their only way in?
5. Effects: is the outcome node the right second target, or should the panel follow the
   graph downstream from the dataset's nodes?
