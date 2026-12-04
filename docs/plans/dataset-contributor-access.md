# Dataset contributors: topic groups and a datasets-only editor

*Produced by Claude Opus 5.5 on 2026-12-01.*
*Responsible: Jouni Tuomisto.*

Status: steps 1–4 are built (2026-12-04, branch `feat/dataset-group-grants` in both
repositories, pull request open, deployed to testing); step 5 waits until contributors
use it. Decisions 1–4 are Jouni's (2026-12-01); decisions 5–7 were settled with Juha on
2026-12-02, and decision 8 is Jouni's from the same day. The remaining questions for
Juha are at the end. The lasting description of the mechanism is in
`docs/architecture/permissions.md` (*Dataset grants and contributors*).

## Why

A city admin should be able to hand a set of datasets to the people who know the
data (the building office, the energy utility contact, the transport planner) without
giving them the model. Those people should see only their datasets and edit the
numbers. An admin reviews and publishes.

The backend for this exists. The way to use it does not:

- An admin cannot grant a dataset to anyone. The only grant UI was removed in September
  2026 and nothing replaced it. There was no particular reason; it went with a larger
  change.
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
  `instanceEditor` mutation root (`instance_editor` in `src/nodes/graphql/editor.py`).
  A grant gives only `view` on the instance.
- Every operation the editor UI sends under `/model` asks for the draft
  (`editorPreviewModeVar`, applied in `ApolloWrapper.tsx`), and the backend refuses
  draft preview to anyone without an instance admin or editor role
  (`user_can_preview_draft`, enforced in `_resolve_preview_source`,
  `src/paths/schema_context.py`). A grantee is refused before any field is resolved.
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
5. **Contributors enter through `instance.editor`, loosened** (Juha, 2026-12-02). There
   is no separate entry point. `instance.editor` and the `instanceEditor` mutation root
   admit contributors, and each field that is not about datasets refuses them.
6. **Contributor edits reach visitors only when an admin publishes**, so that an admin
   can review them first. That is how draft and published already work.
7. **Deferred: letting contributors see the effects of their edits.** It would be
   useful, but there is no clear design yet (see *Deferred* below).
8. **Contributors may read the draft for the whole request, as editors can** (Jouni,
   2026-12-02). The editor sends every operation with the draft selected, so without
   this the contributor's dataset editor fails. The UI shows a contributor only their
   own datasets. Through the API, though, the contributor can also read the draft of the
   instance's public model: nodes, their descriptions and graph links, computed results,
   actions, scenarios and goals, including admins' unpublished work. Computed results
   can show other datasets' draft values indirectly, where a node passes a dataset
   through. Editor-only fields stay closed (B), and other datasets' rows, comments and
   sources stay out of reach, because the dataset fields check each dataset.

   The alternative, the draft only within the contributor's own datasets and everything
   else published, was rejected for now. It is harder to build, and a contributor who
   checked their edits through the API would see the published results unchanged and
   conclude that the edit had failed. Whether the extra read access needs limiting is
   decided later (step 5).

   The public UI never asks for the draft (`ApolloWrapper.tsx` sends it only on `/model`
   routes), so none of this is visible outside the model editor.

## Note: Wagtail access is not changed now

Grantees currently get `SubsectorAdminRole` and with it the Wagtail admin
(`src/people/signals.py`, `src/users/signals.py`). Once contributors work in the model
editor they have no need for Wagtail: they work only on datasets, and they do not edit
pages. **This plan does not change that access.** It is not known how the customer
cities rely on it today, and removing it could cut someone off. Revisit it once the
contributor mode is in use, after checking who holds the role and what they do with it.

## Design

### A. Grants and groups (backend)

GraphQL, for instance admins (built on `feat/dataset-group-grants`, `src/people/graphql.py`):

- `instance.personGroups`: id (the group's new `uuid`), name, members (as `User`s). It sits
  beside `instance.users` and, like it, returns an empty list to anyone but an instance
  admin.
- `Dataset.groupGrants`: group and role. Instance admins only.
- Mutations merged into the existing `instanceAdmin(instanceId)` root, each also requiring
  `enable_user_management`:
  `createPersonGroup`, `renamePersonGroup`, `deletePersonGroup`,
  `addPersonGroupMember(groupId, userId)`, `removePersonGroupMember`,
  `setDatasetGroupRole(datasetId, groupId, role)`, `removeDatasetGroupRole(datasetId, groupId)`.
  The role enum `DatasetGrantRole` includes `ADMIN` so that an existing admin grant can be
  read, but `setDatasetGroupRole` refuses it.

Rules, as built:

- Members must be active members of the instance (`nodes.membership.is_active_member`).
  Adding a user without a `Person` creates one linked to their account
  (`Person.get_or_create_for_user`). That bypasses `Person.save()`, which would set the
  user's `is_staff` and so admit them to the Wagtail admin; joining a group changes
  neither.
- A group belongs to one instance (`PersonGroup.instance`); a grant must stay within it.
- `SubsectorAdminRole` is kept as the existing signals manage it. The mutations add one
  correction: removing a member and deleting a group recompute the access of the users
  who left. The `people.signals` handlers miss them (on removal they notify only the
  members who remain), so they kept the role and a stale instance list.
- **No change events.** The plan expected grant changes in the change history, but
  `change_operation` always marks the instance as having unpublished changes, and grants
  are not part of the draft. An audit trail for grants needs its own record, like
  `InstanceMemberEvent` for membership; not built.

**Found while building step 1.**

- **An instance viewer already sees every dataset of the instance**, through the role.
  A grant adds `change` for them, nothing to what they see. Only a user with no instance
  role sees exactly the granted datasets. This bears on question 4: contributors invited
  as viewers would see all datasets in the editor's list, editable only where granted,
  which is not the "only their own datasets" view of decision 8. Either contributors are
  admitted without an instance role (the grant alone makes the instance viewable to
  them), or contributor mode lists only the datasets they may change.
- **A suspended member keeps their dataset grants.** Suspension removes the instance
  roles, but `_dataset_grant_q` does not look at suspension, so the grants still give
  view and change. Not fixed in step 1; it belongs with the policy work of step 3.

**Found while building step 2.**

- **Instance membership is stored twice, and the two copies can disagree without any
  warning.** An instance role is an `InstanceMemberAssignment` row, which the Users page
  reads, and membership of the instance's role group (e.g. *Test City Admins*), which
  the permission policy reads. The Users page writes both. Wagtail's user editor saves
  the user's whole group list on every save (the "Roles" tab), so a save without the
  instance group ticked removes the role, and leaves the assignment row in place.
  Observed locally: a user added as admin on the Users page and then saved once in
  Wagtail (for an unrelated field) was still listed as "admin" on the Users page, had
  no access, and could not join a person group, because that check goes by the role
  groups. A role change on the Users page, or ticking the group in Wagtail, restores it.
  This predates the branch. Options: the Users page reads the role from the groups;
  Wagtail's user form stops saving instance role groups; or one copy is derived from
  the other. Question 5.
- **The Users page decided whether the viewer is an admin from whether the member list
  came back non-empty.** An instance with no owner and no members (common locally; no
  instance has an owner in the local `paths_de`) therefore told a superuser that only
  admins can manage users. `instance.viewerIsAdmin` now says it explicitly, and the
  Users page and both new sections use it.

### B. Loosening `instance.editor` (backend)

A user is a **contributor** on an instance when they hold a grant on at least one of its
datasets and have no instance role that already gives `change`.

**The entry checks.**

- `_instance_editor_allowed` admits instance editors as now, and contributors as well.
- The `instanceEditor` mutation root admits the same users.
- `instance.editor` gains a field saying which kind of access the user has, e.g.
  `access: FULL | DATASETS`, so that the UI does not have to infer it from failures.
- `user_can_preview_draft` admits contributors (decision 8). Without this, every editor
  query fails at `_resolve_preview_source`.

**The fields.** Everything under `instance.editor` and the mutation root was written on
the assumption that the entry check had already required `change` on the instance. That
is 30 fields on `InstanceEditorFields` and 57 on `InstanceEditorMutation` today, plus
`node.editor`, which has its own check and can stay as it is. After the change:

- **Open to contributors**, because they are about datasets and already check each
  dataset: `datasets`, `dataset`, the mutation `datasetEditor`, and the read-only
  context that the dataset editor needs (`dimensions`, `quantityKinds`, the dataset's
  validation violations and plausibility findings, `dataSources` for reading). Which of
  these the dataset editor really needs is settled while building the UI.
- **Closed to contributors**: everything else, including `spec`, `edges`, `hooks`,
  `changeHistory` (it covers the whole instance), publishing, and every node, edge,
  scenario and instance mutation.

The closing should be **default-deny**: a field is open to contributors only if it is
marked as such, so that a field added later is closed unless someone decides otherwise.
One way is a guard that the closed fields call, plus a test that walks the schema's
`InstanceEditorFields` and `InstanceEditorMutation` fields, calls each as a contributor,
and fails on any unmarked field that answers. The test is what keeps the loosening safe
as the editor grows.

The schema policy already limits grantees to reading a dataset's structure, so metric
and dimension changes stay refused at the object level. Creating datasets and data
sources stays closed.

**As built (step 3).**

- `nodes/editor_access.py` decides the access: `editor_access(user, instance)` is `FULL`
  for anyone with `change` on the instance, `DATASETS` for a contributor, and None
  otherwise. A contributor holds a grant (viewer or editor) on a dataset the instance
  governs, its nodes' included. A grant alone admits them; an instance role is not
  needed. A suspended member is no contributor, and neither is anyone on a locked
  instance, as editors are refused there too.
- `instance.editor` and the `instanceEditor` mutation root admit both. The mutation root
  no longer requires `change` before it looks at the access. `instance.editor.access`
  says which access the user has.
- `nodes/graphql/editor_guard.py` gives the default-deny: the `contributor_fields(...)`
  class decorator adds a guard to every field of the type except the ones it names. Open
  on `InstanceEditor`: `access`, the publish state (`configSource`, `isLocked`, `live`,
  `hasUnpublishedChanges`, `draftHeadToken`, `firstPublishedAt`, `lastPublishedAt`),
  `datasets`, `dataset`, `dataSources`, `dimensions` and `quantityKinds`. Open on
  `InstanceEditorMutation`: `datasetEditor` only. The test walks both types and fails on a
  field that is neither open nor guarded, and on any change to the open set.
- **A contributor's `datasets` and `dataset` are limited to the datasets granted to
  them**, whatever their instance role. This answers question 4 for the editor: a
  contributor invited as a viewer sees only their datasets there. Other queries (the
  public API, the draft for the whole request) still read what the viewer role allows,
  as decision 8 accepts.
- `user_can_preview_draft` admits contributors.
- `dataset_grant_q` (`paths/dataset_permission_policy.py`, public now) leaves out the
  datasets of instances where the user is suspended, so suspension ends the grants.
- `DatasetType.isEditable` now asks whether the user may change the dataset, not the
  whole instance, so a contributor's granted dataset no longer shows as protected. The
  instance-wide check, computed once per request, still comes first, so that editors
  cost no query per dataset (the query-count tests in `frameworks/tests/test_graph.py`).
- **Fixed on the way:** `setMetricValidationRules` did not check the schema, and relied on
  the entry check having required `change` on the instance. A grantee could have changed a
  dataset's rules. It now requires `change` on the metric, as the other metric mutations do.
- Closed for now, and needed by the UI in step 4: `changeHistory`, which the dataset
  panel's history section reads, covers the whole instance. A contributor's version would
  need filtering to their datasets.

### C. UI (kausal-paths-ui)

Admin side:

- **Users page:** a Groups section to create, rename and delete groups and manage their
  members.
- **Dataset details panel:** an Access section listing the groups with their role, with
  add, change and remove. Shown to instance admins only.

Contributor side:

- `EditorAccessGate` keeps using `instance.editor`, and reads the new access field to
  choose between the full editor and contributor mode.
- In contributor mode the nav shows only Datasets. The dataset list and editor use the
  same queries as in the full editor.
- Hidden in contributor mode:
  - `DataPointChangeHistorySection`, which shows the whole instance's change history.
    A dataset-scoped history could replace it later.
  - `ConnectedNodeChips`, which queries the node editor.
  - Creating datasets and data sources, metric editing, deleting datasets.
  - The draft/published toggle and Publish.
- A short notice that edits become public when an admin publishes them.

Hiding is for clarity only. The backend refuses the closed fields regardless, and the
UI must not rely on hiding for safety.

**As built (step 4).** `EditorAccessGate` reads `instance.editor.access` and provides it
through a React context (`model-editor/editorAccess.tsx`, `useIsDatasetContributor`).
A contributor who opens any other editor route is sent to the datasets; the datasets,
Settings and the model picker stay open to them. Besides the list above:

- The nav has only Datasets, and its title links there.
- Renaming a dataset is hidden, as are the dimension edit links, the connected-nodes
  section and the "Used by nodes" chips. The query behind the chips is skipped.
- A data source can be attached from the instance's library, but not defined anew.
- In an import or paste, a label that matches no category defaults to "discard"
  instead of "new category", and "new" is not offered, since creating categories
  changes the model's dimensions.
- The notice appears on the dataset list and on each dataset.

## Deferred: seeing the effects of an edit

A contributor edits the draft but has no way to see what the edit does to the model's
results. Today that is possible only in the nodes view, which contributors will not
have, and the public UI always shows the published model. Two ideas were considered,
and neither is settled:

- a draft preview of the public UI, which does not exist yet and is needed for other
  reasons too; it would show the whole draft model, including admins' unfinished work;
- an Effects panel in the dataset editor comparing draft and published for the nodes the
  dataset feeds and for the outcome node, reusing `compare_outputs` from the
  `compare_draft_published` command.

Decision 8 means a contributor's API access already reaches the draft results, so
neither idea needs new read permissions, only UI.

## Steps

1. Backend A, with tests: permissions per mutation, Person creation, scope checks.
2. UI for groups and the Access section. After this, admins can set up groups, and
   grantees keep whatever access they have today.
3. Backend B, with tests: a contributor sees only granted datasets, can write only those
   with `editor`, and is refused by every field not marked open (the schema-walking
   test).
4. UI contributor mode.
5. Later, once contributors use it: decide whether their API read access beyond what the
   UI shows (decision 8) needs limiting.

Steps 1–2 and 3–4 are independent and can be built in parallel.

Rough size, for someone who knows the code: 2–3 days for step 1, 2–3 for step 2, 3–5
for step 3 (most of it the guard and the test over 87 fields), 2–3 for step 4. These
are estimates, not measurements.

## Questions for Juha

1. **Draft access for contributors.** Decision 8 admits contributors to the draft for the
   whole request. Does he see a problem with that beyond the extra API read access the
   decision already accepts?
2. **The access field.** Is `instance.editor.access` (or a list of capabilities) the
   right way for the UI to know it is in contributor mode?
3. **Default-deny.** Does he agree with marking the open fields and testing that all
   others refuse, rather than adding checks field by field?
4. **Admission.** How is a contributor admitted to an instance that requires
   authentication? The first proposal, inviting them as instance viewers, gives them view
   on every dataset (see *Found while building step 1*), so the editor's list would show
   all of them. Should a contributor have no instance role at all, with the grant making
   the instance viewable to them? That would need a way to invite someone without a role,
   which the membership model does not have, and step 1 only lets instance members join a
   group. Step 3 settles the editor's part: a contributor sees only their datasets there,
   whatever their role, so inviting them as viewers works. What remains is whether the
   viewer role's wider read access outside the editor is acceptable, and that is step 5.
5. **Two records of membership.** Which should be the source of truth: the
   `InstanceMemberAssignment` row or the role group? Today a Wagtail user save can remove
   the group and leave the row (see *Found while building step 2*). Should Wagtail's user
   form stop saving instance role groups, or should the Users page read the groups?
