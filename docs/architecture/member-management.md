# BISKO member management

`InstanceMemberAssignment` stores one municipal account's role and suspension
state. `InstanceMemberEvent` records role and lifecycle changes with an actor;
its retention date survives reactivation. The legacy instance role groups are
the active authorization projection. Existing group members are backfilled
into assignments by migration `nodes.0079`.

Municipal roles are `ADMIN`, `EDITOR`, `REVIEWER`, and `VIEWER`. An editor may
change data and finalise a balance but cannot use `instanceAdmin` member
mutations. `SUPER_ADMIN` remains an operator role and cannot be assigned by
municipal member management. The `addUserToInstance` and
`inviteUserToInstance` mutations accept a role and default to admin for old
clients. Invitations store that role for registration. `changeUserRole`,
`suspendUser`, and `reactivateUser` operate on one account. The old
`removeUserFromInstance` mutation now suspends rather than erasing its member
record. A suspended account loses its instance groups and selected instance;
the user and attributed data remain. The assignment records a retention date
five years after suspension.

The BISKO framework sets `max_user_accounts_per_instance` to five. Active
municipal accounts and pending invitations each consume one seat; suspended
members and operator accounts do not. The instance row is locked while changing
membership or reserving an invitation, so concurrent requests cannot claim the
same final seat. The instance GraphQL type exposes `memberSeatLimit` and
`memberSeatsInUse` to member administrators.

This field on `Framework` is the current per-instance seat policy. A separate
`License` model, with dates and state allocation, is still planned. The seat
limit does not represent a licence record. The test database covers the
membership lifecycle; usable Data Studio accounts are created through Kausal
OIDC. `configs/pruefstadt-bisko.yaml` enables user management for the review
fixture, and its existing database spec must be updated when that instance has
already been persisted.

## Enabling user management

The Users page and the member mutations require `features.enable_user_management` in
the instance's draft spec (`require_user_management_enabled`); publishing is not needed.

- A YAML-sourced instance sets it in its YAML. Once the instance is in the database,
  `sync_instance_to_db` carries it there.
- An instance under a framework takes it from `Framework.enable_user_management` (on
  for BISKO). The flag is copied into the spec when the instance is created under the
  framework and whenever BISKO activation reconciles it, so a later
  `setup_bisko --publish` restores it. An instance made a framework member another way,
  such as a converted test city, keeps the value it had. YAML sync is refused for such
  an instance, so set the flag in its spec:

  ```bash
  python manage.py shell_plus --quiet-load -c "
  ic = InstanceConfig.objects.get(identifier='<instance>')
  spec = ic.spec
  spec.features.enable_user_management = True
  ic.spec = spec
  ic.save(update_fields=['spec'])
  "
  ```

## Two records of membership

A member is recorded twice: in `InstanceMemberAssignment`, which the Users page reads,
and in the instance's role group, which permissions use. Saving a user in the Wagtail
user form rewrites their groups, and can remove the role group while the assignment row
stays. The Users page then still lists the person with their role, but permissions treat
them as a non-member: for instance, they cannot be added to a person group ("Only active
members of this instance can be added to its groups"). Changing the role on the Users
page restores the group. Which record should be the source of truth is an open question
(question 5 in `docs/plans/dataset-contributor-access.md`).

## Person groups and dataset grants

Instance admins can gather members into person groups and grant datasets to a group or a
person, as editor or viewer. A member who can edit only through such grants is a dataset
contributor, and sees only the dataset part of the model editor. See *Dataset grants and
contributors* in `permissions.md`.

## Sign-in-only instances

An instance can be closed to anonymous visitors, its public pages included. Set
`features.is_protected: true` in its YAML or spec, or the `InstanceConfig.is_protected`
column in the admin. The instance is protected when either is set
(`InstanceConfig.requires_sign_in`), and GraphQL reports this as `isProtected`.

- **Backend.** `DetermineInstanceContextExtension` (`paths/schema_context.py`) refuses an
  anonymous request with the error code `instance_protected`. The exception is an
  operation whose root fields are all in `SIGN_IN_ROOT_FIELDS` (`registerUser`,
  `framework`, `__typename`), so that an invitee can register. The exception doesn't
  extend to other fields: an operation that also asks for `instance` is refused.
- **paths-ui.** The proxy sends a visitor with no session to `<basePath>/auth/sign-in`.
  The root layout catches `instance_protected` and renders the auth pages without the
  instance's data, so the visitor sees no error page.
- **Any signed-in Paths account passes.** The check is for a signed-in user, not for a
  member of this instance. Membership decides what a user can edit, not whether they
  can view the site.

### Giving people access

Paths and Watch have separate user databases, so a city's Watch accounts can't be
copied over. Invite people instead:

1. Turn on `features.enable_user_management` (see above).
2. Open the model editor's Users page and invite each person, usually with the Viewer
   role.

The invitation email links to the registration page. For a framework member, the link
comes from `Framework.accept_invitation_url`. For a standalone instance, it is the
instance's own site, `<site URL>/auth/register?invitation_code=…`
(`_resolve_accept_url` in `nodes/notifications.py`). The instance therefore needs a
site URL. If sending fails, the mutation rolls back and leaves no invitation behind.

### Signing in

Accounts created on the registration page are not staff. They sign in on the Paths
site, which hands over to the backend's login page with `next=/o/authorize/…`. The
login page's email check (`check_login_method` in `admin_site/api.py`) admits a
non-staff account only with such a `next`. Someone who opens `/admin/login/` directly,
or lands there after logging out of Wagtail, is told to sign in on their site instead,
with links to the sites they are an active member of.
