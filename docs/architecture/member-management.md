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
