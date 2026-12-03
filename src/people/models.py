from __future__ import annotations

import contextlib
import uuid
from typing import TYPE_CHECKING, ClassVar, override

from django.db import models
from django.db.models import Q
from django.utils.html import format_html
from django.utils.translation import gettext_lazy as _
from modelcluster.fields import ParentalKey
from modelcluster.models import ClusterableModel
from modeltrans.manager import MultilingualQuerySet
from wagtail.search import index

from loguru import logger

from kausal_common.datasets.models import Dataset

# from wagtail.images.rect import Rect
from kausal_common.models.permissions import PermissionedModel, PermissionedQuerySet
from kausal_common.models.types import MLModelManager, ModelManager
from kausal_common.models.uuid import UUIDIdentifiedModel
from kausal_common.people.models import (
    BasePerson,
    ObjectGroupPermissionBase,
    ObjectPersonPermissionBase,
)

from paths.types import PathsModel, PathsQuerySet

from orgs.models import Organization
from users.models import User

if TYPE_CHECKING:
    from django.db.models import ForeignKey
    from django.http import HttpRequest

    from kausal_common.models.types import FK, M2M

    from nodes.models import InstanceConfig
    from people.permission_policy import PersonPermissionPolicy
    from people.permissions import PersonGroupPermissionPolicy


class PersonQuerySet(MultilingualQuerySet['Person'], PermissionedQuerySet['Person']):  # type: ignore[override]
    def available_for_instance(self, instance: InstanceConfig):
        related = Organization.objects.filter(id=instance.organization_id)
        # TODO: Replace with the following if / when we add `related_organizations` to InstanceConfig
        # related = Organization.objects.filter(id=instance.organization_id) | instance.related_organizations.all()
        q = Q(pk__in=[])  # always false; Q() doesn't cut it; https://stackoverflow.com/a/39001190/14595546
        for org in related:
            q |= Q(organization__path__startswith=org.path)
        return self.filter(q)


if TYPE_CHECKING:

    class PersonManager(MLModelManager['Person', PersonQuerySet]): ...

else:
    PersonManager = MLModelManager.from_queryset(PersonQuerySet)


class Person(PermissionedModel, BasePerson):
    objects: ClassVar[PersonManager] = PersonManager()

    search_fields = BasePerson.search_fields + [
        index.SearchField('first_name'),
        index.SearchField('last_name'),
        index.SearchField('email'),
        index.SearchField('title'),
    ]

    class Meta:
        verbose_name = _('Person')
        verbose_name_plural = _('People')
        ordering = ['last_name', 'first_name', 'id']

    def __str__(self):
        return f'{self.first_name} {self.last_name}'

    def __rich_repr__(self):
        yield 'first_name', self.first_name
        yield 'last_name', self.last_name
        yield 'email', self.email

    def download_avatar(self):
        # Since this is a base implementation, we'll return None
        # Subclasses can override this to implement actual avatar downloading
        return None

    @override
    def get_avatar_url(self, request: HttpRequest | None = None, size: str | None = None) -> str | None:
        if not self.image:
            return None
        try:
            with self.image.open():
                pass
        except FileNotFoundError:
            logger.info('Avatar file for %s not found' % self)
            return None
        return self.image.url

    def avatar(self, request: HttpRequest | None = None) -> str:
        avatar_url = self.get_avatar_url(request, size='50x50')
        if not avatar_url:
            return ''
        return format_html('<span class="avatar"><img src="{}" /></span>', avatar_url)

    @classmethod
    def get_or_create_for_user(cls, user: User, organization: Organization) -> Person:
        """
        Return the user's Person, creating one linked to the user if there is none.

        Grants are held by persons, but users who register through the model editor get no
        Person. This creates one without going through `save()`, which would run
        `create_corresponding_user()`: that makes the user staff, which admits them to the
        Wagtail admin, and overwrites their name. Joining a group must not change either.
        """
        person = cls.objects.filter(user=user).first()
        if person is not None:
            return person
        unlinked = cls.objects.filter(email__iexact=user.email, user__isnull=True).first()
        if unlinked is not None:
            cls.objects.filter(pk=unlinked.pk).update(user=user)
            unlinked.user = user
            return unlinked
        person = cls(
            first_name=user.first_name,
            last_name=user.last_name,
            email=user.email,
            organization=organization,
            user=user,
        )
        super(BasePerson, person).save()
        return person

    @override
    def create_corresponding_user(self):
        user = self.get_corresponding_user()
        email = self.email.lower()
        if user:
            created = False
            email_changed = user.email.lower() != email
            if email_changed:
                # If we change the email address to that of an existing deactivated user, we need to deactivate the
                # user with the old email address (done after this returns because it returns a user different from
                # `self.user`) and re-activate the user with the new email address (done further down in this method).
                with contextlib.suppress(User.DoesNotExist):
                    user = User.objects.get(email__iexact=email, is_active=False)
        else:
            user = User(
                email=email,
                uuid=uuid.uuid4(),
            )
            created = True
            email_changed = False

        if not created and not user.is_active:
            # Probably the user has been deactivated because the person has been deleted. Reactivate it.
            user.is_active = True
            reactivated = True
        else:
            reactivated = False

        set_password = created or reactivated or email_changed
        if set_password:
            # client = self.get_client_for_email_domain() # TODO: Add this if we implement clients
            # if client is not None and client.auth_backend:
            #     user.set_unusable_password()
            # else:
            user.set_password(str(uuid.uuid4()))

        user.first_name = self.first_name
        user.last_name = self.last_name
        user.email = email
        user.is_staff = True
        user.save()
        return user

    def visible_for_user(self, user, **_kwargs) -> bool:
        # By default, make the person visible to all authenticated users
        # and to the person themselves
        if not user.is_authenticated:
            return False

        # Person is always visible to themselves
        if user == self.user:
            return True

        # Person is visible to users in the same organization
        if user.person and user.person.organization == self.organization:
            return True

        return False

    @classmethod
    def permission_policy(cls) -> PersonPermissionPolicy:
        from .permission_policy import PersonPermissionPolicy

        return PersonPermissionPolicy()


class PersonGroupQuerySet(PathsQuerySet['PersonGroup']):
    pass


if TYPE_CHECKING:

    class _PersonGroupManager(ModelManager['PersonGroup', PersonGroupQuerySet]): ...

else:
    _PersonGroupManager = ModelManager.from_queryset(PersonGroupQuerySet)


class PersonGroupManager(_PersonGroupManager):
    """Model manager for PersonGroup."""


class PersonGroup(UUIDIdentifiedModel, PathsModel, ClusterableModel):
    """
    Group of persons for various purposes such as assigning permissions on certain models or model instances.

    In contrast to Django groups, names don't have to be globally unique.
    """

    instance: FK[InstanceConfig] = models.ForeignKey(
        'nodes.InstanceConfig', on_delete=models.CASCADE, related_name='person_groups'
    )
    name = models.CharField(max_length=200)
    persons: M2M[Person, PersonGroupMember] = models.ManyToManyField(
        Person,
        through='PersonGroupMember',
        related_name='person_groups',
    )

    objects: ClassVar[PersonGroupManager] = PersonGroupManager()

    class Meta:
        ordering = ['instance', 'name']
        constraints = [
            models.UniqueConstraint(
                fields=['instance', 'name'],
                name='unique_person_group_name_per_instance',
            ),
        ]

    @classmethod
    def permission_policy(cls) -> PersonGroupPermissionPolicy:
        from .permissions import PersonGroupPermissionPolicy

        return PersonGroupPermissionPolicy()

    def __str__(self) -> str:
        return self.name


class PersonGroupMember(models.Model):
    group = ParentalKey(PersonGroup, on_delete=models.CASCADE, related_name='persons_edges')
    person = models.ForeignKey(Person, on_delete=models.CASCADE, related_name='groups_edges')

    class Meta:
        ordering = ['group', 'person']
        verbose_name = _('Group member')
        verbose_name_plural = _('Group members')

    def __str__(self) -> str:
        return f'{self.person} ∈ {self.group}'


if TYPE_CHECKING:

    class DatasetGroupPermission(ObjectGroupPermissionBase[Dataset]):
        object: FK[Dataset] = ForeignKey(Dataset, on_delete=models.CASCADE, related_name='group_permissions')

        _default_manager: ClassVar[models.Manager[DatasetGroupPermission]]

    class DatasetPersonPermission(ObjectPersonPermissionBase[Dataset]):
        object: FK[Dataset] = ForeignKey(Dataset, on_delete=models.CASCADE, related_name='person_permissions')

        _default_manager: ClassVar[models.Manager[DatasetPersonPermission]]

else:
    # Grants are on the dataset, not its schema: delegating a dataset's data must not let the grantee edit its
    # schema. Dataset is not a ClusterableModel, so these use a plain ForeignKey rather than
    # `create_permission_membership_models`, whose ParentalKey requires one.
    class DatasetGroupPermission(ObjectGroupPermissionBase):
        object = models.ForeignKey(Dataset, on_delete=models.CASCADE, related_name='group_permissions')

        class Meta:
            unique_together = (('group', 'object'),)
            ordering = ['object', 'group']

    class DatasetPersonPermission(ObjectPersonPermissionBase):
        object = models.ForeignKey(Dataset, on_delete=models.CASCADE, related_name='person_permissions')

        class Meta:
            unique_together = (('person', 'object'),)
            ordering = ['object', 'person']
