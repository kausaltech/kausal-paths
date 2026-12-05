"""Checks shared by the instance-admin mutations of user management and person groups."""

from typing import TYPE_CHECKING
from uuid import UUID

from kausal_common.strawberry.errors import AuthenticationRequiredError, NotFoundError, PermissionDeniedError
from kausal_common.users import user_or_none

from users.models import User

if TYPE_CHECKING:
    from paths import gql

    from nodes.models import InstanceConfig


def require_authenticated_user(info: gql.Info) -> User:
    user = user_or_none(info.context.user)
    if user is None:
        raise AuthenticationRequiredError(info)
    return user


def require_user_management_enabled(info: gql.Info, ic: InstanceConfig) -> None:
    if ic.spec is None or not ic.spec.features.enable_user_management:
        raise PermissionDeniedError(
            info,
            f'User management is not enabled for instance "{ic.identifier}"',
            code='user_management_disabled',
        )


def resolve_user_by_id(info: gql.Info, user_id: str) -> User:
    try:
        user_uuid = UUID(str(user_id))
    except ValueError, AttributeError:
        raise NotFoundError(info, 'User not found') from None
    user = User.objects.filter(uuid=user_uuid).first()
    if user is None:
        raise NotFoundError(info, 'User not found')
    return user
