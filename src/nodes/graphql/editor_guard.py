"""
Default-deny for the model editor's fields when the user is a dataset contributor.

The editor's fields were written on the assumption that the entry check had already
required `change` on the instance. Contributors now pass the entry check with
`EditorAccess.DATASETS`, so every field of a guarded type is closed to them unless the
type names it as open. A field added later is therefore closed until someone decides
otherwise. `test_editor_access.py` checks that every field of the guarded types is either
open or carries the guard.
"""

from typing import TYPE_CHECKING, Any, Protocol

from strawberry.extensions.field_extension import FieldExtension
from strawberry.types.base import get_object_definition

from kausal_common.strawberry.errors import PermissionDeniedError

from nodes.editor_access import EditorAccess

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from paths import gql

OPEN_FIELDS_ATTR = '__contributor_open_fields__'


class EditorRoot(Protocol):
    """A guarded type's object: it knows how much of the editor its user may use."""

    editor_access: EditorAccess


def _require_full_access(source: EditorRoot, info: gql.Info) -> None:
    if source.editor_access is not EditorAccess.FULL:
        raise PermissionDeniedError(info, 'Dataset contributors can use only the dataset editor', code='permission_denied')


class FullEditorAccessOnly(FieldExtension):
    """Refuse the field unless the user has the whole model editor."""

    def resolve(self, next_: Callable[..., Any], source: EditorRoot, info: gql.Info, **kwargs: Any) -> Any:
        _require_full_access(source, info)
        return next_(source, info, **kwargs)

    async def resolve_async(self, next_: Callable[..., Awaitable[Any]], source: EditorRoot, info: gql.Info, **kwargs: Any) -> Any:
        _require_full_access(source, info)
        return await next_(source, info, **kwargs)


def contributor_fields[T: type](*open_fields: str) -> Callable[[T], T]:
    """
    Close every field of the decorated Strawberry type to contributors, except `open_fields`.

    Apply it above `@sb.type`. The names are Python names (`dataset_editor`, not
    `datasetEditor`), and an unknown name is an error, so that a renamed field cannot
    silently fall out of the open set.
    """

    def decorate(cls: T) -> T:
        definition = get_object_definition(cls, strict=True)
        names = {field.python_name for field in definition.fields}
        unknown = set(open_fields) - names
        if unknown:
            raise TypeError(f'{cls.__name__} has no fields {sorted(unknown)} to open to contributors')
        for field in definition.fields:
            if field.python_name not in open_fields:
                field.extensions.append(FullEditorAccessOnly())
        setattr(cls, OPEN_FIELDS_ATTR, frozenset(open_fields))
        return cls

    return decorate
