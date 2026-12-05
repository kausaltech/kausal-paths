"""
Write a dataset schema's translated name, or a metric's label, the way `modeltrans` reads it back.

The value for `settings.LANGUAGE_CODE` goes in the plain `name` column and the other languages
under `name_<lang>` in `i18n`. Storing the instance's primary language in the column instead
is the mistake this exists to prevent: on a German instance the German text then sits in a
column that is read as English (see `docs/trailhead/tools.md`, *rename_dataset*).
"""

from typing import TYPE_CHECKING, Final

from django.conf import settings

from kausal_common.i18n.pydantic import TranslatedString, get_modeltrans_attrs_from_str

if TYPE_CHECKING:
    from kausal_common.datasets.models import DatasetMetric, DatasetSchema

LABELS_DECLARED_SPEC_KEY: Final = 'labels_declared'
"""
Dataset spec flag: the module declares this dataset's name, so it outranks the DVC metadata's.

Set by the template sync on the template's own dataset; BISKO provisioning reads it to give every
member's dataset of that identifier the declared name and metric labels, and none from DVC.
"""


def default_language() -> str:
    """
    Return the language whose value lives in the model's own column rather than in ``i18n``.

    ``modeltrans`` reads the plain field for the active language when it *is* the default,
    so this is the one label that cannot be left behind.
    """
    return settings.LANGUAGE_CODE.split('-')[0].lower()


def set_schema_name(schema: DatasetSchema, labels: dict[str, str]) -> bool:
    """
    Store `labels` (language -> text) as the schema's name; return whether anything changed.

    The labels must include `default_language()`, or the column would keep a stale value while
    the translations move on. Other translated fields in `i18n` are kept.
    """
    return _set_translated(schema, 'name', labels)


def set_metric_label(metric: DatasetMetric, labels: dict[str, str]) -> bool:
    """
    Store `labels` (language -> text) as the metric's label; return whether anything changed.

    The same rules as `set_schema_name`. The metric's other translated field, its unit, is kept.
    """
    return _set_translated(metric, 'label', labels)


def _set_translated(obj: DatasetSchema | DatasetMetric, field: str, labels: dict[str, str]) -> bool:
    lang = default_language()
    translated = TranslatedString(**labels, default_language=lang)
    value, i18n = get_modeltrans_attrs_from_str(translated, field, lang)
    current = obj.i18n or {}
    merged = {**current, **i18n}
    if getattr(obj, field) == value and merged == current:
        return False
    setattr(obj, field, value)
    obj.i18n = merged
    obj.save(update_fields=[field, 'i18n'])
    return True
