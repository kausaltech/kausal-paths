"""
Give stored scenarios their UUIDs and move template scenario values to their own list.

Snapshot schema v20: a scenario is identified by a UUID, its identifier is optional, and its
role is its ``kind``. On an instance that follows a template, the entries of ``spec.scenarios``
that only carried values for one of the template's scenarios become ``spec.scenario_overrides``.

Drafts are rewritten as JSON. Published revisions are rewritten too, not left to be upgraded
on read: the change alters a template's content, and a dependant's revision records the hash
of the template revision it was composed from.
"""

import json
from typing import Any
from uuid import UUID

from django.db import migrations


def _template_scenarios(revisions: dict[int, dict[str, Any]], revision_id: int | None) -> dict[str, UUID] | None:
    from nodes.scenario import legacy_scenario_uuids

    if revision_id is None:
        return None
    template = revisions.get(revision_id)
    if template is None:
        raise ValueError(f'Template revision {revision_id} has no model snapshot')
    return legacy_scenario_uuids(template.get('spec') or {}, UUID(template['metadata']['uuid']))


def forwards(apps: Any, schema_editor: Any) -> None:
    from kausal_common.i18n.pydantic import set_i18n_context

    from nodes.instance_serialization import SNAPSHOT_SCHEMA_VERSION, InstanceSnapshot
    from nodes.scenario import upgrade_scenarios_v20
    from nodes.template_graph import snapshot_content_hash

    alias = schema_editor.connection.alias
    ContentType = apps.get_model('contenttypes', 'ContentType')
    Revision = apps.get_model('wagtailcore', 'Revision')
    InstanceConfig = apps.get_model('nodes', 'InstanceConfig')

    instance_ct = ContentType.objects.using(alias).filter(app_label='nodes', model='instanceconfig').first()
    revisions = (
        list(Revision.objects.using(alias).filter(content_type=instance_ct, content__model_snapshot__structured__isnull=False))
        if instance_ct is not None
        else []
    )
    # As stored: a template's scenarios are resolved from its revision whether or not it has been rewritten yet.
    stored = {revision.pk: revision.content['model_snapshot']['structured'] for revision in revisions}

    # Drafts. Historical SchemaFields use today's Pydantic classes, which no longer read the
    # old shape, so the column is read and written as JSON.
    with schema_editor.connection.cursor() as cursor:
        cursor.execute('SELECT id, uuid, spec, template_revision_id FROM nodes_instanceconfig WHERE spec IS NOT NULL')
        for pk, instance_uuid, raw, template_revision_id in cursor.fetchall():
            spec = json.loads(raw) if isinstance(raw, str) else raw
            before = json.dumps(spec, sort_keys=True)
            upgrade_scenarios_v20(
                spec, UUID(str(instance_uuid)), template_scenarios=_template_scenarios(stored, template_revision_id)
            )
            if json.dumps(spec, sort_keys=True) != before:
                cursor.execute('UPDATE nodes_instanceconfig SET spec = %s::jsonb WHERE id = %s', [json.dumps(spec), pk])

    # Published revisions, and the template hashes their dependants record.
    languages = {
        pk: (lang or 'en', others or [])
        for pk, lang, others in InstanceConfig.objects.using(alias).values_list('pk', 'primary_language', 'other_languages')
    }
    snapshots: dict[int, Any] = {}
    for revision in revisions:
        structured = stored[revision.pk]
        if isinstance(structured.get('spec'), dict) and (structured.get('metadata') or {}).get('uuid'):
            upgrade_scenarios_v20(
                structured['spec'],
                UUID(structured['metadata']['uuid']),
                template_scenarios=_template_scenarios(stored, structured.get('template_revision_id')),
            )
        with set_i18n_context(*languages.get(int(revision.object_id), ('en', []))):
            snapshots[revision.pk] = InstanceSnapshot.from_serialized_data(structured, compose=False)
    hashes = {pk: snapshot_content_hash(snapshot) for pk, snapshot in snapshots.items()}
    for revision in revisions:
        snapshot = snapshots[revision.pk]
        if snapshot.template_revision_id in hashes and snapshot.template_content_hash is not None:
            snapshot.template_content_hash = hashes[snapshot.template_revision_id]
        revision.content['model_snapshot'] = {
            **revision.content['model_snapshot'],
            'schema_version': SNAPSHOT_SCHEMA_VERSION,
            'structured': snapshot.model_dump(mode='json'),
        }
        revision.save(update_fields=['content'])


class Migration(migrations.Migration):
    dependencies = [
        ('nodes', '0091_extend_history_binding_op'),
        ('wagtailcore', '0097_baselogentry_uuid_action_timestamp_indexes'),
    ]

    operations = [migrations.RunPython(forwards, migrations.RunPython.noop)]
