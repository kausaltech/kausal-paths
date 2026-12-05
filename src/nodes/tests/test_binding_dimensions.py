"""
Classification rules of the binding dimension check (`nodes.constraints.binding_dimensions`).

Stopgap tests for a stopgap check: delete them together with the check once datasets carry
only dimensions all their metrics use (docs/binding-dimension-check.md).
"""

from __future__ import annotations

from uuid import uuid4

import pytest

from nodes.constraints.binding_dimensions import BindingFinding, extra_dimensions
from nodes.defs.graph import DatasetMetricMeta

pytestmark = pytest.mark.django_db  # the suite's autouse fixtures touch the database


def _metric(*, absent: tuple[str, ...] = (), partial: tuple[str, ...] = ()) -> DatasetMetricMeta:
    return DatasetMetricMeta(id=uuid4(), identifier='m', absent_key_columns=absent, partial_key_columns=partial)  # type: ignore[arg-type]


def test_empty_column_is_reported_whatever_the_node_declares():
    metric = _metric(absent=('vehicle_class',))
    produced = {'energy_carrier', 'vehicle_class'}
    # Declared, not declared, and not in conflict: an empty column is always reported,
    # so the check keeps working when nodes infer their dimensions.
    for declared in (['energy_carrier', 'vehicle_class'], ['energy_carrier'], []):
        states = extra_dimensions(metric, produced, declared, in_conflict=False, valued=True)
        assert states == {'vehicle_class': 'empty'}


def test_undeclared_dimensions_are_reported_only_in_conflict():
    metric = _metric(partial=('utility',))
    produced = {'energy_carrier', 'utility', 'sector'}
    assert extra_dimensions(metric, produced, ['energy_carrier'], in_conflict=False, valued=True) == {}
    states = extra_dimensions(metric, produced, ['energy_carrier'], in_conflict=True, valued=True)
    assert states == {'sector': 'filled', 'utility': 'partly filled'}


def test_metric_without_values_is_never_offered_for_dropping():
    # A data-entry template's dataset: every column looks empty because nothing is filled in.
    metric = _metric(absent=('sector', 'energy_carrier'))
    produced = {'sector', 'energy_carrier'}
    assert extra_dimensions(metric, produced, [], in_conflict=False, valued=False) == {}
    states = extra_dimensions(metric, produced, ['energy_carrier'], in_conflict=True, valued=False)
    assert states == {'sector': 'no data'}
    finding = BindingFinding(node_id='n', dataset_id='d', metric='m', declared=['energy_carrier'], extra=states)
    assert finding.droppable == []


def test_finding_message_names_the_dimensions_and_the_fix():
    finding = BindingFinding(
        node_id='fleet_turnover_rate',
        dataset_id='king-county/on_road_wedge_mechanisms',
        metric='fleet_turnover_rate',
        declared=['vehicle_class'],
        extra={'action': 'empty', 'policy_level': 'empty'},
    )
    assert finding.droppable == ['action', 'policy_level']
    assert 'action (empty), policy_level (empty)' in finding.message
    assert '- column:' in finding.message
