from datetime import date
from decimal import Decimal
from uuid import uuid4

import pytest

from kausal_common.datasets.models import DataPoint
from kausal_common.datasets.tests.factories import (
    DataPointFactory,
    DatasetFactory,
    DatasetMetricFactory,
    DatasetSchemaFactory,
)

from paths.rekey import rekeyed

from datasets.catalogue import dataset_meta_from_model
from datasets.defs import UNCERTAIN_SPEC_KEY
from datasets.distributions import UncertaintyNotDeclaredError, set_data_point_distribution, value_of
from datasets.models import DataPointDistribution
from datasets.snapshot import DatasetSnapshot
from datasets.transfer import import_dataset
from nodes.defs.graph import DatasetMetricMeta
from nodes.defs.instance_defs import InstanceModelSpec, YearsSpec
from nodes.spec_sync import _apply_declared_metric_uncertainty
from nodes.tests.factories import InstanceConfigFactory, InstanceFactory
from nodes.uncertainty.distributions import LogNormalRange, Normal

pytestmark = pytest.mark.django_db


def make_instance():
    instance = InstanceFactory.create()
    return InstanceConfigFactory.create(
        identifier=instance.id,
        instance=instance,
        config_source='database',
        spec=InstanceModelSpec(years=YearsSpec(reference=2020, min_historical=2010, max_historical=2022, target=2030)),
    )


def make_dataset(*, uncertain: bool):
    ic = make_instance()
    # Dimensionless, so the snapshot's natural keys need no instance-scoped dimension identifiers.
    schema = DatasetSchemaFactory.create()
    metric = DatasetMetricFactory.create(
        schema=schema, name='Value', label='Value', unit='t/a', spec={UNCERTAIN_SPEC_KEY: True} if uncertain else {}
    )
    dataset = DatasetFactory.create(schema=schema, scope=ic)
    point = DataPointFactory.create(dataset=dataset, metric=metric, date=date(2021, 1, 1), value=Decimal(1))
    plain = DataPointFactory.create(dataset=dataset, metric=metric, date=date(2022, 1, 1), value=Decimal(7))
    return ic, dataset, point, plain


def test_value_is_derived_from_the_distribution():
    _, _, point, _ = make_dataset(uncertain=True)
    distribution = LogNormalRange(low=2, high=50)
    set_data_point_distribution(point, distribution)

    point.refresh_from_db()
    assert point.value == value_of(distribution)
    assert float(point.value) == pytest.approx(distribution.expectation)
    assert point.distribution.distribution == distribution  # type: ignore[attr-defined]

    # Replacing it updates the row and the value.
    set_data_point_distribution(point, Normal(mean=3, sd=1))
    point.refresh_from_db()
    assert point.value == Decimal(3)
    assert DataPointDistribution.objects.filter(data_point=point).count() == 1

    # Removing it keeps the value, now an ordinary number.
    set_data_point_distribution(point, None)
    point.refresh_from_db()
    assert point.value == Decimal(3)
    assert not DataPointDistribution.objects.filter(data_point=point).exists()


def test_metric_must_be_declared_uncertain():
    _, _, point, _ = make_dataset(uncertain=False)
    with pytest.raises(UncertaintyNotDeclaredError):
        set_data_point_distribution(point, Normal(mean=3, sd=1))
    assert not DataPointDistribution.objects.exists()
    assert DataPoint.objects.get(pk=point.pk).value == Decimal(1)


def test_catalogue_reads_the_declaration():
    _, dataset, _, _ = make_dataset(uncertain=True)
    (metric,) = dataset_meta_from_model(dataset, primary_language='en').metrics
    assert metric.uncertain is True

    _, dataset, _, _ = make_dataset(uncertain=False)
    (metric,) = dataset_meta_from_model(dataset, primary_language='en').metrics
    assert metric.uncertain is False


def test_a_certain_metric_hashes_as_before():
    """The flag is left out of the dump when false, so hashes recorded before it existed hold."""
    meta = DatasetMetricMeta(id=uuid4(), identifier='value')
    assert 'uncertain' not in meta.model_dump()
    assert meta.model_copy(update={'uncertain': True}).model_dump()['uncertain'] is True


def test_distribution_survives_snapshot_round_trip():
    ic, dataset, point, plain = make_dataset(uncertain=True)
    distribution = LogNormalRange(low=2, high=50)
    set_data_point_distribution(point, distribution)

    snap = DatasetSnapshot.from_model(dataset, ic)
    by_value = {p.value: p for p in snap.points}
    assert by_value[distribution.expectation].distribution == distribution
    assert by_value[7.0].distribution is None
    # A point without a distribution dumps no key, so its hash is unchanged.
    assert 'distribution' not in by_value[7.0].model_dump()

    new_ds = import_dataset(make_instance(), rekeyed(snap)[0])
    imported = {
        (float(row.data_point.value or 0), row.distribution)
        for row in DataPointDistribution.objects.filter(data_point__dataset=new_ds).select_related('data_point')
    }
    assert imported == {(distribution.expectation, distribution)}
    (metric,) = new_ds.schema.metrics.all()  # type: ignore[union-attr]
    assert metric.spec == {UNCERTAIN_SPEC_KEY: True}
    assert DataPoint.objects.filter(dataset=new_ds, value=plain.value).exists()


def test_sync_applies_the_declaration_and_refuses_to_withdraw_it_under_data():
    _, _, point, _ = make_dataset(uncertain=False)
    metric = point.metric

    _apply_declared_metric_uncertainty(metric, declared=True, where='test')
    metric.refresh_from_db()
    assert metric.spec == {UNCERTAIN_SPEC_KEY: True}

    set_data_point_distribution(point, Normal(mean=3, sd=1))
    with pytest.raises(ValueError, match='no longer declares'):
        _apply_declared_metric_uncertainty(metric, declared=False, where='test')

    set_data_point_distribution(point, None)
    _apply_declared_metric_uncertainty(metric, declared=False, where='test')
    metric.refresh_from_db()
    assert metric.spec == {}
