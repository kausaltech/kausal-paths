"""The sampled frame of a dataset: samples by data point, other cells as in `to_frame`."""

from datetime import date
from uuid import uuid4

import numpy as np
import polars as pl
import pytest

from datasets.snapshot import DataPointSnapshot, DatasetFrameError, DatasetSnapshot, data_point_variable_id
from nodes.constants import YEAR_COLUMN
from nodes.defs.graph import DatasetMeta, DatasetMetricMeta, DimensionCategoryMeta, DimensionMeta
from nodes.uncertainty.distributions import LogNormalRange, Normal
from nodes.uncertainty.sampling import SampleDesign, UncertainVariable, sample

SECTOR = DimensionMeta(
    id=uuid4(),
    identifier='sector',
    categories=(DimensionCategoryMeta(id=uuid4(), identifier='homes'), DimensionCategoryMeta(id=uuid4(), identifier='shops')),
)
HOMES, SHOPS = SECTOR.categories
FACTOR = DatasetMetricMeta(id=uuid4(), identifier='factor', unit='t/MWh', uncertain=True)
ENERGY = DatasetMetricMeta(id=uuid4(), identifier='energy', unit='MWh')
DESIGN = SampleDesign(size=200)

# The autouse fixture in conftest.py writes to the database.
pytestmark = pytest.mark.django_db


def point(
    metric: DatasetMetricMeta, year: int, category: DimensionCategoryMeta, value: float | None, **kwargs
) -> DataPointSnapshot:
    return DataPointSnapshot(
        id=uuid4(), date=date(year, 1, 1), metric=metric.id, categories={SECTOR.id: category.id}, value=value, **kwargs
    )


def snapshot(*points: DataPointSnapshot, metrics: tuple[DatasetMetricMeta, ...] = (FACTOR, ENERGY)) -> DatasetSnapshot:
    meta = DatasetMeta(
        id=uuid4(), identifier='test/factors', schema_id=uuid4(), metrics=metrics, declared_dimension_ids=(SECTOR.id,)
    )
    return DatasetSnapshot(meta=meta, dimension_columns={}, points=list(points))


def cell(df: pl.DataFrame, year: int, sector: str, column: str) -> list[float] | None:
    rows = df.filter((pl.col(YEAR_COLUMN) == year) & (pl.col('sector').cast(pl.String) == sector))
    assert rows.height == 1
    value = rows[column][0]
    return None if value is None else list(value) if isinstance(value, pl.Series) else value


def test_cells_with_distributions_hold_their_samples() -> None:
    distribution = LogNormalRange(low=0.1, high=0.4)
    uncertain = point(FACTOR, 2020, HOMES, distribution.expectation, distribution=distribution)
    snap = snapshot(
        uncertain,
        point(FACTOR, 2020, SHOPS, 0.2),
        point(FACTOR, 2021, HOMES, None),
        point(ENERGY, 2020, HOMES, 10.0),
    )

    df = snap.to_sample_frame({SECTOR.id: SECTOR}, DESIGN)

    assert df.schema['factor'] == pl.Array(pl.Float64, DESIGN.size)
    assert df.schema['energy'] == pl.Float64
    assert df.primary_keys == [YEAR_COLUMN, 'sector']
    expected = sample(UncertainVariable(id=data_point_variable_id(uncertain.id), distribution=distribution), DESIGN)
    assert cell(df, 2020, 'homes', 'factor') == list(expected)
    assert cell(df, 2020, 'shops', 'factor') == [0.2] * DESIGN.size
    assert cell(df, 2021, 'homes', 'factor') is None
    assert cell(df, 2020, 'homes', 'energy') == 10.0
    # The deterministic frame is unchanged, and its value is the samples' expectation.
    deterministic = snap.to_frame({SECTOR.id: SECTOR})
    assert deterministic.schema['factor'] == pl.Float64
    assert np.mean(expected) == pytest.approx(cell(deterministic, 2020, 'homes', 'factor'), rel=0.01)


def test_samples_depend_only_on_the_data_point() -> None:
    """Common random numbers: the same point gives the same samples whatever else the dataset holds."""
    uncertain = point(FACTOR, 2020, HOMES, 3.0, distribution=Normal(mean=3, sd=1))
    alone = snapshot(uncertain).to_sample_frame({SECTOR.id: SECTOR}, DESIGN)
    other = point(FACTOR, 2020, SHOPS, 5.0, distribution=Normal(mean=5, sd=1))
    together = snapshot(other, uncertain).to_sample_frame({SECTOR.id: SECTOR}, DESIGN)

    assert cell(alone, 2020, 'homes', 'factor') == cell(together, 2020, 'homes', 'factor')
    assert cell(together, 2020, 'homes', 'factor') != cell(together, 2020, 'shops', 'factor')
    # A different seed draws differently.
    reseeded = snapshot(uncertain).to_sample_frame({SECTOR.id: SECTOR}, SampleDesign(size=DESIGN.size, seed=1))
    assert cell(alone, 2020, 'homes', 'factor') != cell(reseeded, 2020, 'homes', 'factor')


def test_a_declared_metric_without_distributions_is_still_a_sample_column() -> None:
    df = snapshot(point(FACTOR, 2020, HOMES, 0.2)).to_sample_frame({SECTOR.id: SECTOR}, DESIGN)
    assert df.schema['factor'] == pl.Array(pl.Float64, DESIGN.size)


def test_a_dataset_without_uncertain_metrics_is_the_plain_frame() -> None:
    snap = snapshot(point(ENERGY, 2020, HOMES, 1.0), metrics=(ENERGY,))
    assert snap.to_sample_frame({SECTOR.id: SECTOR}, DESIGN).equals(snap.to_frame({SECTOR.id: SECTOR}))


def test_a_distribution_on_an_undeclared_metric_is_refused() -> None:
    certain = FACTOR.model_copy(update={'uncertain': False})
    snap = snapshot(point(certain, 2020, HOMES, 3.0, distribution=Normal(mean=3, sd=1)), metrics=(certain, ENERGY))
    # Any declared-uncertain metric triggers sampling; without one the distribution is simply not read.
    assert snap.to_sample_frame({SECTOR.id: SECTOR}, DESIGN).schema['factor'] == pl.Float64
    declared = DatasetMetricMeta(id=uuid4(), identifier='other', uncertain=True)
    snap = snapshot(point(certain, 2020, HOMES, 3.0, distribution=Normal(mean=3, sd=1)), metrics=(certain, ENERGY, declared))
    with pytest.raises(DatasetFrameError, match='not declared uncertain'):
        snap.to_sample_frame({SECTOR.id: SECTOR}, DESIGN)


def test_a_model_dimension_named_iteration_is_an_ordinary_dimension() -> None:
    """Some models declare an `iteration` dimension of their own; samples never use that name."""
    basis = DimensionMeta(
        id=uuid4(),
        identifier='iteration',
        categories=(DimensionCategoryMeta(id=uuid4(), identifier='median'), DimensionCategoryMeta(id=uuid4(), identifier='thl')),
    )
    median, thl = basis.categories
    points = [
        DataPointSnapshot(
            id=uuid4(),
            date=date(2020, 1, 1),
            metric=FACTOR.id,
            categories={basis.id: category.id},
            value=3.0,
            distribution=Normal(mean=3, sd=1),
        )
        for category in (median, thl)
    ]
    meta = DatasetMeta(id=uuid4(), schema_id=uuid4(), metrics=(FACTOR,), declared_dimension_ids=(basis.id,))
    df = DatasetSnapshot(meta=meta, dimension_columns={}, points=points).to_sample_frame({basis.id: basis}, DESIGN)

    assert df.primary_keys == [YEAR_COLUMN, 'iteration']
    assert sorted(df['iteration'].cast(pl.String).to_list()) == ['median', 'thl']
    assert df.schema['factor'] == pl.Array(pl.Float64, DESIGN.size)
