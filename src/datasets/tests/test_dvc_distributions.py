"""
Distributions in DVC datasets: the ``<metric>__dist`` companion columns.

See `datasets.dvc_distributions` and `docs/plans/monte-carlo-uncertainty.md` §11, B1.
"""

import json

from django.core.management.base import CommandError

import numpy as np
import polars as pl
import pytest
from dvc_pandas import Dataset as DVCSource, DatasetMeta as DVCSourceMeta

from kausal_common.datasets.models import DataPoint, Dataset, DatasetMetric
from kausal_common.datasets.tests.factories import DatasetFactory, DatasetSchemaFactory
from kausal_common.i18n.pydantic import TranslatedString

from common import polars as ppl
from datasets import dvc_distributions
from datasets.defs import UNCERTAIN_SPEC_KEY
from datasets.dvc_distributions import DVCDistributionError, cell_variable_id
from datasets.dvc_shapes import shape_of_dvc_dataset
from datasets.management.commands.load_dvc_dataset import Command
from datasets.models import DataPointDistribution
from datasets.runtime import DVCDataset, GenericDataset
from nodes.constants import FORECAST_COLUMN, SAMPLE_COLUMN, VALUE_COLUMN, YEAR_COLUMN
from nodes.defs.node_defs import InputDatasetDef
from nodes.exceptions import DatasetError, NodeComputationError
from nodes.node import Node
from nodes.tests.factories import InstanceConfigFactory, InstanceFactory
from nodes.uncertainty.distributions import LogNormalRange, Normal
from nodes.uncertainty.reference import run_samples
from nodes.uncertainty.sample_frames import unstack_samples
from nodes.uncertainty.sampling import SampleDesign, UncertainVariable, sample
from nodes.uncertainty.variables import UncertainVariableSpec, UnknownVariableError, VariableReference, factor_samples
from nodes.uncertainty.vectorised import run_all_samples
from nodes.units import unit_registry
from tools.upload_new_dataset import build_dvc_frame

pytestmark = pytest.mark.django_db

DESIGN = SampleDesign(size=200, seed=3)
SOURCE = 'test/emissions'
OWN = Normal(mean=10.0, sd=1.0)
FUEL = UncertainVariableSpec(id='fuel_factor', distribution=LogNormalRange(low=0.85, high=1.15))


def _dist(value: object) -> str:
    return json.dumps(value)


def _frame(
    values: list[float | None], dists: list[str | None], sectors: tuple[str, ...] = ('heat', 'power', 'road')
) -> ppl.PathsDataFrame:
    df = pl.DataFrame({
        YEAR_COLUMN: [2020] * len(values),
        'sector': list(sectors[: len(values)]),
        'emissions': pl.Series(values, dtype=pl.Float64),
        'emissions__dist': pl.Series(dists, dtype=pl.String),
    })
    meta = ppl.DataFrameMeta(units={'emissions': unit_registry.parse_units('kt/a')}, primary_keys=[YEAR_COLUMN, 'sector'])
    return ppl.to_ppdf(df, meta)


OWN_JSON = _dist({'kind': 'normal', 'mean': 10.0, 'sd': 1.0})
REF_JSON = _dist({'kind': 'variable', 'variable': 'fuel_factor'})


def _samples(df: pl.DataFrame, sector: str) -> np.ndarray:
    return np.array(df.filter(pl.col('sector') == sector)['emissions'].to_list()[0])


def test_the_deterministic_frame_holds_expectations_and_no_companion_column() -> None:
    df = dvc_distributions.with_expectations(_frame([None, 4.0, 3.0], [OWN_JSON, REF_JSON, None]), SOURCE)
    assert 'emissions__dist' not in df.columns
    assert df.sort('sector')['emissions'].to_list() == [10.0, 4.0, 3.0]


def test_a_value_beside_its_own_distribution_must_be_the_expectation() -> None:
    dvc_distributions.with_expectations(_frame([10.0000001], [OWN_JSON]), SOURCE)
    with pytest.raises(DVCDistributionError, match=r'sector=heat.*not the expectation'):
        dvc_distributions.with_expectations(_frame([12.0], [OWN_JSON]), SOURCE)


def test_an_unreadable_distribution_names_its_cell() -> None:
    with pytest.raises(DVCDistributionError, match=r'Year=2020, sector=power: emissions__dist is not a distribution'):
        dvc_distributions.with_expectations(_frame([1.0, 2.0], [None, '{"kind": "gamma"}']), SOURCE)


def test_a_companion_column_of_no_metric_is_refused() -> None:
    df = _frame([1.0], [None]).rename({'emissions__dist': 'other__dist'})
    with pytest.raises(DVCDistributionError, match='other__dist belongs to no metric'):
        dvc_distributions.with_expectations(df, SOURCE)


def test_the_sample_frame_draws_own_distributions_by_cell_and_shared_variables_as_factors() -> None:
    df = dvc_distributions.to_sample_frame(_frame([None, 4.0, 3.0], [OWN_JSON, REF_JSON, None]), SOURCE, DESIGN, {FUEL.id: FUEL})
    assert 'emissions__dist' not in df.columns
    assert df.schema['emissions'] == pl.Array(pl.Float64, DESIGN.size)
    own_id = cell_variable_id(SOURCE, 'emissions', {YEAR_COLUMN: 2020, 'sector': 'heat'})
    assert np.array_equal(_samples(df, 'heat'), sample(UncertainVariable(id=own_id, distribution=OWN), DESIGN))
    assert np.allclose(_samples(df, 'power'), 4.0 * factor_samples(FUEL, DESIGN))
    assert np.array_equal(_samples(df, 'road'), np.full(DESIGN.size, 3.0))


def test_a_cell_keeps_its_draws_whatever_the_row_order() -> None:
    frame = _frame([None, None], [OWN_JSON, OWN_JSON])
    forward = dvc_distributions.to_sample_frame(frame, SOURCE, DESIGN, {})
    reverse = dvc_distributions.to_sample_frame(ppl.to_ppdf(frame.reverse(), frame.get_meta()), SOURCE, DESIGN, {})
    assert np.array_equal(_samples(forward, 'heat'), _samples(reverse, 'heat'))
    assert not np.array_equal(_samples(forward, 'heat'), _samples(forward, 'power'))


def test_an_empty_cell_stays_empty_in_every_sample() -> None:
    df = dvc_distributions.to_sample_frame(_frame([None, 2.0], [REF_JSON, REF_JSON]), SOURCE, DESIGN, {FUEL.id: FUEL})
    assert df.filter(pl.col('sector') == 'heat')['emissions'].is_null().all()


def test_the_sample_frame_refuses_what_it_cannot_name_or_resolve() -> None:
    with pytest.raises(UnknownVariableError, match='fuel_factor'):
        dvc_distributions.to_sample_frame(_frame([1.0], [REF_JSON]), SOURCE, DESIGN, {})
    twice = _frame([None, None], [OWN_JSON, OWN_JSON], sectors=('heat', 'heat'))
    with pytest.raises(DVCDistributionError, match='two rows give a distribution for one cell'):
        dvc_distributions.to_sample_frame(twice, SOURCE, DESIGN, {})


def _source(frame: ppl.PathsDataFrame) -> DVCSource:
    meta = DVCSourceMeta(identifier=SOURCE, units={'emissions': 'kt/a'}, index_columns=[YEAR_COLUMN, 'sector'])
    return DVCSource(pl.DataFrame(frame), meta)


def test_the_shape_of_a_source_leaves_out_its_companion_columns() -> None:
    shape = shape_of_dvc_dataset(_source(_frame([None], [OWN_JSON])))
    assert shape.metric_units == {'emissions': 'kt/a'}
    assert shape.dimension_columns == ('sector',)


class _Reads(Node):
    """Output: its dataset's values, summed over sectors by the binding. Test-only."""

    vectorised = True
    allow_unknown_dimensions = True

    def compute(self) -> ppl.PathsDataFrame:
        df = self.get_input_dataset_pl(required=True)
        meta = df.get_meta()
        (metric,) = df.metric_cols
        unit = meta.units[metric]
        out = df.rename({metric: VALUE_COLUMN}) if metric != VALUE_COLUMN else df
        if FORECAST_COLUMN not in out.columns:
            out = out.with_columns(pl.lit(value=False).alias(FORECAST_COLUMN))
        return ppl.to_ppdf(out, ppl.DataFrameMeta(units={VALUE_COLUMN: unit}, primary_keys=list(meta.primary_keys)))


def _node_reading_dvc(identifier: str, dataset_class: type[DVCDataset] = DVCDataset) -> Node:
    instance = InstanceFactory.create(id=identifier, name=identifier)
    context = instance.context
    context.uncertain_variables = {FUEL.id: FUEL}
    frame = _frame([None, 4.0, 3.0], [OWN_JSON, REF_JSON, None])
    context.dvc_datasets[SOURCE] = _source(frame)
    dataset = dataset_class.from_def(
        InputDatasetDef.model_validate({'id': SOURCE, 'column': 'emissions', 'filters': [{'column': 'sector', 'flatten': True}]}),
        context,
    )
    node = _Reads(
        id='emissions',
        context=context,
        name=TranslatedString('emissions', default_language='en'),
        unit=unit_registry.parse_units('kt/a'),
        quantity='emissions',
        input_datasets=[dataset],
    )
    context.add_node(node)
    node.finalize_init()
    return node


def _by_sample(df: ppl.PathsDataFrame) -> np.ndarray:
    return df.filter(pl.col(YEAR_COLUMN) == 2020).sort(SAMPLE_COLUMN)[VALUE_COLUMN].to_numpy()


def test_a_yaml_instance_samples_a_dvc_dataset_in_both_routes() -> None:
    node = _node_reading_dvc('dvc-distributions')
    context = node.context
    with context.run():
        deterministic = node.get_output_pl().filter(pl.col(YEAR_COLUMN) == 2020)[VALUE_COLUMN].to_list()
    assert deterministic == [pytest.approx(17.0)]

    loop = _by_sample(run_samples(context, node, DESIGN))
    vectorised = _by_sample(unstack_samples(run_all_samples(context, node, DESIGN), SAMPLE_COLUMN))
    own_id = cell_variable_id(SOURCE, 'emissions', {YEAR_COLUMN: 2020, 'sector': 'heat'})
    expected = sample(UncertainVariable(id=own_id, distribution=OWN), DESIGN) + 4.0 * factor_samples(FUEL, DESIGN) + 3.0
    assert np.allclose(loop, expected)
    assert np.allclose(vectorised, expected)

    with context.run():
        assert node.get_output_pl().filter(pl.col(YEAR_COLUMN) == 2020)[VALUE_COLUMN].to_list() == deterministic


def test_a_subclass_that_cannot_sample_refuses_a_source_with_distributions() -> None:
    node = _node_reading_dvc('dvc-distributions-generic', GenericDataset)
    context = node.context
    context.sample_size = DESIGN.size
    with pytest.raises(NodeComputationError) as raised, context.run():
        node.get_output_pl()
    assert isinstance(raised.value.__cause__, DatasetError)
    assert 'cannot sample the distributions' in str(raised.value.__cause__)


def _import_dataset(*, uncertain: bool) -> tuple[Dataset, Command]:
    schema = DatasetSchemaFactory.create()
    dataset = DatasetFactory.create(schema=schema)
    DatasetMetric.objects.create(
        schema=schema, name='emissions', label='Emissions', unit='kt/a', spec={UNCERTAIN_SPEC_KEY: True} if uncertain else {}
    )
    return dataset, Command()


def _unindexed(values: list[float | None], dists: list[str | None]) -> ppl.PathsDataFrame:
    df = pl.DataFrame({
        YEAR_COLUMN: list(range(2020, 2020 + len(values))),
        'emissions': pl.Series(values, dtype=pl.Float64),
        'emissions__dist': pl.Series(dists, dtype=pl.String),
    })
    return ppl.to_ppdf(df, ppl.DataFrameMeta(units={'emissions': unit_registry.parse_units('kt/a')}, primary_keys=[]))


def _imported(dataset: Dataset) -> dict[int, tuple[float | None, object]]:
    distributions = {
        row.data_point_id: row.distribution for row in DataPointDistribution.objects.filter(data_point__dataset=dataset)
    }
    return {
        point.date.year: (None if point.value is None else float(point.value), distributions.get(point.pk))
        for point in DataPoint.objects.filter(dataset=dataset)
    }


def test_load_dvc_dataset_carries_the_distributions_into_the_database() -> None:
    instance_config = InstanceConfigFactory.create(name='dvc-dist-import', config_source='database')
    dataset, command = _import_dataset(uncertain=True)
    command.sync_data_points(instance_config, _unindexed([None, 4.0, 3.0], [OWN_JSON, REF_JSON, None]), dataset)
    assert _imported(dataset) == {
        2020: (10.0, OWN),
        2021: (4.0, VariableReference(variable='fuel_factor')),
        2022: (3.0, None),
    }

    # The DVC data is the dataset's data: a distribution it no longer gives is removed.
    command.sync_data_points(instance_config, _unindexed([None, 4.0, 3.0], [OWN_JSON, None, None]), dataset)
    assert _imported(dataset)[2021] == (4.0, None)
    assert DataPointDistribution.objects.filter(data_point__dataset=dataset).count() == 1


def test_load_dvc_dataset_refuses_distributions_for_a_metric_not_declared_uncertain() -> None:
    instance_config = InstanceConfigFactory.create(name='dvc-dist-undeclared', config_source='database')
    dataset, command = _import_dataset(uncertain=False)
    with pytest.raises(CommandError, match='uncertain: true'):
        command.sync_data_points(instance_config, _unindexed([None], [OWN_JSON]), dataset)
    assert not DataPoint.objects.filter(dataset=dataset).exists()


def _upload_rows(dists: list[str | None], values: list[str | None]) -> pl.DataFrame:
    """Rows in the long format of `upload_new_dataset`, read as strings as it reads a CSV."""
    count = len(dists)
    return pl.DataFrame(
        {
            'Dataset': ['Emissions'] * count,
            'Metric': ['emissions'] * count,
            'Quantity': ['emissions'] * count,
            'Year': ['2020'] * count,
            'Value': values,
            'Unit': ['kt/a'] * count,
            'sector': ['heat', 'power', 'road'][:count],
            'Distribution': dists,
        },
        schema_overrides={'Value': pl.String, 'Distribution': pl.String},
    )


def test_the_upload_pivots_a_distribution_column_into_the_companion_column() -> None:
    frame, units, _metrics, _description = build_dvc_frame(
        _upload_rows([OWN_JSON, REF_JSON, None], [None, '4', '3']).drop('Dataset'), 'en', None, verbose=False
    )
    assert set(frame.columns) == {'Year', 'sector', 'emissions', 'emissions__dist'}
    assert units == {'emissions': 'kt/a'}
    by_sector = {row['sector']: row for row in frame.iter_rows(named=True)}
    assert by_sector['heat']['emissions'] == 10.0  # the expectation, filled in
    assert by_sector['power']['emissions__dist'] == REF_JSON
    assert by_sector['road']['emissions__dist'] is None


def test_the_upload_refuses_a_value_that_is_not_its_distributions_expectation() -> None:
    with pytest.raises(ValueError, match='not the expectation'):
        build_dvc_frame(_upload_rows([OWN_JSON], ['12']).drop('Dataset'), 'en', None, verbose=False, dataset_name='Emissions')
