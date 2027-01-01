"""
A formula computed with every Monte Carlo sample at once gives each sample's result.

A formula node decides from its formula whether it can take sample vectors
(`FormulaNode.takes_sample_vectors`). These tests check that decision, and that a formula it
accepts, evaluated once on vector inputs, equals the formula evaluated on each sample's inputs.
"""

import itertools
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import pytest

from kausal_common.i18n.pydantic import TranslatedString

from common.polars import DataFrameMeta, PathsDataFrame, to_ppdf
from nodes.actions.formula import FormulaAction
from nodes.constants import FORECAST_COLUMN, VALUE_COLUMN, YEAR_COLUMN
from nodes.defs.node_defs import ActionConfig, FormulaConfig, NodeSpec
from nodes.edges import Edge
from nodes.formula import FormulaNode
from nodes.node import Node
from nodes.tests.factories import InstanceConfigFactory, InstanceFactory
from nodes.uncertainty.sample_frames import slice_samples
from nodes.uncertainty.sampling import AllSamples, SampleDesign
from nodes.units import unit_registry

if TYPE_CHECKING:
    from nodes.context import Context

pytestmark = pytest.mark.django_db

DESIGN = SampleDesign(size=3)
CATEGORIES: dict[str, list[str]] = {'sector': ['housing', 'services'], 'building': ['detached', 'apartment', 'office']}
YEARS = [2020, 2021, 2022]


class _FixedOutputNode(Node):
    """A leaf node whose output is a fixed frame. Test-only."""

    allow_unknown_dimensions: bool = True

    def __init__(self, *args, fixed_df: PathsDataFrame, **kwargs):
        super().__init__(*args, **kwargs)
        self._fixed_df = fixed_df

    def compute(self) -> PathsDataFrame:
        return self._fixed_df


def _vectors(dims: list[str], unit: str, rng: np.random.Generator) -> PathsDataFrame:
    """Build a frame of sample vectors, with some rows missing and some null in every sample."""
    rows = []
    for year in YEARS:
        for cats in itertools.product(*(CATEGORIES[dim] for dim in dims)):
            if rng.random() < 0.2:
                continue
            value = None if rng.random() < 0.15 else list(rng.uniform(0.5, 10.0, DESIGN.size))
            rows.append({
                YEAR_COLUMN: year,
                **dict(zip(dims, cats, strict=True)),
                VALUE_COLUMN: value,
                FORECAST_COLUMN: year >= 2022,
            })
    schema: dict[str, pl.DataType] = {
        YEAR_COLUMN: pl.Int64(),
        **{dim: pl.String() for dim in dims},
        VALUE_COLUMN: pl.Array(pl.Float64, DESIGN.size),
        FORECAST_COLUMN: pl.Boolean(),
    }
    meta = DataFrameMeta(units={VALUE_COLUMN: unit_registry.parse_units(unit)}, primary_keys=[YEAR_COLUMN, *dims])
    return to_ppdf(pl.DataFrame(rows, schema=schema), meta=meta)


def _context(identifier: str) -> Context:
    instance = InstanceFactory.create(id=identifier, name=identifier)
    InstanceConfigFactory.create(identifier=instance.id, instance=instance, name=identifier)
    return instance.context


def _formula_node(
    context: Context, formula: str, inputs: dict[str, PathsDataFrame], unit: str, *, action: bool = False
) -> FormulaNode:
    node_class = FormulaAction if action else FormulaNode
    target = node_class(
        id='target',
        context=context,
        name=TranslatedString('target', default_language='en'),
        unit=unit_registry.parse_units(unit),
        quantity='emissions',
    )
    if action:
        target._spec = NodeSpec(type_config=ActionConfig(formula=formula, node_class='formula.FormulaAction'))
    else:
        target._spec = NodeSpec(type_config=FormulaConfig(formula=formula))
    for node_id, df in inputs.items():
        source = _FixedOutputNode(
            id=node_id,
            context=context,
            name=TranslatedString(node_id, default_language='en'),
            unit=df.get_unit(VALUE_COLUMN),
            quantity='emissions',
            fixed_df=df,
        )
        edge = Edge(input_node=source, output_node=target, tags=[])
        source.add_edge(edge)
        target.add_edge(edge)
        context.add_node(source)
    context.add_node(target)
    if isinstance(target, FormulaAction):
        target.finalize_init()  # gives it its enabled parameter, as the loader does
    return target


@pytest.mark.parametrize(
    ('formula', 'vectorised'),
    [
        ('activity * factor', True),
        ('sum_dim(activity * factor, building) - 2 * activity_total', True),
        ('-activity ** 2 / factor', True),
        ('select_category(activity, sector=housing)', True),
        ("select_category(activity, sector='housing')", True),
        ('coalesce_df(activity, factor)', True),
        ('max(activity, factor)', False),
        ('activity > factor', False),
        ('zero_fill(activity)', False),
    ],
)
def test_a_formula_takes_sample_vectors_only_with_checked_operations(formula: str, vectorised: bool) -> None:
    context = _context(f'vec-{abs(hash(formula))}')
    node = _formula_node(context, formula, {}, 't/a')
    assert node.takes_sample_vectors() is vectorised
    # A formula action decides the same way, though ActionNode, first among its bases, is not vectorised.
    action_context = _context(f'vec-action-{abs(hash(formula))}')
    assert _formula_node(action_context, formula, {}, 't/a', action=True).takes_sample_vectors() is vectorised


def _values(df: PathsDataFrame) -> dict[tuple[object, ...], float]:
    keys = sorted(df.primary_keys)
    return {tuple(row[k] for k in keys): row[VALUE_COLUMN] for row in df.drop_nulls(VALUE_COLUMN).iter_rows(named=True)}


@pytest.mark.parametrize('action', [False, True], ids=['node', 'action'])
@pytest.mark.parametrize(
    ('formula', 'names'),
    [
        (
            'sum_dim(activity * factor, building) - offset / 2 + (-offset) ** 2 / offset',
            ('activity', 'factor', 'offset'),
        ),
        # Rows missing or null on one side are taken from the other, as a sector pathway reads a
        # scenario with the baseline as its fallback.
        (
            (
                "from_year(select_category(coalesce_df(offset, backup), sector='housing')"
                " - select_category(offset, sector='services'), 2021)"
            ),
            ('offset', 'backup'),
        ),
    ],
)
def test_a_formula_on_sample_vectors_equals_the_formula_on_each_sample(
    formula: str, names: tuple[str, ...], action: bool
) -> None:
    rng = np.random.default_rng(7)
    frames = {
        'activity': _vectors(['sector', 'building'], 'MWh/a', rng),
        'factor': _vectors(['building'], 't/MWh', rng),
        'offset': _vectors(['sector'], 't/a', rng),
        'backup': _vectors(['sector'], 't/a', rng),
    }
    # Inputs a formula does not name are added to its result, so each gets only its own.
    inputs = {name: frames[name] for name in names}
    context = _context(f'vec-formula-{action}-{abs(hash(formula))}')
    node = _formula_node(context, formula, inputs, 't/a', action=action)
    assert node.takes_sample_vectors()
    context.set_active_sample(AllSamples(design=DESIGN))
    with context.run():
        vectors = node.compute()
    context.set_active_sample(None)
    assert isinstance(vectors.schema[VALUE_COLUMN], pl.Array)

    for index in range(DESIGN.size):
        alone = _context(f'vec-formula-{action}-{abs(hash(formula))}-{index}')
        sample_inputs = {name: slice_samples(df, index) for name, df in inputs.items()}
        sample_node = _formula_node(alone, formula, sample_inputs, 't/a', action=action)
        with alone.run():
            expected = _values(sample_node.compute())
        got = _values(slice_samples(vectors, index))
        assert got.keys() == expected.keys()
        for key, value in expected.items():
            assert got[key] == pytest.approx(value)
