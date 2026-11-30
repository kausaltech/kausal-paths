"""Tests for `argument.ArgumentNode`, the class every argument node has."""

from typing import TYPE_CHECKING

import pytest

from kausal_common.i18n.pydantic import TranslatedString

from datasets.runtime import FixedDataset
from nodes.argument import ARGUMENT_QUANTITY, ArgumentNode
from nodes.constants import FORECAST_COLUMN, VALUE_COLUMN, YEAR_COLUMN
from nodes.exceptions import NodeError
from nodes.tests.test_formula_from_year import _context
from nodes.units import unit_registry

if TYPE_CHECKING:
    from datasets.runtime import Dataset
    from nodes.context import Context

pytestmark = pytest.mark.django_db


def _argument(
    context: Context, *, quantity: str | None = None, unit: str | None = None, datasets: list[Dataset] | None = None
) -> ArgumentNode:
    return ArgumentNode(
        id='claim',
        context=context,
        name=TranslatedString('"A claim."', default_language='en'),
        quantity=quantity,
        unit=unit_registry.parse_units(unit) if unit is not None else None,
        input_datasets=datasets,
    )


def test_an_argument_needs_only_its_names():
    node = _argument(_context('argument-defaults'))

    assert node.quantity == ARGUMENT_QUANTITY
    assert node.unit is not None
    assert node.unit.dimensionless


def test_an_argument_is_zero_over_the_model_period():
    context = _context('argument-zero')
    instance = context.instance

    out = _argument(context).compute()

    assert out[YEAR_COLUMN].to_list() == list(range(instance.reference_year, instance.model_end_year + 1))
    assert set(out[VALUE_COLUMN].to_list()) == {0.0}
    assert not out[FORECAST_COLUMN].any()
    assert out.get_unit(VALUE_COLUMN).dimensionless


def test_an_argument_refuses_another_quantity():
    with pytest.raises(NodeError, match="quantity 'argument', not 'emissions'"):
        _argument(_context('argument-quantity'), quantity='emissions')


def test_an_argument_refuses_a_unit():
    with pytest.raises(NodeError, match='dimensionless'):
        _argument(_context('argument-unit'), unit='kt/a')


def test_an_argument_refuses_a_dataset():
    context = _context('argument-dataset')
    zeros = FixedDataset(
        id='zeros',
        context=context,
        unit=unit_registry.parse_units('dimensionless'),
        historical=[(2020, 0.0)],
        forecast=[],
        tags=[],
    )

    with pytest.raises(NodeError, match='reads no datasets'):
        _argument(context, datasets=[zeros])


def test_an_argument_has_no_constant_parameter():
    assert {p.local_id for p in ArgumentNode.allowed_parameters}.isdisjoint({'constant', 'condition'})
