"""
Argument nodes: claims, objections and value statements about a number in the model.

An argument computes nothing. It is a node so that it can sit in the graph next to the number it
is about, joined to it by an edge tagged `ignore_content`; its output is a placeholder of zeros.
See `docs/argumentation-framework.md` and `docs/plans/argument-links-on-output-ports.md`.
"""

from django.utils.translation import gettext_lazy as _

import polars as pl

from common.polars import PathsDataFrame
from nodes.constants import FORECAST_COLUMN, VALUE_COLUMN, YEAR_COLUMN
from nodes.exceptions import NodeError
from nodes.generic import ConstantNode, GenericNode, OperationReturn
from nodes.units import unit_registry

ARGUMENT_QUANTITY = 'argument'


class ArgumentNode(ConstantNode):
    """
    A claim, objection or value statement, shown in the graph next to the number it is about.

    Everything but the texts and the edges is fixed here: the quantity is `argument`, the unit is
    dimensionless and the output is zero over the model period. A config that sets the quantity or
    unit to something else, gives the node a dataset or a `constant`, is refused when loading.
    """

    explanation = _('An argument about the number it is joined to. It computes nothing.')
    quantity = ARGUMENT_QUANTITY
    default_unit = 'dimensionless'
    allowed_parameters = list(GenericNode.allowed_parameters)

    def __init__(self, *args, **kwargs):
        # The loader fills in the class defaults; a node built in code gets them here.
        if kwargs.get('unit') is None:
            kwargs['unit'] = unit_registry.parse_units(self.default_unit)
        super().__init__(*args, **kwargs)
        if self.quantity != ARGUMENT_QUANTITY:
            raise NodeError(self, f"An argument node has the quantity '{ARGUMENT_QUANTITY}', not '{self.quantity}'.")
        if self.unit is not None and not self.unit.dimensionless:
            raise NodeError(self, f'An argument node is dimensionless, not in {self.unit}.')
        if self.input_dataset_instances:
            raise NodeError(self, 'An argument node reads no datasets.')

    def _operation_constant(self, df: PathsDataFrame | None) -> OperationReturn:
        if df is not None:
            raise NodeError(self, "Operation 'constant' must be the first of the operations.")
        years = range(self.context.instance.reference_year, self.context.instance.model_end_year + 1)
        out = PathsDataFrame({YEAR_COLUMN: years})
        out._units = {}
        out._primary_keys = [YEAR_COLUMN]
        return out.with_columns([
            pl.lit(0.0).alias(VALUE_COLUMN),
            pl.lit(value=False).alias(FORECAST_COLUMN),
        ]).set_unit(VALUE_COLUMN, 'dimensionless')
