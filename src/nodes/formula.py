from __future__ import annotations

import ast
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Literal, NamedTuple, TypeVar, cast
from uuid import NAMESPACE_URL, uuid5

from django.utils.translation import gettext_lazy as _

import polars as pl
from pint.errors import UndefinedUnitError

from common import polars as ppl, qualifiers
from common.polars_ext import PathsExt
from nodes.calc import convert_to_co2e, extend_last_historical_value_pl
from nodes.chp_allocation import bisko_heat_share, chp_heat_share, exergetic_heat_share
from nodes.constants import FORECAST_COLUMN, VALUE_COLUMN, YEAR_COLUMN
from nodes.defs.node_defs import ActionConfig, FormulaConfig, NodeSpec
from nodes.exceptions import NodeError
from nodes.uncertainty import sample_frames
from nodes.units import Quantity, QuantityType, Unit, unit_registry
from nodes.value_validation import collect_instance_value_violations
from params.param import BoolParameter, NumberParameter

from .node import Node

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Iterator

    from polars.datatypes.classes import DataTypeClass

PDF = ppl.PathsDataFrame
type EvalConst = float
type EvalOutput = PDF | QuantityType | bool

# Tolerance for treating values as logical 0/1 in and()/or() runtime warnings
LOGICAL_TOLERANCE = 1e-6


def _ast_text(node: ast.AST) -> str:
    """Render a formula fragment back to source text, for error messages."""
    try:
        return ast.unparse(node)
    except Exception:  # a message helper must not mask the real error
        return type(node).__name__


def _sum_of_product(node: ast.Call) -> tuple[list[ast.Call], ast.expr] | None:
    """
    Split ``sum_dim(sum_dim(a * b, x), y)`` into its ``sum_dim`` calls, outermost first, and the product.

    A one-argument ``sum_dim`` ends the chain, since it leaves no dimension for an outer one.
    Returns None when the innermost argument is not a product.
    """
    calls: list[ast.Call] = []
    current: ast.expr = node
    while (
        isinstance(current, ast.Call)
        and isinstance(current.func, ast.Name)
        and current.func.id == 'sum_dim'
        and not current.keywords
        and (len(current.args) == 1 or (len(current.args) == 2 and isinstance(current.args[1], ast.Name)))
    ):
        calls.append(current)
        current = current.args[0]
        if len(calls[-1].args) == 1:
            break
    if not calls or not (isinstance(current, ast.BinOp) and isinstance(current.op, ast.Mult)):
        return None
    return calls, current


def _left_spine_factors(node: ast.expr) -> list[ast.expr]:
    """Split ``a * b * c``, which parses as ``(a * b) * c``, into ``[a, b, c]``; ``a * (b * c)`` gives ``[a, b * c]``."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return [*_left_spine_factors(node.left), node.right]
    return [node]


def spec_with_formula(spec: NodeSpec, formula: str) -> NodeSpec:
    """
    Return a copy of ``spec`` with ``formula`` as its expression.

    The formula lives only in the type config: ``FormulaConfig.formula``, or
    ``ActionConfig.formula`` for a formula action. A spec of any other kind has nowhere
    to hold one, and is refused.
    """
    config = spec.type_config
    if not isinstance(config, FormulaConfig | ActionConfig):
        raise TypeError(f'A {spec.kind} node has no formula')
    return spec.model_copy(update={'type_config': config.model_copy(update={'formula': formula})})


class EvalVars(NamedTuple):
    nodes: dict[str, Node]
    datasets: dict[str, PDF]
    parameters: dict[str, QuantityType | bool]


ASTType = TypeVar('ASTType', bound=ast.expr)

type BinomBothDF = Callable[[PDF, PDF], PDF]
type BinomLeftDF = Callable[[PDF, Quantity], PDF]
type BinomBothQuantity = Callable[[Quantity, Quantity], Quantity]
type BinomRightDF = Callable[[Quantity, PDF], PDF]


QUALIFIER_FUNCTIONS = frozenset({'qualifier', 'has_source', 'valid_inputs'})
"""Formula functions that project assessments, provenance or validation as dimensionless values."""

_PASSTHROUGH_FUNCTIONS = (
    frozenset({'convert_gwp', 'zero_fill', 'from_year', 'baseline_values', 'with_qualifier'}) | QUALIFIER_FUNCTIONS
)
"""Functions whose result has the dimensions of their first argument (and, but for the qualifier ones, its unit)."""


class FormulaNode(Node):
    supports_authored_ports = True
    explanation = _(
        'This is a Formula Node. It uses a specified formula to calculate the output. '
        "Input nodes tagged 'impute' are not part of the formula; their values overlay the result "
        'afterwards, replacing it wherever the tagged node has a value.'
    )
    allowed_parameters = [
        BoolParameter(local_id='extend_last_historical_value'),
        BoolParameter(local_id='condition'),
        NumberParameter(local_id='constant', label=_('Constant value to add to the formula'), is_customizable=True),
    ]

    vectorised = True
    """Decided for each node from its formula, by `takes_sample_vectors`."""

    _VECTOR_FUNCTIONS: ClassVar[frozenset[str]] = frozenset({'coalesce_df', 'from_year', 'select_category', 'sum_dim'})
    """
    Formula functions shown to give the right result on sample vectors (`nodes.uncertainty.sample_frames`).

    The data frame operations (`PathsExt.get_operation`) are applied to each sample on their own
    where they need to be, so a formula may call any of them.
    """

    _VECTOR_OPERATORS: ClassVar[tuple[type[ast.AST], ...]] = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd)

    def __post_init__(self) -> None:
        if self.has_spec:
            # A formula action also needs an expression before it can enter the runtime.
            _ = self.formula

    def takes_sample_vectors(self) -> bool:
        """
        Whether every operation of this node's formula handles sample vectors.

        Arithmetic, names, numbers, data frame operations and `_VECTOR_FUNCTIONS` do;
        comparisons and the other functions are not checked yet, so a formula using them is
        computed once per sample.
        """
        if not self.vectorised:
            # A subclass that has not declared itself vectorised may compute differently.
            return False
        tree = ast.parse(self.formula, '<string>', mode='eval')
        allowed_nodes = (ast.Expression, ast.Name, ast.Constant, ast.BinOp, ast.UnaryOp, ast.Load, *self._VECTOR_OPERATORS)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name):
                    return False
                func = node.func.id
                if func not in self._VECTOR_FUNCTIONS and not PathsExt.has_operation_name(func):
                    return False
            elif isinstance(node, ast.keyword):
                continue
            elif not isinstance(node, allowed_nodes):
                return False
        return True

    @property
    def formula(self) -> str:
        config = self.spec.type_config
        if not isinstance(config, FormulaConfig | ActionConfig) or config.formula is None:
            raise NodeError(self, 'FormulaNode requires FormulaConfig')
        return config.formula

    def try_formula(self, formula: str) -> None:
        """
        Compute this node with ``formula``, raising whatever the computation raises.

        For checking a candidate before it is saved. The node keeps the candidate
        afterwards, so call this only on a runtime that is discarded after the check.
        The node's own cache is bypassed; upstream nodes compute or come from the cache
        as usual.
        """
        self._spec = spec_with_formula(self.spec, formula)
        self.disable_cache = True
        self.get_output_pl()

    # Use varss instead of vars for variables to avoid shadowing.
    def eval_expression(self, expr: ast.Expression, varss: EvalVars) -> EvalOutput:
        return self.eval_tree(expr.body, varss)

    def eval_constant(self, node: ast.Constant, _varss: EvalVars) -> Quantity:
        """AST numeric literals are explicit dimensionless quantities (matches ``analyze_formula_units``)."""
        v = node.value
        if isinstance(v, bool):
            return Quantity(float(v), 'dimensionless')
        if isinstance(v, (int, float)):
            return Quantity(v, 'dimensionless')
        raise NodeError(self, _('Unsupported constant in formula: %(type)s') % {'type': type(v).__name__})

    def eval_name(self, name: ast.Name, varss: EvalVars) -> EvalOutput:
        if name.id in varss.nodes:
            node = varss.nodes[name.id]
            return node.get_output_pl(target_node=self)
        if name.id in varss.datasets:
            df = varss.datasets[name.id]
            if FORECAST_COLUMN not in df.columns:
                is_forecast = False
                df = df.with_columns(pl.lit(is_forecast).alias(FORECAST_COLUMN))
            assert len(df.metric_cols) == 1
            return df.rename({df.metric_cols[0]: VALUE_COLUMN})
        if name.id in varss.parameters:
            return varss.parameters[name.id]
        available = sorted({*varss.nodes, *varss.datasets, *varss.parameters})
        raise NodeError(
            self,
            'Unknown name "%s" in formula. Names available here: %s'
            % (name.id, ', '.join(available) if available else 'none (the node has no inputs)'),
        )

    def apply_binom(
        self,
        left: EvalOutput,
        right: EvalOutput,
        both_df: BinomBothDF,
        left_df: BinomLeftDF,
        right_df: BinomRightDF,
        both_quantity: BinomBothQuantity,
    ) -> EvalOutput:
        if isinstance(left, PDF) and isinstance(right, PDF):
            return both_df(left, right)

        if isinstance(left, PDF):
            assert isinstance(right, Quantity)
            return left_df(left, right)

        if isinstance(right, PDF):
            assert isinstance(left, Quantity)
            return right_df(left, right)

        assert isinstance(left, Quantity)
        assert isinstance(right, Quantity)
        return both_quantity(right, left)

    def apply_binom_commutative(
        self, left: EvalOutput, right: EvalOutput, both_df: BinomBothDF, one_df: BinomLeftDF, both_quantity: BinomBothQuantity
    ) -> EvalOutput:
        def right_df(val: Quantity, df: PDF) -> PDF:
            return one_df(df, val)

        return self.apply_binom(left, right, both_df, one_df, right_df, both_quantity)

    def apply_add(self, left: EvalOutput, right: EvalOutput) -> EvalOutput:
        """Add two values using add_with_dims for DataFrames, which handles dimensions properly."""

        def both_df(df1: PDF, df2: PDF) -> PDF:
            # add_with_dims requires matching dimensions and handles unit conversion
            return df1.paths.add_with_dims(df2, how='outer')

        def one_df(df: PDF, val: QuantityType) -> PDF:
            col = VALUE_COLUMN
            # Convert scalar to the series unit with pint, then add the magnitude only. Polars does not
            # apply pint rules if you pass a Quantity into ``col + val`` — it can use the wrong .m.
            adj = val.to(df.get_unit(col))
            m = float(adj.m)
            return df.with_columns((pl.col(col) + pl.lit(m)).alias(col))

        def both_quantity(val1: Quantity, val2: Quantity) -> Quantity:
            out = val1 + val2
            assert isinstance(out, Quantity)
            return out

        return self.apply_binom_commutative(left, right, both_df, one_df, both_quantity)

    def apply_mul(self, left: EvalOutput, right: EvalOutput) -> EvalOutput:
        def both_df(df1: PDF, df2: PDF) -> PDF:
            return df1.paths.multiply_with_dims(df2, how='inner')

        def one_df(df: PDF, val: Quantity) -> PDF:
            return df.multiply_quantity(VALUE_COLUMN, val)

        def both_quantity(val1: Quantity, val2: Quantity) -> Quantity:
            out = val1 * val2
            assert isinstance(out, Quantity)
            return out

        return self.apply_binom_commutative(left, right, both_df, one_df, both_quantity)

    def apply_div(self, left: EvalOutput, right: EvalOutput) -> EvalOutput:
        def both_df(df1: PDF, df2: PDF) -> PDF:
            return df1.paths.divide_with_dims(df2, how='inner')

        def left_df(df: PDF, val: QuantityType) -> PDF:
            assert isinstance(val, Quantity)
            return df.divide_by_quantity(VALUE_COLUMN, val)

        def right_df(val: QuantityType, df: PDF) -> PDF:
            assert isinstance(val, Quantity)
            return df.divide_quantity(VALUE_COLUMN, val)

        def both_quantity(val1: Quantity, val2: Quantity) -> Quantity:
            out = val1 / val2
            assert isinstance(out, Quantity)
            return out

        return self.apply_binom(left, right, both_df, left_df, right_df, both_quantity)

    def apply_sub(self, left: EvalOutput, right: EvalOutput) -> EvalOutput:
        neg_one = Quantity(-1, 'dimensionless')
        if isinstance(right, PDF):
            right = right.multiply_quantity(VALUE_COLUMN, neg_one)
        elif isinstance(right, Quantity):
            right = right * neg_one
        return self.apply_add(left, right)

    def apply_pow(self, left: EvalOutput, right: EvalOutput) -> EvalOutput:
        if isinstance(right, PDF):
            raise NotImplementedError('Power with dataframe exponent is not supported.')
        assert isinstance(right, Quantity)
        try:
            right = right.to('dimensionless')
        except Exception as exc:
            raise NodeError(self, 'Power exponent must be dimensionless.') from exc
        exponent = right.m
        if isinstance(left, PDF):
            val_col = VALUE_COLUMN
            if isinstance(left.schema[val_col], pl.Array):
                # Polars raises sample vectors to a power only element by element.
                power = pl.col(val_col).arr.eval(pl.element().pow(exponent))
            else:
                power = pl.col(val_col) ** pl.lit(exponent)
            df = left.with_columns(power.alias(val_col))
            df = df.set_unit(
                val_col,
                cast('Unit', left.get_unit(val_col) ** exponent),
                force=True,
            )
            return df
        assert isinstance(left, Quantity)
        out = left**exponent
        assert isinstance(out, Quantity)
        return out

    def _compare_pdf_quantity(self, df: PDF, val: Quantity, op: str) -> PDF:
        """Compare a PDF with a Quantity using the specified operation."""
        unit = df.get_unit(VALUE_COLUMN)
        # A bare 0 (formula literals are dimensionless quantities) is zero in every unit whose zero
        # is absolute, so `factor >= 0` needs no unit on the 0. An offset unit (degC, whose 0 is
        # 273.15 K) is not, and keeps the conversion error. analyze_formula_units applies the same rule.
        if val.dimensionless and val.m == 0 and _zero_is_absolute(unit):
            val_m = 0.0
        else:
            val_m = val.to(unit).m
        op_map = {
            'eq': pl.col(VALUE_COLUMN).eq(pl.lit(val_m)),
            'ne': pl.col(VALUE_COLUMN).ne(pl.lit(val_m)),
            'gt': pl.col(VALUE_COLUMN).gt(pl.lit(val_m)),
            'ge': pl.col(VALUE_COLUMN).ge(pl.lit(val_m)),
            'lt': pl.col(VALUE_COLUMN).lt(pl.lit(val_m)),
            'le': pl.col(VALUE_COLUMN).le(pl.lit(val_m)),
        }
        df = df.with_columns(op_map[op].cast(pl.Float64).alias(VALUE_COLUMN))
        return df.set_unit(VALUE_COLUMN, 'dimensionless', force=True)

    def _apply_compare(self, left: EvalOutput, right: EvalOutput, op: Literal['eq', 'ne', 'gt', 'ge', 'lt', 'le']) -> EvalOutput:
        """Apply comparison operation, handling PDF vs PDF, PDF vs Quantity, and Quantity vs PDF."""
        # Map for reversing operations when Quantity is on the left
        reverse_op_map: dict[Literal['eq', 'ne', 'gt', 'ge', 'lt', 'le'], Literal['eq', 'ne', 'gt', 'ge', 'lt', 'le']] = {
            'eq': 'eq',
            'ne': 'ne',
            'gt': 'lt',
            'ge': 'le',
            'lt': 'gt',
            'le': 'ge',
        }

        if isinstance(left, PDF) and isinstance(right, PDF):
            return left.paths.compare_df(right, op=op)
        if isinstance(left, PDF) and isinstance(right, Quantity):
            return self._compare_pdf_quantity(left, right, op)
        if isinstance(left, Quantity) and isinstance(right, PDF):
            return self._compare_pdf_quantity(right, left, reverse_op_map[op])
        raise NotImplementedError('Comparisons require at least one PathsDataFrame')

    def apply_eq(self, left: EvalOutput, right: EvalOutput) -> EvalOutput:
        """Equal comparison (==)."""
        return self._apply_compare(left, right, 'eq')

    def apply_ne(self, left: EvalOutput, right: EvalOutput) -> EvalOutput:
        """Not equal comparison (!=)."""
        return self._apply_compare(left, right, 'ne')

    def apply_lt(self, left: EvalOutput, right: EvalOutput) -> EvalOutput:
        """Less than comparison (<)."""
        return self._apply_compare(left, right, 'lt')

    def apply_le(self, left: EvalOutput, right: EvalOutput) -> EvalOutput:
        """Less than or equal comparison (<=)."""
        return self._apply_compare(left, right, 'le')

    def apply_gt(self, left: EvalOutput, right: EvalOutput) -> EvalOutput:
        """Greater than comparison (>)."""
        return self._apply_compare(left, right, 'gt')

    def apply_ge(self, left: EvalOutput, right: EvalOutput) -> EvalOutput:
        """Greater than or equal comparison (>=)."""
        return self._apply_compare(left, right, 'ge')

    def eval_binop(self, node: ast.BinOp, varss: EvalVars) -> EvalOutput:
        OPERATIONS: dict[type, Callable[[EvalOutput, EvalOutput], EvalOutput]] = {
            ast.Add: self.apply_add,
            ast.Sub: self.apply_sub,
            ast.Mult: self.apply_mul,
            ast.Div: self.apply_div,
            ast.Pow: self.apply_pow,
        }

        apply = OPERATIONS.get(type(node.op))
        if apply is None:
            raise NodeError(self, 'Operator %s is not supported in formulas' % _ast_text(node))
        left_value = self.eval_tree(node.left, varss)
        right_value = self.eval_tree(node.right, varss)
        return apply(left_value, right_value)

    def eval_compare(self, node: ast.Compare, varss: EvalVars) -> EvalOutput:
        OPERATIONS: dict[type, Callable[[EvalOutput, EvalOutput], EvalOutput]] = {
            ast.Eq: self.apply_eq,
            ast.NotEq: self.apply_ne,
            ast.Lt: self.apply_lt,
            ast.LtE: self.apply_le,
            ast.Gt: self.apply_gt,
            ast.GtE: self.apply_ge,
        }

        # For now, handle single comparisons (not chained like a < b < c)
        if len(node.ops) != 1:
            raise NotImplementedError('Chained comparisons are not yet supported')
        if len(node.comparators) != 1:
            raise NotImplementedError('Multiple comparators are not yet supported')

        apply = OPERATIONS.get(type(node.ops[0]))
        if apply is None:
            raise NodeError(self, 'Comparison %s is not supported in formulas' % _ast_text(node))
        left_value = self.eval_tree(node.left, varss)
        right_value = self.eval_tree(node.comparators[0], varss)
        return apply(left_value, right_value)

    def eval_call(self, node: ast.Call, varss: EvalVars) -> EvalOutput:
        func_name = node.func
        if not isinstance(func_name, ast.Name):
            raise NodeError(self, 'Only plain function names can be called in formulas, not %s' % _ast_text(node.func))
        func = func_name.id

        # baseline_values' argument must not be evaluated under the active scenario,
        # so it is handled before the eager first-argument evaluation below.
        if func == 'valid_inputs':
            return self._custom_valid_inputs(node, varss)
        if func == 'baseline_values':
            return self._custom_baseline_values(node, varss)
        if func == 'conforms_to_bisko':
            return self._custom_conforms_to_bisko(node, varss)
        if func == 'prefer_by_year' and len(node.args) == 3:
            return self._custom_prefer_by_year(func, node, varss, None)
        if func == 'sum_dim' and (sum_of_product := _sum_of_product(node)) is not None:
            return self._sum_dim_of_product(*sum_of_product, varss)

        # Evaluate first argument
        assert len(node.args) >= 1, f'Function {func} requires at least one argument'
        df = self.eval_tree(node.args[0], varss)  # Get the first result

        # Try PathsExt operations first
        if isinstance(df, PDF) and df.paths.has_operation(func):
            return df.paths.get_operation(func)(df, self.context)

        # Handle non-PathsExt functions
        return self._handle_custom_function(func, node, varss, df)

    _CUSTOM_FUNC_HANDLERS: dict[str, str] = {
        'convert_gwp': '_custom_convert_gwp',
        'remove_subset': '_custom_remove_subset',
        'sum_dim': '_custom_sum_dim',
        'sum_into_cat': '_custom_sum_into_cat',
        'prod_dim': '_custom_prod_dim',
        'mean_dim': '_custom_mean_dim',
        'min_dim': '_custom_min_dim',
        'max_dim': '_custom_max_dim',
        'zero_fill': '_custom_zero_fill',
        'from_year': '_custom_from_year',
        'constant_frame': '_custom_constant_frame',
        'select_category': '_custom_select_category',
        'interpolate': '_custom_temporal',
        'extend': '_custom_temporal',
        'backfill': '_custom_temporal',
        'select_port': '_custom_select_port',
        'float': '_custom_float',
        'coalesce_df': '_custom_coalesce_df',
        'prefer_by_year': '_custom_prefer_by_year',
        'prefer_by_cell': '_custom_prefer_by_cell',
        'split_categories': '_custom_split_categories',
        'max': '_custom_max_min',
        'min': '_custom_max_min',
        'qualifier': '_custom_qualifier',
        'with_qualifier': '_custom_with_qualifier',
        'has_source': '_custom_has_source',
        'and': '_custom_and_or',
        'or': '_custom_and_or',
        'chp_heat_share': '_custom_chp_heat_share',
        'exergetic_heat_share': '_custom_chp_heat_share',
        'bisko_heat_share': '_custom_chp_heat_share',
    }

    # The CHP allocation functions, from the general to the specific, with their arguments; see
    # `nodes.chp_allocation`.
    _CHP_HEAT_SHARE_FUNCTIONS: ClassVar[dict[str, tuple[tuple[str, ...], Callable[..., PDF]]]] = {
        'chp_heat_share': (('electricity_fraction', 'electricity_weight', 'heat_weight'), chp_heat_share),
        'exergetic_heat_share': (('electricity_fraction', 't_supply', 't_return', 't_ambient'), exergetic_heat_share),
        'bisko_heat_share': (('electricity_fraction', 't_supply', 't_return'), bisko_heat_share),
    }

    def _handle_custom_function(self, func: str, node: ast.Call, varss: EvalVars, df: EvalOutput) -> EvalOutput:
        """Handle custom functions not in PathsExt.OPERATIONS."""
        method_name = self._CUSTOM_FUNC_HANDLERS.get(func)
        if method_name is None:
            raise NodeError(self, f'Unknown function "{func}" in formula')
        return getattr(self, method_name)(func, node, varss, df)

    def _custom_valid_inputs(self, node: ast.Call, varss: EvalVars) -> PDF:
        if len(node.args) != 1 or node.keywords or not isinstance(node.args[0], ast.Name):
            raise NodeError(self, 'valid_inputs(consumer) requires one named input node')
        consumer = varss.nodes.get(node.args[0].id)
        if consumer is None or consumer.runtime_node_meta is None:
            raise NodeError(self, 'valid_inputs() requires a graph node with input contracts')
        if not any(port.validation is not None for port in consumer.runtime_node_meta.spec.input_ports):
            raise NodeError(self, 'valid_inputs() consumer has no input contracts')
        graph = self.context.instance_graph
        if graph is None:
            raise NodeError(self, 'valid_inputs() requires an instance graph')
        years = graph.spec.years.historical
        if years is None:
            instance = self.context.instance
            years = list(
                range(instance.minimum_historical_year, (instance.maximum_historical_year or instance.reference_year) + 1)
            )
        # Both tiers count: an input that misses a submission requirement is still not a valid input.
        problems = collect_instance_value_violations(
            self.context.instance, node_uuid=consumer.runtime_node_meta.id, undeclared='evaluate'
        )
        failed = {year for problem in problems for year in problem.years}
        frame = pl.DataFrame({
            YEAR_COLUMN: years,
            VALUE_COLUMN: [float(year not in failed) for year in years],
            FORECAST_COLUMN: [False] * len(years),
        })
        return ppl.to_ppdf(
            frame, meta=ppl.DataFrameMeta(primary_keys=[YEAR_COLUMN], units={VALUE_COLUMN: unit_registry.dimensionless})
        )

    def _custom_remove_subset(self, _func: str, node: ast.Call, varss: EvalVars, df: EvalOutput) -> EvalOutput:
        if len(node.args) != 2 or node.keywords:
            raise NodeError(self, 'remove_subset(total, subset) requires two dataframe arguments')
        subset = self.eval_tree(node.args[1], varss)
        if not isinstance(df, PDF) or not isinstance(subset, PDF):
            raise NodeError(self, 'remove_subset(total, subset) requires two dataframe arguments')
        return df.paths.remove_subset(subset)

    def _custom_baseline_values(self, node: ast.Call, varss: EvalVars) -> EvalOutput:
        """
        Handle baseline_values(input): the input's output under the baseline scenario.

        The baseline is the only scenario a formula can ask for. It is found by its role, so
        the formula holds no scenario identifier. The input reference is not evaluated eagerly.
        """
        if len(node.args) != 1:
            raise NodeError(self, 'baseline_values(input) takes exactly one argument')
        node_arg = node.args[0]
        if not isinstance(node_arg, ast.Name) or node_arg.id not in varss.nodes:
            raise NodeError(self, 'The argument to baseline_values() must be a reference to an input node')
        return varss.nodes[node_arg.id].get_baseline_output_pl(target_node=self)

    def _custom_chp_heat_share(self, func: str, node: ast.Call, varss: EvalVars, df: EvalOutput) -> EvalOutput:
        """
        Handle the CHP allocation functions: the share of a plant's emissions allocated to its heat.

        ``chp_heat_share(electricity_fraction, electricity_weight, heat_weight)`` is the weighted
        split that every method is a case of, ``exergetic_heat_share(electricity_fraction, t_supply,
        t_return, t_ambient)`` weights the products by the work they could do, and
        ``bisko_heat_share(electricity_fraction, t_supply, t_return)`` is the exergetic split with the
        ambient temperature BISKO fixes. Every argument is a series, and a row has a share only where
        all of them have a value; see `nodes.chp_allocation`. A node whose formula calls
        ``bisko_heat_share`` declares that its allocation conforms to BISKO
        (`allocation_conforms_to_bisko`).
        """
        arg_names, compute = self._CHP_HEAT_SHARE_FUNCTIONS[func]
        signature = '%s(%s)' % (func, ', '.join(arg_names))
        if len(node.args) != len(arg_names) or node.keywords:
            raise NodeError(self, '%s takes %d arguments' % (signature, len(arg_names)))
        args = [df, *(self.eval_tree(arg, varss) for arg in node.args[1:])]
        if not all(isinstance(arg, PDF) for arg in args):
            raise NodeError(self, '%s needs %d series, such as dataset columns, not numbers' % (signature, len(arg_names)))
        return compute(self, *args)

    def _custom_conforms_to_bisko(self, node: ast.Call, varss: EvalVars) -> PDF:
        """
        Handle ``conforms_to_bisko(allocation)``: 1 in every year if that input node's CHP split is BISKO's, else 0.

        The input node answers for itself, through its ``allocation_conforms_to_bisko`` property, so
        this function knows nothing about how a split is computed. The years run from the minimum
        historical year to the model end year, and those after the last historical year are forecast.
        """
        if len(node.args) != 1 or node.keywords or not isinstance(node.args[0], ast.Name):
            raise NodeError(self, 'conforms_to_bisko(allocation) takes one input node')
        allocation = varss.nodes.get(node.args[0].id)
        if allocation is None:
            raise NodeError(self, "conforms_to_bisko(): '%s' is not an input node" % node.args[0].id)
        conforms = getattr(allocation, 'allocation_conforms_to_bisko', None)
        if conforms is None:
            raise NodeError(
                self,
                "conforms_to_bisko(): input node '%s' does not say whether its allocation conforms to BISKO. "
                'It must be a CHP allocation node.' % allocation.id,
            )
        instance = self.context.instance
        years = list(range(instance.minimum_historical_year, instance.model_end_year + 1))
        last_historical = instance.maximum_historical_year or instance.reference_year
        frame = pl.DataFrame(
            {
                YEAR_COLUMN: years,
                VALUE_COLUMN: [1.0 if conforms else 0.0] * len(years),
                FORECAST_COLUMN: [year > last_historical for year in years],
            },
            schema={YEAR_COLUMN: pl.Int64, VALUE_COLUMN: pl.Float64, FORECAST_COLUMN: pl.Boolean},
        )
        return ppl.to_ppdf(
            frame, meta=ppl.DataFrameMeta(primary_keys=[YEAR_COLUMN], units={VALUE_COLUMN: unit_registry.dimensionless})
        )

    @property
    def allocation_conforms_to_bisko(self) -> bool:
        """
        Whether this node computes BISKO's CHP split: its formula calls ``bisko_heat_share``.

        The function fixes the method and the ambient temperature, so the formula cannot apply the
        split another way while calling it. Read by ``conforms_to_bisko`` in a downstream formula.
        """
        try:
            formula = self.formula
        except NodeError:
            return False
        return any(
            isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == 'bisko_heat_share'
            for call in ast.walk(ast.parse(formula, '<string>', mode='eval'))
        )

    def _custom_convert_gwp(self, _func: str, _node: ast.Call, _varss: EvalVars, df: EvalOutput) -> EvalOutput:
        assert isinstance(df, PDF)
        return convert_to_co2e(df, 'greenhouse_gases')

    def _custom_sum_dim(self, _func: str, node: ast.Call, _varss: EvalVars, df: EvalOutput) -> EvalOutput:
        """Handle ``sum_dim(df, dim)``, or ``sum_dim(df)`` to sum over every dimension the frame has."""
        assert len(node.args) in (1, 2), 'sum_dim(df[, dim]) takes one or two arguments'
        assert isinstance(df, PDF)
        if len(node.args) == 1:
            # For a total whose consumer should not need to know the source's dimensions, such
            # as a module reading an instance's `net_emissions`.
            return df.paths.sum_over_dims()
        dim_arg = node.args[1]
        assert isinstance(dim_arg, ast.Name)
        assert isinstance(dim_arg.id, str)
        return df.paths.sum_over_dims(dim_arg.id)

    def _sum_dim_of_product(self, calls: list[ast.Call], product: ast.expr, varss: EvalVars) -> EvalOutput:
        """
        Evaluate ``sum_dim(sum_dim(a * b * ..., x), y)`` without building the whole product first.

        ``calls`` are the ``sum_dim`` calls from the outermost in, and ``product`` is the
        product inside them. Each multiplication is told which dimensions survive it: those
        the result keeps, and those a later factor still needs. ``multiply_with_dims`` then
        sums a dimension only one side has before the join, and a shared one right after
        it. The result is the literal product summed afterwards; see
        ``docs/plans/monte-carlo-uncertainty.md`` §4.

        Only the left spine of the product is split into factors, which is how ``a * b * c``
        parses, so the order of the multiplications, and with it the unit, stays the
        literal one. The literal route is taken when a factor is a number or carries
        qualifiers, or when a named dimension is in no factor or named twice, which the
        literal route reports.
        """
        factors = [self.eval_tree(factor, varss) for factor in _left_spine_factors(product)]
        frames = [factor for factor in factors if isinstance(factor, PDF)]
        dims: set[str] = set().union(*(frame.dim_ids for frame in frames))
        named = [call.args[1].id for call in calls if len(call.args) == 2 and isinstance(call.args[1], ast.Name)]
        sums_everything = len(calls[-1].args) == 1
        fusable = (
            len(frames) == len(factors)
            and not any(frame.qualifier_cols for frame in frames)
            and (len(calls) == 1 if sums_everything else len(set(named)) == len(named) == len(calls))
            and set(named) <= dims
        )
        if not fusable:
            value = factors[0]
            for factor in factors[1:]:
                value = self.apply_mul(value, factor)
            for call in reversed(calls):
                value = self._custom_sum_dim('sum_dim', call, varss, value)
            return value

        dropped = dims if sums_everything else set(named)
        result = frames[0]
        for i, frame in enumerate(frames[1:], start=1):
            needed_later: set[str] = set().union(*(later.dim_ids for later in frames[i + 1 :]))
            result = result.paths.multiply_with_dims(frame, how='inner', keep_dims=(dims - dropped) | needed_later)
        # A sum gives 0, never null; the last product may not have summed anything itself.
        meta = result.get_meta()
        out = result.with_columns(sample_frames.fill_null(result, result.metric_cols[0], 0.0)).sort(meta.primary_keys)
        return ppl.to_ppdf(out, meta=meta)

    def _custom_prod_dim(self, _func: str, node: ast.Call, _varss: EvalVars, df: EvalOutput) -> EvalOutput:
        assert len(node.args) == 2
        assert isinstance(df, PDF)
        dim_arg = node.args[1]
        assert isinstance(dim_arg, ast.Name)
        assert isinstance(dim_arg.id, str)
        return df.paths.prod_over_dims(dim_arg.id)

    def _custom_mean_dim(self, _func: str, node: ast.Call, _varss: EvalVars, df: EvalOutput) -> EvalOutput:
        assert len(node.args) == 2
        assert isinstance(df, PDF)
        dim_arg = node.args[1]
        assert isinstance(dim_arg, ast.Name)
        assert isinstance(dim_arg.id, str)
        return df.paths.mean_over_dims(dim_arg.id)

    def _custom_min_dim(self, _func: str, node: ast.Call, _varss: EvalVars, df: EvalOutput) -> EvalOutput:
        assert len(node.args) == 2
        assert isinstance(df, PDF)
        dim_arg = node.args[1]
        assert isinstance(dim_arg, ast.Name)
        assert isinstance(dim_arg.id, str)
        return df.paths.min_over_dims(dim_arg.id)

    def _custom_max_dim(self, _func: str, node: ast.Call, _varss: EvalVars, df: EvalOutput) -> EvalOutput:
        assert len(node.args) == 2
        assert isinstance(df, PDF)
        dim_arg = node.args[1]
        assert isinstance(dim_arg, ast.Name)
        assert isinstance(dim_arg.id, str)
        return df.paths.max_over_dims(dim_arg.id)

    def _ast_category_label(self, node: ast.expr) -> str:
        """Parse a dimension category id (quoted string or bare identifier, like ``dim``)."""
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        raise NodeError(self, 'Expected a string literal or identifier for the category name.')

    def _ast_str_sequence_literal(self, node: ast.expr) -> list[str]:
        """Parse ``['a', 'b']``, ``(a, b)``, or mixed quoted/unquoted category ids from the formula AST."""
        if not isinstance(node, (ast.List, ast.Tuple)):
            raise NodeError(self, 'Expected a list or tuple of category names.')
        return [self._ast_category_label(el) for el in node.elts]

    def _custom_sum_into_cat(self, _func: str, node: ast.Call, _varss: EvalVars, df: EvalOutput) -> EvalOutput:
        """
        Handle ``sum_into_cat``; see ``PathsExt.sum_into_cat``.

        Syntax: ``sum_to_cat(df, dim, [src, ...], target)``. Use identifiers or quoted strings for
        ``dim``, each source category, and ``target``.
        """
        assert len(node.args) == 4, 'sum_into_cat(df, dim, source_categories, target) requires four arguments'
        assert isinstance(df, PDF)
        dim_arg = node.args[1]
        assert isinstance(dim_arg, ast.Name)
        sources = self._ast_str_sequence_literal(node.args[2])
        target = self._ast_category_label(node.args[3])
        return df.paths.sum_into_cat(dim_arg.id, sources, target)

    def _custom_zero_fill(self, _func: str, _node: ast.Call, _varss: EvalVars, df: EvalOutput) -> EvalOutput:
        assert isinstance(df, PDF)
        wide = df.paths.to_wide()
        meta = wide.get_meta()
        zdf = wide.fill_null(0)
        return qualifiers.carry_over(df, ppl.to_ppdf(zdf, meta=meta).paths.to_narrow())

    def _custom_from_year(self, _func: str, node: ast.Call, _varss: EvalVars, df: EvalOutput) -> EvalOutput:
        """
        Handle ``from_year(df, year)``: keep only the years from ``year`` on.

        For quantities that only exist from a given year, such as a budget that starts counting
        on a fixed date. Dropping the earlier rows, rather than zeroing them, keeps a later
        subtraction from inventing values for years the quantity does not cover.
        """
        assert len(node.args) == 2, 'from_year(df, year) requires two arguments'
        if not isinstance(df, PDF):
            raise NodeError(self, 'from_year() needs a data frame as its first argument')
        year_arg = node.args[1]
        if not isinstance(year_arg, ast.Constant) or not isinstance(year_arg.value, int) or isinstance(year_arg.value, bool):
            raise NodeError(self, 'from_year() needs a literal year as its second argument')
        return df.filter(pl.col(YEAR_COLUMN) >= year_arg.value)

    def _custom_constant_frame(self, _func: str, node: ast.Call, _varss: EvalVars, value: EvalOutput) -> EvalOutput:
        """
        Handle ``constant_frame(value[, 'unit'])``: one value in every year of the model.

        The years run from the minimum historical year to the model end year, the same years the
        ``extend_all`` operation and the ``extend_history`` binding option cover. ``value`` is a
        number, a parameter with a unit, or a boolean parameter (true = 1, false = 0). The optional
        unit is a quoted string; it labels a bare number and converts a quantity that has a unit.
        """
        if len(node.args) not in (1, 2) or node.keywords:
            raise NodeError(self, "constant_frame(value[, 'unit']) takes one or two arguments")
        if isinstance(value, bool):
            quantity = Quantity(float(value), 'dimensionless')
        elif isinstance(value, Quantity):
            quantity = value
        else:
            raise NodeError(self, 'constant_frame() needs a number or a parameter as its first argument, not a data frame')
        if len(node.args) == 2:
            unit_arg = node.args[1]
            if not isinstance(unit_arg, ast.Constant) or not isinstance(unit_arg.value, str):
                raise NodeError(self, "constant_frame() needs a quoted unit such as 'kt/a' as its second argument")
            unit = unit_registry.parse_units(unit_arg.value)
            if quantity.units == unit_registry.dimensionless and unit.dimensionality != quantity.dimensionality:
                quantity = Quantity(quantity.m, unit)
            else:
                quantity = quantity.to(unit)
        instance = self.context.instance
        # The years `extend_all` and the `extend_history` binding option cover, so that a constant
        # lines up with every series it is combined with.
        years = range(instance.minimum_historical_year, instance.model_end_year + 1)
        frame = pl.DataFrame(
            {
                YEAR_COLUMN: list(years),
                VALUE_COLUMN: [float(quantity.m)] * len(years),
                FORECAST_COLUMN: [False] * len(years),
            },
            schema={YEAR_COLUMN: pl.Int64, VALUE_COLUMN: pl.Float64, FORECAST_COLUMN: pl.Boolean},
        )
        return ppl.to_ppdf(frame, meta=ppl.DataFrameMeta(primary_keys=[YEAR_COLUMN], units={VALUE_COLUMN: quantity.units}))

    def _custom_temporal(self, func: str, _node: ast.Call, _varss: EvalVars, df: EvalOutput) -> EvalOutput:
        """Apply a canonical temporal operation, shared with the pipeline executor and binding transformations."""
        from nodes.transforms import PipelineEnv, backfill_leading_values, extend_to_end_year, interpolate_years

        if not isinstance(df, PDF):
            raise NodeError(self, f'{func}() needs a series over years')
        env = PipelineEnv(context=self.context, node=self)
        if func == 'interpolate':
            return qualifiers.carry_over(df, interpolate_years(df, env), fill='interpolate')
        if func == 'extend':
            return qualifiers.carry_over(df, extend_to_end_year(df, env), fill='extend')
        return qualifiers.carry_over(df, backfill_leading_values(df), fill='backfill')

    def _custom_select_category(self, _func: str, node: ast.Call, _varss: EvalVars, df: EvalOutput) -> EvalOutput:
        """`select_category(x, dimension='category')`, or `dimension=parameter`: the shared `select_category` operation."""
        from nodes.transforms import PipelineEnv, select_category

        selections = [kw for kw in node.keywords if kw.arg is not None]
        if not isinstance(df, PDF) or len(node.args) != 1 or len(selections) != 1:
            raise NodeError(self, "select_category() takes one input and one dimension=category, e.g. sector='heating'")
        selection = selections[0]
        match selection.value:
            case ast.Constant(value=str() as category):
                pass
            case ast.Name(id=param_id):
                param = self.get_parameter(param_id, required=False) or self.context.get_parameter(param_id)
                if not isinstance(param.value, str):
                    raise NodeError(self, f"Parameter '{param_id}' does not name a category")
                category = param.value
            case _:
                raise NodeError(self, 'select_category(): a category is a quoted id or a parameter')
        return select_category(df, cast('str', selection.arg), category, PipelineEnv(context=self.context, node=self))

    def referenced_global_parameters(self) -> list[str]:
        """Global parameters the formula selects categories by: the node depends on them."""
        formula = self.formula
        if not formula:
            return []
        names: list[str] = []
        for call in ast.walk(ast.parse(formula, '<string>', mode='eval')):
            if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.func.id != 'select_category':
                continue
            names.extend(
                keyword.value.id
                for keyword in call.keywords
                if isinstance(keyword.value, ast.Name) and keyword.value.id not in self.parameters
            )
        return [name for name in names if name in self.context.global_parameters]

    def _custom_select_port(self, _func: str, node: ast.Call, varss: EvalVars, df: EvalOutput) -> EvalOutput:
        assert len(node.args) == 3
        assert isinstance(df, bool)
        return self.eval_tree(node.args[1], varss) if df else self.eval_tree(node.args[2], varss)

    def _custom_float(self, _func: str, node: ast.Call, _varss: EvalVars, df: EvalOutput) -> EvalOutput:
        # FIXME Does this actually make sense?
        assert isinstance(df, bool)
        assert len(node.args) == 1
        return Quantity(1.0, 'dimensionless') if df else Quantity(0.0, 'dimensionless')

    def _custom_coalesce_df(self, _func: str, node: ast.Call, varss: EvalVars, _df: EvalOutput) -> EvalOutput:
        assert len(node.args) == 2
        df1 = self.eval_tree(node.args[0], varss)
        df2 = self.eval_tree(node.args[1], varss)
        assert isinstance(df1, PDF)
        assert isinstance(df2, PDF)
        return df1.paths.coalesce_df(df2, how='outer')

    def _custom_prefer_by_year(self, _func: str, node: ast.Call, varss: EvalVars, _df: EvalOutput | None) -> EvalOutput:
        assert len(node.args) in (2, 3), 'prefer_by_year(preferred, fallback[, coverage]) takes two or three arguments'
        coverage = None
        if len(node.args) == 3:
            coverage = self.eval_tree(node.args[2], varss)
            assert isinstance(coverage, PDF)
            # A wholly absent optional source must not be evaluated: it may need
            # inputs (such as CHP plant parameters) that the city has not supplied.
            # A null or empty coverage frame is unknown, so keep normal error behavior.
            if coverage.height and coverage.get_column(VALUE_COLUMN).fill_null(1).eq(0).all():
                fallback = self.eval_tree(node.args[1], varss)
                assert isinstance(fallback, PDF)
                return self._selected_source(fallback, node.args[1], varss)
        preferred = self.eval_tree(node.args[0], varss)
        fallback = self.eval_tree(node.args[1], varss)
        assert isinstance(preferred, PDF)
        assert isinstance(fallback, PDF)
        preferred = self._selected_source(preferred, node.args[0], varss)
        fallback = self._selected_source(fallback, node.args[1], varss)
        return preferred.paths.prefer_by_year(fallback, coverage)

    def _custom_prefer_by_cell(self, _func: str, node: ast.Call, varss: EvalVars, _df: EvalOutput) -> EvalOutput:
        assert len(node.args) == 3, 'prefer_by_cell(preferred, fallback, coverage) takes three arguments'
        preferred = self.eval_tree(node.args[0], varss)
        fallback = self.eval_tree(node.args[1], varss)
        coverage = self.eval_tree(node.args[2], varss)
        assert isinstance(preferred, PDF)
        assert isinstance(fallback, PDF)
        assert isinstance(coverage, PDF)
        preferred = self._selected_source(preferred, node.args[0], varss)
        fallback = self._selected_source(fallback, node.args[1], varss)
        return preferred.paths.prefer_by_cell(fallback, coverage)

    def _custom_split_categories(self, _func: str, node: ast.Call, varss: EvalVars, _df: EvalOutput) -> EvalOutput:
        """
        Handle ``split_categories(data, reference, 'dim', 'agg: member + member, ...')``.

        Each group names an aggregate category and, after the colon, its members joined by ``+``;
        the first member receives the whole value where the reference gives no proportions.
        """
        assert len(node.args) == 4, "split_categories(data, reference, 'dim', 'agg: a + b, ...') takes four arguments"
        data = self.eval_tree(node.args[0], varss)
        reference = self.eval_tree(node.args[1], varss)
        assert isinstance(data, PDF)
        assert isinstance(reference, PDF)
        dim_arg, spec_arg = node.args[2], node.args[3]
        if not (isinstance(dim_arg, ast.Constant) and isinstance(dim_arg.value, str)):
            raise NodeError(self, 'The third argument to split_categories() must be a quoted dimension id')
        if not (isinstance(spec_arg, ast.Constant) and isinstance(spec_arg.value, str)):
            raise NodeError(self, 'The fourth argument to split_categories() must be a quoted group specification')
        groups: dict[str, list[str]] = {}
        for part in spec_arg.value.split(','):
            if not part.strip():
                continue
            agg, sep, members = part.partition(':')
            member_ids = [m.strip() for m in members.split('+') if m.strip()]
            if not sep or not agg.strip() or not member_ids:
                raise NodeError(self, f"Invalid split_categories() group '{part.strip()}'; expected 'agg: a + b'")
            groups[agg.strip()] = member_ids
        return data.paths.split_categories(reference, dim_arg.value, groups)

    def _source_uuid(self, node: Node) -> str:
        if node.runtime_node_meta is not None:
            return str(node.runtime_node_meta.id)
        return str(uuid5(NAMESPACE_URL, f'{self.context.instance.id}:{node.id}'))

    def _selected_source(self, value: PDF, expression: ast.AST, varss: EvalVars) -> PDF:
        if isinstance(expression, ast.Name) and expression.id in varss.nodes:
            return qualifiers.with_selected_source(value, self._source_uuid(varss.nodes[expression.id]))
        return value

    def _custom_has_source(self, _func: str, node: ast.Call, varss: EvalVars, df: EvalOutput) -> EvalOutput:
        if not isinstance(df, PDF) or len(node.args) != 2 or not isinstance(node.args[1], ast.Name):
            raise NodeError(self, 'has_source(value, source) requires a value and a named input node')
        source = varss.nodes.get(node.args[1].id)
        if source is None:
            raise NodeError(self, 'has_source() source must name an input node')
        column = df.qualifier_cols.get(VALUE_COLUMN)
        if column is None or qualifiers.SOURCES not in {d.identifier for d in qualifiers.catalog_for_frames(df).definitions}:
            flag = pl.lit(None, dtype=pl.Float64)
        else:
            flag = pl.col(column).struct.field(qualifiers.SOURCES).list.contains(self._source_uuid(source)).cast(pl.Float64)
        keys = [key for key in (*df.primary_keys, FORECAST_COLUMN) if key in df.columns]
        return ppl.to_ppdf(
            pl.DataFrame(df).select([*keys, flag.alias(VALUE_COLUMN)]),
            meta=ppl.DataFrameMeta(
                primary_keys=df.primary_keys,
                units={VALUE_COLUMN: unit_registry.dimensionless},
            ),
        )

    def _qualifier_path(self, selector: ast.AST, frame: PDF) -> tuple[tuple[str, ...], pl.DataType | DataTypeClass]:
        path: list[str] = []
        while isinstance(selector, ast.Attribute):
            path.append(selector.attr)
            selector = selector.value
        if not isinstance(selector, ast.Name):
            raise NodeError(self, 'A qualifier selector must be a catalog field path, such as reported.any')
        path.append(selector.id)
        path.reverse()
        definitions = {definition.identifier: definition for definition in self.context.qualifiers.definitions}
        definitions.update({definition.identifier: definition for definition in qualifiers.catalog_for_frames(frame).definitions})
        definition = definitions.get(path[0])
        if definition is None:
            raise NodeError(self, f'Unknown qualifier {path[0]!r}')
        dtype = definition.dtype
        for part in path[1:]:
            if not isinstance(dtype, pl.Struct) or part not in {field.name for field in dtype.fields}:
                raise NodeError(self, f'Unknown qualifier field {".".join(path)!r}')
            dtype = next(field.dtype for field in dtype.fields if field.name == part)
        return tuple(path), dtype

    def _custom_qualifier(self, _func: str, node: ast.Call, _varss: EvalVars, df: EvalOutput) -> EvalOutput:
        if not isinstance(df, PDF) or len(node.args) != 2 or node.keywords:
            raise NodeError(self, 'qualifier(value, field.path) requires a value and a qualifier selector')
        path, dtype = self._qualifier_path(node.args[1], df)
        keys = [col for col in (*df.primary_keys, FORECAST_COLUMN) if col in df.columns]
        qual = df.qualifier_cols.get(VALUE_COLUMN)
        if qual is None or path[0] not in {d.identifier for d in qualifiers.catalog_for_frames(df).definitions}:
            expression = pl.lit(None, dtype=dtype)
        else:
            expression = pl.col(qual)
            for part in path:
                expression = expression.struct.field(part)
        if dtype == pl.Boolean:
            expression = expression.cast(pl.Float64)
        out = pl.DataFrame(df).select([*keys, expression.alias(VALUE_COLUMN)])
        return ppl.to_ppdf(
            out,
            meta=ppl.DataFrameMeta(
                units={VALUE_COLUMN: unit_registry.dimensionless},
                primary_keys=df.primary_keys,
            ),
        )

    def _custom_with_qualifier(self, _func: str, node: ast.Call, varss: EvalVars, df: EvalOutput) -> EvalOutput:
        if not isinstance(df, PDF) or len(node.args) != 3 or node.keywords:
            raise NodeError(self, 'with_qualifier(value, field.path, replacement) requires three arguments')
        path, dtype = self._qualifier_path(node.args[1], df)
        replacement = self.eval_tree(node.args[2], varss)
        if not isinstance(replacement, PDF) or replacement.paths.index_has_duplicates():
            raise NodeError(self, 'A qualifier replacement must have an unambiguous coordinate index')
        if not set(replacement.primary_keys).issubset(df.primary_keys):
            raise NodeError(self, 'Reduce replacement dimensions explicitly before assigning a qualifier')
        replacement_dtype = replacement.schema[VALUE_COLUMN]
        if replacement_dtype != dtype and not (dtype == pl.Boolean and replacement_dtype.is_numeric()):
            raise NodeError(self, f'Qualifier {".".join(path)} requires {dtype}, got {replacement_dtype}')
        definitions = {d.identifier: d for d in self.context.qualifiers.definitions}
        definitions.update({d.identifier: d for d in qualifiers.catalog_for_frames(df).definitions})
        catalog = qualifiers.QualifierCatalog(tuple(definitions.values()))
        column = qualifiers.qualifier_column(VALUE_COLUMN)
        if column not in df.columns:
            df = df.with_columns(pl.lit(None, dtype=catalog.dtype).alias(column))
        else:
            df = qualifiers.align_frame(df, catalog)
        keys = replacement.primary_keys
        source = pl.DataFrame(replacement).select([
            *[pl.col(key).cast(df.schema[key]) for key in keys],
            pl.col(VALUE_COLUMN).cast(dtype).alias('_QualifierReplacement'),
        ])
        joined = pl.DataFrame(df).join(source, on=keys, how='left', nulls_equal=True)

        def replace_field(expression: pl.Expr, current_dtype: pl.DataType | DataTypeClass, remaining: tuple[str, ...]) -> pl.Expr:
            if not remaining:
                return pl.col('_QualifierReplacement')
            assert isinstance(current_dtype, pl.Struct)
            return pl.struct([
                (
                    replace_field(expression.struct.field(field.name), field.dtype, remaining[1:])
                    if field.name == remaining[0]
                    else expression.struct.field(field.name)
                ).alias(field.name)
                for field in current_dtype.fields
            ]).cast(current_dtype)

        joined = joined.with_columns(replace_field(pl.col(column), catalog.dtype, path).alias(column))
        return ppl.to_ppdf(joined.drop('_QualifierReplacement'), meta=df.get_meta())

    def _custom_max_min(self, func: str, node: ast.Call, varss: EvalVars, _df: EvalOutput) -> EvalOutput:
        assert len(node.args) == 2, f'{func}(a, b) requires two arguments'
        left = self.eval_tree(node.args[0], varss)
        right = self.eval_tree(node.args[1], varss)
        return self._apply_max_min(left, right, cast("Literal['max', 'min']", func))

    def _custom_and_or(self, func: str, node: ast.Call, varss: EvalVars, _df: EvalOutput) -> EvalOutput:
        assert len(node.args) == 2, f'{func}(a, b) requires two arguments'
        left = self.eval_tree(node.args[0], varss)
        right = self.eval_tree(node.args[1], varss)
        op: Literal['max', 'min'] = 'min' if func == 'and' else 'max'
        result = self._apply_max_min(left, right, op)
        self._append_non_binary_warning_if_needed(left, right, result, cast("Literal['and', 'or']", func))
        return result

    def _apply_max_min(self, left: EvalOutput, right: EvalOutput, op: Literal['max', 'min']) -> EvalOutput:
        """Element-wise max or min. For 0/1 values, max(a,b) is logical OR, min(a,b) is logical AND."""
        if isinstance(left, Quantity) and isinstance(right, Quantity):
            unit = left.u
            r_m: float = right.to(unit).m
            l_m: float = left.m
            val = max(l_m, r_m) if op == 'max' else min(l_m, r_m)
            return Quantity(val, unit)
        if isinstance(left, PDF) and isinstance(right, Quantity):
            unit = left.get_unit(VALUE_COLUMN)
            scalar = float(right.to(unit).m)
            return left.paths.max_with_scalar(scalar) if op == 'max' else left.paths.min_with_scalar(scalar)
        if isinstance(left, Quantity) and isinstance(right, PDF):
            unit = right.get_unit(VALUE_COLUMN)
            scalar = float(left.to(unit).m)
            return right.paths.max_with_scalar(scalar) if op == 'max' else right.paths.min_with_scalar(scalar)
        if isinstance(left, PDF) and isinstance(right, PDF):
            return left.paths.max_with(right) if op == 'max' else left.paths.min_with(right)
        raise NotImplementedError(f'{op} requires two parameters that are quantities or dataframes.')

    def _has_non_binary_values(self, x: EvalOutput) -> bool:
        """Return True if any value deviates from 0 and from 1 by more than LOGICAL_TOLERANCE."""
        tol = LOGICAL_TOLERANCE
        if isinstance(x, Quantity):
            m = float(x.to(unit_registry.parse_units('dimensionless')).m)
            return abs(m) > tol and abs(m - 1.0) > tol
        if isinstance(x, PDF):
            col = x.get_column(VALUE_COLUMN)
            near_zero = col.abs() <= tol
            near_one = (col - 1.0).abs() <= tol
            return bool((~(near_zero | near_one)).any())
        return False

    def _append_non_binary_warning_if_needed(
        self,
        left: EvalOutput,
        right: EvalOutput,
        result: EvalOutput,
        func_name: Literal['and', 'or'],
    ) -> None:
        """If and()/or() received non-binary values, append a warning to result._explanation (when result is PDF)."""
        if (self._has_non_binary_values(left) or self._has_non_binary_values(right)) and isinstance(result, PDF):
            msg = _('Logical %(func)s() received values outside {0, 1}; interpreted as fuzzy logic.') % {'func': func_name}
            result._explanation.append(msg)

    def eval_tree(self, tree: ast.AST, varss: EvalVars) -> EvalOutput:
        EVALUATORS: dict[type, Callable[[Any, EvalVars], EvalOutput]] = {
            ast.Expression: self.eval_expression,
            ast.Constant: self.eval_constant,
            ast.Name: self.eval_name,
            ast.BinOp: self.eval_binop,
            ast.Compare: self.eval_compare,
            ast.Call: self.eval_call,
            ast.UnaryOp: self.eval_unaryop,
        }

        for ast_type, evaluator in EVALUATORS.items():
            if isinstance(tree, ast_type):
                return evaluator(tree, varss)

        raise NodeError(self, 'Expression "%s" is not supported in formulas' % _ast_text(tree))

    def eval_unaryop(self, node: ast.UnaryOp, varss: EvalVars) -> EvalOutput:
        """Unary minus and plus on a number or a data frame; `-x` keeps x's unit, rows and nulls."""
        if not isinstance(node.op, ast.USub | ast.UAdd):
            raise NodeError(self, 'Unary operators such as "%s" are not supported in formulas' % _ast_text(node))
        operand = self.eval_tree(node.operand, varss)
        if isinstance(operand, bool):
            raise NodeError(self, 'Unary "%s" needs a number or a data frame, not a boolean' % _ast_text(node))
        if isinstance(node.op, ast.UAdd):
            return operand
        if isinstance(operand, PDF):
            if isinstance(operand.schema[VALUE_COLUMN], pl.Array):
                # Polars cannot negate sample vectors, but multiplies them.
                return operand.with_columns(pl.col(VALUE_COLUMN) * -1.0)
            return operand.with_columns(-pl.col(VALUE_COLUMN))
        return -operand

    def _collect_used_node_names(self, tree: ast.AST, varss: EvalVars) -> set[str]:
        """Collect node names that are actually used in the formula AST."""
        used_names: set[str] = set()

        def visit(node: ast.AST) -> None:
            if isinstance(node, ast.Name) and node.id in varss.nodes:
                used_names.add(node.id)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {'qualifier', 'with_qualifier'}:
                visit(node.args[0])
                if node.func.id == 'with_qualifier' and len(node.args) > 2:
                    visit(node.args[2])
                return
            for child in ast.iter_child_nodes(node):
                visit(child)

        visit(tree)
        return used_names

    def evaluate_formula(self, formula: str, varss: EvalVars) -> PDF:
        tree = ast.parse(formula, '<string>', mode='eval')
        ret = self.eval_tree(tree, varss)
        assert isinstance(ret, PDF)
        return ret

    def _collect_eval_vars(self) -> EvalVars:  # noqa: C901, PLR0912
        nodes = {}
        for edge in self.edges:
            if edge.output_node != self:
                continue
            n = edge.input_node
            nodes[n.id] = n
            for tag in edge.tags:
                nodes[tag] = n

        datasets = {}
        for ds in self.input_dataset_instances:
            tags = [tag for tag in ds.tags if tag != 'cleaned']
            has_cleaned = 'cleaned' in ds.tags

            for tag in tags:
                if has_cleaned:
                    df = self.get_cleaned_dataset(tag=tag)
                else:
                    df = self.get_input_dataset_pl(tag=tag)
                if df is not None:
                    datasets[tag] = df

        # Collect parameters that have units (for use in formulas)
        parameters: dict[str, QuantityType | bool] = {}
        for param_id, param in self.parameters.items():
            val: Any
            if param.has_unit():
                val = self.get_parameter_value(param_id, required=False, units=True)
                if val is not None:
                    assert isinstance(val, Quantity)
                    parameters[param_id] = val
            else:
                val = self.get_parameter_value(param_id, required=False)
                if isinstance(val, bool):
                    parameters[param_id] = val
                elif isinstance(val, (int, float)):
                    raise NodeError(self, 'Parameter must have a unit in this context.')

        return EvalVars(nodes, datasets, parameters)

    def _tags_towards(self, node: Node) -> Iterator[Collection[str]]:
        """Yield the tag sets that speak for ``node`` as an input of this one: each edge's, then its own."""
        for edge in self.edges:
            if edge.output_node is self and edge.input_node is node:
                yield edge.tags
        yield node.tags

    def compute(self) -> PDF:
        varss = self._collect_eval_vars()
        formula = self.formula
        tree = ast.parse(formula, '<string>', mode='eval')
        used_node_names = self._collect_used_node_names(tree, varss)

        df = self.eval_tree(tree, varss)
        assert isinstance(df, PDF)
        dtype = df.schema[VALUE_COLUMN]
        if not (dtype.is_numeric() or (isinstance(dtype, pl.Array) and dtype.inner.is_float())):
            raise NodeError(self, 'A formula output must be numeric; select a qualifier leaf rather than a struct')
        df = df.ensure_unit(VALUE_COLUMN, self.get_default_output_metric().unit)
        extend = self.get_parameter_value('extend_last_historical_value', required=False)
        if extend:
            df = extend_last_historical_value_pl(df, self.get_end_year())

        # Implicit add: inputs tagged add_to_existing_dims are added without being in the formula
        implicit_add = self.get_input_nodes(tag='add_to_existing_dims')
        if implicit_add:
            df = self.add_nodes_pl(df, implicit_add)

        # Unused nodes (not in formula, not ignore_content, not impute) are also added for backward compatibility
        all_nodes = set(varss.nodes.values())
        used_nodes = {varss.nodes[name] for name in used_node_names if name in varss.nodes}
        unused_nodes = list(all_nodes - used_nodes)
        for edge in self.edges:
            node = edge.input_node
            if node in unused_nodes and (
                'ignore_content' in edge.tags
                or 'ignore_content' in node.tags
                or 'impute' in edge.tags
                or 'impute' in node.tags
                or node.quantity == 'argument'
            ):
                unused_nodes.remove(node)

        # Imported here, not at module scope: `nodes.operands` reaches back into this module
        # via `nodes.explanations`.
        from .operands import FACTOR_TAG, PARTIAL_FACTOR_TAG

        # An input the formula does not name is added -- unless it says outright that it is a
        # factor. Only an explicit `non_additive` diverts here: the untagged case keeps being
        # added exactly as before, so no existing config changes meaning. Without this, a factor
        # wired onto a formula node was added to it, which for a dimensionless ratio against a
        # dimensioned node is not a wrong answer but an incompatible-unit crash.
        unused_factors = [node for node in unused_nodes if any(FACTOR_TAG in tags for tags in self._tags_towards(node))]
        unused_nodes = [node for node in unused_nodes if node not in unused_factors]

        if unused_nodes:
            try:
                df = self.add_nodes_pl(df, unused_nodes)
            except NodeError as e:
                err = _('Input nodes that are not used in the formula are used for addition in the end. Error:')
                raise NodeError(self, f'{err} {e}') from e

        if unused_factors:
            partial_ids = {
                node.id for node in unused_factors if any(PARTIAL_FACTOR_TAG in tags for tags in self._tags_towards(node))
            }
            multiplied = self.multiply_nodes_pl(df, unused_factors, partial_ids=partial_ids)
            # `multiply_nodes_pl` returns None only for an empty node list, which this is not.
            assert multiplied is not None
            df = multiplied

        # Implicit impute: inputs tagged impute replace/fill values in the result, applied last
        impute_nodes = self.get_input_nodes(tag='impute')
        if impute_nodes:
            df = self.impute_nodes_pl(df, impute_nodes)
        return df


@dataclass
class DimensionAnalysis:
    dims: set[str] | None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class UnitAnalysis:
    unit: Unit | None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class FormulaSpec:
    expression: str
    display_expression: str
    terms: list[dict[str, Any]]


_IDENTIFIER_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')


def make_identifier(name: str) -> str:
    if _IDENTIFIER_RE.match(name):
        return name
    normalized = re.sub(r'[^A-Za-z0-9_]', '_', name)
    if not normalized:
        return '_term'
    if normalized[0].isdigit():
        return f'_{normalized}'
    return normalized


def collect_term_names(terms: Iterable[dict[str, Any]]) -> set[str]:
    names: set[str] = set()
    for term in terms:
        for field_name in ('label', 'key'):
            val = term.get(field_name)
            if isinstance(val, str) and val:
                names.add(val)
        for var_name in term.get('var_names', []) or []:
            if isinstance(var_name, str) and var_name:
                names.add(var_name)
    return names


def normalize_formula_identifiers(formula: str, term_names: Iterable[str]) -> str:
    updated = formula
    for name in sorted(set(term_names), key=len, reverse=True):
        safe = make_identifier(name)
        if safe == name:
            continue
        updated = updated.replace(name, safe)
    return updated


def build_name_unit_map(
    terms: Iterable[dict[str, Any]],
) -> dict[str, Unit | None]:
    name_units: dict[str, Unit | None] = {}
    for term in terms:
        unit_val = term.get('unit')
        unit: Unit | None
        if isinstance(unit_val, Unit):
            unit = unit_val
        elif isinstance(unit_val, str) and unit_val:
            unit = unit_registry.parse_units(unit_val)
        elif term.get('kind') == 'constant':
            unit = unit_registry.parse_units('dimensionless')
        else:
            unit = None
        names: list[str] = []
        for field_name in ('label', 'key'):
            val = term.get(field_name)
            if isinstance(val, str) and val:
                names.append(val)
        names.extend([var_name for var_name in term.get('var_names', []) or [] if isinstance(var_name, str) and var_name])
        for name in dict.fromkeys(names):
            for candidate in {name, make_identifier(name)}:
                if candidate not in name_units:
                    name_units[candidate] = unit
    return name_units


UnitOverride = Unit | str | Callable[[Unit | None], Unit | None]


def _is_bare_zero(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and not isinstance(node.value, bool) and node.value == 0


def _zero_is_absolute(unit: Unit) -> bool:
    """Whether 0 in this unit is 0 in every unit of its kind; false for offset units such as degC."""
    return unit_registry.Quantity(0, unit).to_base_units().m == 0


def analyze_formula_units(  # noqa: C901, PLR0915
    formula: str,
    name_units: dict[str, Unit | None],
    passthrough_functions: set[str] | None = None,
    unit_overrides: dict[str, UnitOverride] | None = None,
) -> UnitAnalysis:
    try:
        tree = ast.parse(formula, '<string>', mode='eval')
    except SyntaxError as exc:
        return UnitAnalysis(
            unit=None,
            errors=[f'Formula parse error: {exc}'],
        )

    analysis = UnitAnalysis(unit=None)
    passthrough = passthrough_functions or set()
    overrides = unit_overrides or {}
    dimensionless = unit_registry.parse_units('dimensionless')

    def _merge_compatible(op: str, left: Unit | None, right: Unit | None) -> Unit | None:
        if left is None or right is None:
            analysis.warnings.append(f"Unknown unit for '{op}'.")
            return left or right
        if left.dimensionality != right.dimensionality:
            analysis.errors.append(f"Unit mismatch for '{op}': {left} vs {right}")
            return left
        return left

    def _eval(node: ast.AST) -> Unit | None:  # noqa: C901, PLR0911, PLR0912, PLR0915
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            return dimensionless
        if isinstance(node, ast.Name):
            name = node.id
            if name not in name_units:
                analysis.errors.append(f"Unknown formula term '{name}'.")
                return None
            unit = name_units[name]
            if unit is None:
                analysis.warnings.append(f"Missing unit for term '{name}'.")
            return unit
        if isinstance(node, ast.UnaryOp):
            return _eval(node.operand)
        if isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, (ast.Add, ast.Sub)):
                return _merge_compatible('+', left, right)
            if isinstance(node.op, ast.Mult):
                if left is None or right is None:
                    analysis.warnings.append("Unknown unit for '*'.")
                    return left or right
                return cast('Unit', left * right)
            if isinstance(node.op, ast.Div):
                if left is None or right is None:
                    analysis.warnings.append("Unknown unit for '/'.")
                    return left or right
                return cast('Unit', left / right)
            if isinstance(node.op, ast.Pow):
                if not isinstance(node.right, ast.Constant):
                    analysis.warnings.append('Power exponent is not a constant.')
                    return left
                if left is None:
                    analysis.warnings.append("Unknown unit for '**'.")
                    return None
                exponent = node.right.value
                if not isinstance(exponent, (int, float)):
                    analysis.warnings.append('Power exponent is not numeric.')
                    return left
                return cast('Unit', left**exponent)
            analysis.warnings.append(f'Unsupported binary operator: {type(node.op).__name__}')
            return left or right
        if isinstance(node, ast.Compare):
            left = _eval(node.left)
            for comp in node.comparators:
                right = _eval(comp)
                # The runtime's rule (_compare_pdf_quantity): a bare 0 compares with any unit whose
                # zero is absolute, so `factor >= 0` is not a unit mismatch.
                if not (_is_bare_zero(comp) and left is not None and _zero_is_absolute(left)):
                    _merge_compatible('compare', left, right)
                left = right
            return dimensionless
        if isinstance(node, ast.Call):
            func = node.func
            if not isinstance(func, ast.Name):
                analysis.warnings.append('Unsupported callable in formula.')
                return None
            func_name = func.id
            if not node.args:
                analysis.warnings.append(f"Function '{func_name}' has no arguments.")
                return None
            first = _eval(node.args[0])
            if func_name in overrides:
                override_unit = overrides[func_name]
                if callable(override_unit):
                    return override_unit(first)
                if isinstance(override_unit, str):
                    return unit_registry.parse_units(override_unit)
                return override_unit
            if func_name in ('sum_dim', 'sum_into_cat', 'mean_dim', 'min_dim', 'max_dim'):
                return first
            if func_name == 'constant_frame':
                if len(node.args) == 2:
                    unit_arg = node.args[1]
                    if isinstance(unit_arg, ast.Constant) and isinstance(unit_arg.value, str):
                        try:
                            return unit_registry.parse_units(unit_arg.value)
                        except UndefinedUnitError:
                            analysis.errors.append(f"Unknown unit '{unit_arg.value}' in constant_frame().")
                            return first
                    analysis.errors.append("constant_frame() needs a quoted unit such as 'kt/a' as its second argument.")
                return first
            if func_name == 'coalesce_df':
                unit = first
                for arg in node.args[1:]:
                    unit = _merge_compatible('coalesce_df', unit, _eval(arg))
                return unit
            if func_name == 'prefer_by_year':
                if len(node.args) not in (2, 3):
                    analysis.warnings.append('prefer_by_year(preferred, fallback[, coverage]) takes two or three arguments.')
                    return first
                # The third argument is a frame of availability flags, so it carries no unit of
                # its own and must not be merged into the result's.
                return _merge_compatible('prefer_by_year', first, _eval(node.args[1]))
            if func_name in ('max', 'min', 'and', 'or', 'remove_subset'):
                if len(node.args) != 2:
                    analysis.warnings.append(f'{func_name}(a, b) requires two arguments.')
                else:
                    second = _eval(node.args[1])
                    return _merge_compatible(func_name, first, second)
                return first
            if func_name == 'geometric_inverse':
                if first is None:
                    analysis.warnings.append("Unknown unit for 'geometric_inverse'.")
                    return None
                return cast('Unit', dimensionless / first)
            if func_name == 'complement':
                if first is not None and first.dimensionality != dimensionless.dimensionality:
                    analysis.errors.append("Function 'complement' requires dimensionless units.")
                return dimensionless
            if func_name in QUALIFIER_FUNCTIONS or func_name in (*FormulaNode._CHP_HEAT_SHARE_FUNCTIONS, 'conforms_to_bisko'):
                return dimensionless
            if func_name in _PASSTHROUGH_FUNCTIONS or func_name in passthrough:
                return first
            analysis.warnings.append(f"Unknown function '{func_name}' in formula.")
            return first
        analysis.warnings.append(f'Unsupported AST node: {type(node).__name__}')
        return None

    analysis.unit = _eval(tree)
    return analysis


def analyze_formula_dimensions(  # noqa: C901, PLR0915
    formula: str,
    name_dimensions: dict[str, set[str]],
    passthrough_functions: set[str] | None = None,
) -> DimensionAnalysis:
    try:
        tree = ast.parse(formula, '<string>', mode='eval')
    except SyntaxError as exc:
        return DimensionAnalysis(
            dims=None,
            errors=[f'Formula parse error: {exc}'],
        )

    analysis = DimensionAnalysis(dims=None)
    passthrough = passthrough_functions or set()

    def _merge_union(left: set[str] | None, right: set[str] | None) -> set[str] | None:
        if left is None and right is None:
            return None
        if left is None:
            return set(right or set())
        if right is None:
            return set(left)
        return set(left) | set(right)

    def _require_same(op: str, left: set[str] | None, right: set[str] | None) -> set[str] | None:
        if left is None or right is None:
            return left if left is not None else right
        if left != right:
            analysis.errors.append(f"Dimension mismatch for '{op}': {sorted(left)} vs {sorted(right)}")
            return _merge_union(left, right)
        return left

    def _eval(node: ast.AST) -> set[str] | None:  # noqa: C901, PLR0911, PLR0912, PLR0915
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            return set()
        if isinstance(node, ast.Name):
            name = node.id
            if name not in name_dimensions:
                analysis.errors.append(f"Unknown formula term '{name}'.")
                return None
            return set(name_dimensions[name])
        if isinstance(node, ast.UnaryOp):
            return _eval(node.operand)
        if isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, (ast.Add, ast.Sub)):
                return _require_same('+', left, right)
            if isinstance(node.op, (ast.Mult, ast.Div)):
                return _merge_union(left, right)
            if isinstance(node.op, ast.Pow):
                if not isinstance(node.right, ast.Constant):
                    analysis.warnings.append('Power exponent is not a constant.')
                return left
            analysis.warnings.append(f'Unsupported binary operator: {type(node.op).__name__}')
            return _merge_union(left, right)
        if isinstance(node, ast.Compare):
            left = _eval(node.left)
            for comp in node.comparators:
                right = _eval(comp)
                left = _require_same('compare', left, right)
            return left
        if isinstance(node, ast.Call):
            func = node.func
            if not isinstance(func, ast.Name):
                analysis.warnings.append('Unsupported callable in formula.')
                return None
            func_name = func.id
            if not node.args:
                analysis.warnings.append(f"Function '{func_name}' has no arguments.")
                return None
            first = _eval(node.args[0])
            if func_name == 'sum_dim' and len(node.args) == 1:
                return set()
            if func_name in ('sum_dim', 'mean_dim', 'min_dim', 'max_dim'):
                if len(node.args) != 2:
                    analysis.errors.append(f'{func_name} requires exactly two arguments.')
                    return first
                dim_arg = node.args[1]
                if isinstance(dim_arg, ast.Name):
                    dim = dim_arg.id
                    if first is None:
                        return None
                    return set(d for d in first if d != dim)
                analysis.errors.append(f'{func_name} expects a dimension name as second argument.')
                return first
            if func_name in ('valid_inputs', 'constant_frame', 'conforms_to_bisko'):
                return set()
            if func_name in FormulaNode._CHP_HEAT_SHARE_FUNCTIONS:
                return first
            if func_name == 'sum_into_cat':
                return first
            if func_name == 'coalesce_df':
                dims = first
                for arg in node.args[1:]:
                    dims = _require_same('coalesce_df', dims, _eval(arg))
                return dims
            if func_name == 'prefer_by_year':
                if len(node.args) not in (2, 3):
                    analysis.warnings.append('prefer_by_year(preferred, fallback[, coverage]) takes two or three arguments.')
                    return first
                return _require_same('prefer_by_year', first, _eval(node.args[1]))
            if func_name in ('max', 'min', 'and', 'or', 'remove_subset'):
                if len(node.args) != 2:
                    analysis.warnings.append(f'{func_name}(a, b) requires two arguments.')
                else:
                    return _require_same(func_name, first, _eval(node.args[1]))
                return first
            if func_name in _PASSTHROUGH_FUNCTIONS or func_name in passthrough:
                return first
            analysis.warnings.append(f"Unknown function '{func_name}' in formula.")
            return first
        analysis.warnings.append(f'Unsupported AST node: {type(node).__name__}')
        return None

    analysis.dims = _eval(tree)
    return analysis


def build_name_dimension_map(
    terms: Iterable[dict[str, Any]],
) -> tuple[dict[str, set[str]], list[str]]:
    name_dimensions: dict[str, set[str]] = {}
    conflicts: list[str] = []
    for term in terms:
        kind = term.get('kind')
        dims = set(term.get('output_dimensions') or []) if kind != 'constant' else set()
        names: list[str] = []
        for field_name in ('label', 'key'):
            val = term.get(field_name)
            if isinstance(val, str) and val:
                names.append(val)
        names.extend([var_name for var_name in term.get('var_names', []) or [] if isinstance(var_name, str) and var_name])
        for name in dict.fromkeys(names):
            for candidate in {name, make_identifier(name)}:
                if candidate in name_dimensions and name_dimensions[candidate] != dims:
                    conflicts.append(candidate)
                    continue
                name_dimensions[candidate] = dims
    return name_dimensions, conflicts
