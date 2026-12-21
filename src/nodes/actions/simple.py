from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, cast

from django.utils.translation import gettext_lazy as _

import numpy as np
import polars as pl

from common import polars as ppl
from nodes.constants import FORECAST_COLUMN, VALUE_COLUMN, YEAR_COLUMN
from nodes.constraints.port_roles import PortRoleInferenceResult
from nodes.defs.binding_def import DatasetBindingDef
from nodes.defs.port_def import InputPort, InputPortDeclaration, InputPortDef
from nodes.exceptions import NodeError
from nodes.generic import GenericNode
from nodes.gpc import DatasetNode
from nodes.simple import SimpleNode
from params import BoolParameter, NumberParameter, StringParameter

from .action import ActionNode

if TYPE_CHECKING:
    from collections.abc import Sequence

    from common.polars import PathsDataFrame
    from nodes.instance_graph import NodeMeta
    from params.base import Parameter


class GenericAction(GenericNode, ActionNode):
    allowed_parameters = [
        *GenericNode.allowed_parameters,
        *ActionNode.allowed_parameters,
    ]

    no_effect_value = 0.0

    vectorised = True
    """`GenericNode` decides for each operation; the disabled action's constant is the same in every sample."""

    def compute_effect(self) -> PathsDataFrame:
        df = super().compute()
        if not self.is_enabled():
            df = df.with_columns(pl.lit(self.no_effect_value).alias(VALUE_COLUMN))
        return df

    def compute(self) -> PathsDataFrame:
        return self.compute_effect()


class SCurveAction(GenericAction):
    """
    S-curve action using two parameters (max_impact, max_year) from a dataset.

    Computes a non-linear sigmoid effect: y = A / (1 + exp(-k * (x - x0)))

    The dataset must contain a 'parameter' dimension column with values
    'max_impact' (= A, the maximum value) and 'max_year' (the year at which
    98% of the impact has occurred).  All other dimension columns are matched
    against the single input node's primary keys to identify which combo of
    dimensions to apply each S-curve to.

    Requires exactly one input node supplying historical background data and
    exactly one input dataset supplying the S-curve parameters.
    """

    explanation = _(
        'S-curve action. Computes a non-linear effect from max_impact and max_year '
        + 'parameters in the dataset. Requires one input node for historical background '
        + 'data and one input dataset with max_impact / max_year rows.'
    )
    allowed_parameters = [*GenericAction.allowed_parameters]

    # The s-curve is emitted net of the baseline value it starts from.
    output_is_baseline_delta: ClassVar[bool] = True

    no_effect_value = 0.0
    input_port = InputPort.one('input', label=_('Historical input'))
    parameters_port = InputPort.one('parameters', label=_('S-curve parameters'))
    input_port_declarations: ClassVar[tuple[InputPortDeclaration, ...]] = (input_port, parameters_port)
    legacy_input_port_roles_by_tag = {'parameters': 'parameters'}

    @classmethod
    def infer_legacy_port_roles(cls, meta: NodeMeta, candidates: Sequence[InputPortDef]) -> PortRoleInferenceResult:
        result = PortRoleInferenceResult()
        for port in candidates:
            bindings = meta.bindings_for_port(port.id)
            tags = {tag for binding in bindings for tag in binding.tags}
            if 'parameters' in tags or any(isinstance(binding, DatasetBindingDef) for binding in bindings):
                reason = "binding tag 'parameters'" if 'parameters' in tags else 'a legacy dataset binding'
                result.classify(port, 'parameters', reason)
            else:
                result.classify(port, 'input', 'a legacy historical edge binding')
        return result

    def _newton_raphson_estimator(
        self,
        y1: float,
        y2: float,
        x1: float,
        x2: float,
        a: float,
        max_iter: int = 100,
        tol: float = 1e-6,
    ) -> tuple[float, float]:
        """Fit S-curve slope k and midpoint x0 from two (x, y) observations."""
        z1 = np.log(y1 / (a - y1))
        z2 = np.log(y2 / (a - y2))

        k: float = 0.1
        x0: float = (x1 + x2) / 2

        for _iter in range(max_iter):
            f = np.array([k * (x1 - x0) - z1, k * (x2 - x0) - z2])
            j = np.array([[x1 - x0, -k], [x2 - x0, -k]])

            det = np.linalg.det(j)
            if np.abs(det) < 1e-10:
                raise ValueError('Jacobian is singular; adjust initial guesses.')

            delta = np.linalg.solve(j, -f)
            k_new = float(k + delta[0])
            x0_new = float(x0 + delta[1])

            if np.abs(k_new - k) < tol and np.abs(x0_new - x0) < tol:
                return k_new, x0_new

            k, x0 = k_new, x0_new

        return k, x0

    def _apply_scurve_parameters(
        self,
        df: ppl.PathsDataFrame,
        params: ppl.PathsDataFrame,
    ) -> ppl.PathsDataFrame:
        """Fit S-curve (slope, x0, ymax) per dimension combination and attach to df."""
        index_columns = [col for col in params.primary_keys if col in df.primary_keys and col != YEAR_COLUMN]
        if not index_columns:
            raise NodeError(
                self,
                'SCurveAction requires at least one shared primary key'
                + '(other than Year) between the input node and the parameter dataset.',
            )

        out = df.with_columns([
            pl.lit(None).cast(pl.Float64).alias('slope'),
            pl.lit(None).cast(pl.Float64).alias('x0'),
            pl.lit(None).cast(pl.Float64).alias('ymax'),
        ])
        indices = params.select(index_columns).unique()

        for row in indices.rows():
            filter_dict = {col: row[indices.columns.index(col)] for col in index_columns}

            filtered_df = df
            filtered_param = params
            for col, value in filter_dict.items():
                filtered_df = filtered_df.filter(pl.col(col) == value)
                filtered_param = filtered_param.filter(pl.col(col) == value)

            if len(filtered_df) == 0:
                continue

            x2 = filtered_param.filter(pl.col('parameter') == 'max_year').get_column(VALUE_COLUMN).item()
            filtered_param = filtered_param.ensure_unit(VALUE_COLUMN, df.get_unit(VALUE_COLUMN))
            a = filtered_param.filter(pl.col('parameter') == 'max_impact').get_column(VALUE_COLUMN).item()

            dfnow = filtered_df.filter(~pl.col(FORECAST_COLUMN))
            x1 = float(dfnow.select(YEAR_COLUMN).max().item())
            y1 = float(filtered_df.filter(pl.col(YEAR_COLUMN) == int(x1)).get_column(VALUE_COLUMN).item())
            a = float(a)
            x2 = float(x2)

            if y1 < a:
                y1 = min(max(y1 / a, 0.02), 0.98) * a
                y2 = 0.98 * a
                slope, x0 = self._newton_raphson_estimator(y1, y2, x1, x2, a)
            elif y1 == a:
                slope, x0 = 100.0, 100.0
            else:
                anew = y1
                y2new = min(max(a / anew, 0.02), 0.98) * anew
                y1new = 0.98 * anew
                slope, x0 = self._newton_raphson_estimator(y1new, y2new, x1, x2, anew)
                a = anew

            mask = pl.lit(True)  # noqa: FBT003
            for col, value in filter_dict.items():
                mask = mask & (pl.col(col) == value)
            out = out.with_columns(pl.when(mask).then(slope).otherwise(pl.col('slope')).alias('slope'))
            out = out.with_columns(pl.when(mask).then(x0).otherwise(pl.col('x0')).alias('x0'))
            out = out.with_columns(pl.when(mask).then(a).otherwise(pl.col('ymax')).alias('ymax'))

        return out

    def compute_effect(self) -> ppl.PathsDataFrame:
        df = self.require_input(self.input_port)
        df = df.ensure_unit(VALUE_COLUMN, 'dimensionless')

        params = self.require_input(self.parameters_port)
        # GenericDataset extends the data across all model years; collapse params to
        # a single representative year so .item() works in _apply_scurve_parameters.
        target_year = self.context.instance.target_year
        if YEAR_COLUMN in params.primary_keys:
            params_at_target = params.filter(pl.col(YEAR_COLUMN) == target_year)
            if len(params_at_target) > 0:
                params = params_at_target

        df = self._apply_scurve_parameters(df, params)

        df = df.with_columns(
            (pl.col('ymax') / (1.0 + (-pl.col('slope') * (pl.col(YEAR_COLUMN) - pl.col('x0'))).exp())).alias('out')
        )
        df = df.set_unit('out', df.get_unit(VALUE_COLUMN))
        df = df.with_columns(pl.when(pl.col(FORECAST_COLUMN)).then(pl.col('out')).otherwise(pl.col(VALUE_COLUMN)).alias('out'))
        df = df.subtract_cols(['out', VALUE_COLUMN], VALUE_COLUMN)
        assert self.unit is not None, f'Node {self.id} must have unit defined.'
        df = df.ensure_unit(VALUE_COLUMN, self.unit)
        df = df.drop(['out', 'ymax', 'slope', 'x0'])

        if not self.is_enabled():
            df = df.with_columns(pl.lit(self.no_effect_value).alias(VALUE_COLUMN))
        return df


class ValueAction(GenericAction):
    """
    Action that outputs a user-adjustable constant (e.g. a value weight).

    Combines GenericAction with ConstantNode-like behaviour: no input datasets,
    single 'constant' parameter, output is that constant over the full timeline.
    Used for moral/value nodes where the "action" is how much we weight that value.
    """

    allowed_parameters = [
        *GenericAction.allowed_parameters,
        NumberParameter(
            local_id='constant',
            label=_('Weight'),
            description=_('How much to weight this value (0 = ignore in priorities)'),
            is_customizable=True,
        ),
    ]
    no_effect_value = 0.0
    default_color = '#9B59B6'  # Purple/violet for value nodes; override in config or via group

    def compute_effect(self) -> PathsDataFrame:
        if not self.is_enabled():
            constant = self.no_effect_value
        else:
            val = self.get_parameter_value('constant', required=False, units=True)
            if val is None:
                constant = 1.0
            else:
                constant = float(val.m) if hasattr(val, 'm') else float(val)
        assert self.unit is not None
        start_year = self.context.instance.minimum_historical_year
        end_year = self.context.instance.model_end_year
        last_historical_year = getattr(self.context.instance, 'maximum_historical_year', None) or start_year
        years = list(range(start_year, end_year + 1))
        df = pl.DataFrame({
            YEAR_COLUMN: years,
            VALUE_COLUMN: [constant] * len(years),
            FORECAST_COLUMN: [y > last_historical_year for y in years],
        })
        meta = ppl.DataFrameMeta(units={VALUE_COLUMN: self.unit}, primary_keys=[YEAR_COLUMN])
        return ppl.to_ppdf(df, meta=meta)


def join_port_frames(frames: list[ppl.PathsDataFrame]) -> ppl.PathsDataFrame:
    """
    Join the frames of an action's ports, one metric each, into one frame.

    A port lacking another port's dimension holds it empty, so that the join keys
    are the same on both sides: ports with the same dimensions share rows, and a
    port's rows never multiply with another's categories. Each edge out of the
    action drops the dimensions that are empty for its metric.
    """
    dimensions = list(dict.fromkeys(dim for df in frames for dim in df.dim_ids))
    result: ppl.PathsDataFrame | None = None
    for frame in frames:
        missing = [dim for dim in dimensions if dim not in frame.dim_ids]
        df = frame
        if missing:
            df = df.with_columns([pl.lit(None, dtype=pl.Categorical).alias(dim) for dim in missing]).add_to_index(missing)
        result = df if result is None else result.paths.join_over_index(df, how='outer', index_from='union', nulls_equal=True)
    assert result is not None
    return result


class AdditiveAction(ActionNode):
    explanation = _("""Simple action that produces an additive change to a value.""")
    vectorised = True
    no_effect_value = 0.0
    legacy_fixed_dataset_input_role = 'input'
    input_port = InputPort.repeatable('input', paired_output=True)
    input_port_declarations = (input_port,)

    @classmethod
    def infer_legacy_port_roles(
        cls,
        _meta: NodeMeta,
        candidates: Sequence[InputPortDef],
    ) -> PortRoleInferenceResult:
        result = PortRoleInferenceResult()
        for port in candidates:
            if port.paired_output_port_id is not None:
                result.classify(port, 'input', 'an input paired with an additive-action output')
            else:
                result.refuse(port, 'the port is not paired with an additive-action output')
        return result

    def compute_effect(self):
        # With several output ports, the joined frame holds each port's rows with
        # the other ports' dimensions left empty, so null categories are expected.
        is_multi_metric = len(self.output_metrics) > 1
        if is_multi_metric or self.get_parameter_value('allow_null_categories', required=False):
            self.allow_null_categories = True

        frames: list[ppl.PathsDataFrame] = []
        for input_port in self.iter_input_ports(self.input_port):
            output_port = input_port.paired_output
            if output_port is None:
                raise NodeError(self, f'Input port {input_port.id} is not paired with an output port')
            df = self.require_input_port(input_port)
            if len(df.metric_cols) != 1:
                raise NodeError(self, f'Input port {input_port.id} does not deliver exactly one metric')
            output_column = output_port.column_id or output_port.identifier
            if output_column is None:
                raise NodeError(self, f'Output port {output_port.id} has no metric column')
            input_column = df.metric_cols[0]
            if input_column != output_column:
                df = df.rename({input_column: output_column})
            m = next((metric for metric in self.output_metrics.values() if metric.column_id == output_column), None)
            if m is None:
                raise NodeError(self, f'Output port {output_port.id} does not map to a runtime output metric')
            if not self.is_enabled():
                df = df.with_columns(
                    pl.when(pl.col(m.column_id).is_null()).then(None).otherwise(self.no_effect_value).alias(m.column_id)
                )
            frames.append(df.ensure_unit(m.column_id, m.unit))

        if not frames:
            raise NodeError(self, 'No paired impact input ports are declared')
        return join_port_frames(frames)


class AdditiveAction2(AdditiveAction, SimpleNode):  # FIXME Merge with AdditiveAction
    vectorised = True
    allowed_parameters = [*AdditiveAction.allowed_parameters, *SimpleNode.allowed_parameters]

    def compute_effect(self):
        df = super().compute_effect()
        multiplier = self.get_parameter_value('multiplier', required=False, units=True)
        if multiplier is not None:
            df = df.multiply_quantity(VALUE_COLUMN, multiplier)
        return df


# FIXME Update to deal with old-fashioned multi-metric nodes such as Tampere/private_building_energy_renovation
class CumulativeAdditiveAction(ActionNode):
    explanation = _("""Additive action where the effect is cumulative and remains in the future.""")

    allowed_parameters: ClassVar[list[Parameter[Any]]] = [
        NumberParameter(local_id='target_year_ratio', min_value=0, unit_str='%'),
    ]

    def add_cumulatively(self, df):
        end_year = self.get_end_year()
        df = df.reindex(range(df.index.min(), end_year + 1))
        df[FORECAST_COLUMN] = True

        for col in df.columns:
            if col == FORECAST_COLUMN:
                continue

            val = df[col]
            if hasattr(val, 'pint'):
                val = val.pint.m
            val = val.fillna(0).cumsum()

            target_year_ratio = self.get_parameter_value('target_year_ratio', required=False)
            if target_year_ratio is not None:
                assert isinstance(target_year_ratio, (float, int))
                val *= target_year_ratio / 100

            df[col] = val
            if not self.is_enabled():
                df[col] = 0.0
            df[col] = self.ensure_output_unit(df[col])

        return df

    def compute_effect(self):
        df = self.get_input_dataset()
        return self.add_cumulatively(df)


class LinearCumulativeAdditiveAction(CumulativeAdditiveAction):
    allowed_parameters = CumulativeAdditiveAction.allowed_parameters + [
        NumberParameter(local_id='target_year_level'),
        NumberParameter(local_id='multiplier'),
    ]

    explanation = _("""Cumulative additive action where a yearly target is set and the effect is linear.
    This can be modified with these parameters:
    target_year_level is the value to be reached at the target year.
    multiplier scales the size of the impact (useful between scenarios).
    """)

    def compute_effect(self):
        df = self.get_input_dataset()
        start_year = df.index.min()
        target_year = self.get_target_year()
        df = df.reindex(range(start_year, target_year + 1))
        df[FORECAST_COLUMN] = True

        target_year_level = cast('float | None', self.get_parameter_value('target_year_level', required=False))
        if target_year_level is not None:
            if set(df.columns) != {VALUE_COLUMN, FORECAST_COLUMN}:
                raise NodeError(self, 'target_year_level parameter can only be used with single-value nodes')
            df.loc[target_year, VALUE_COLUMN] = target_year_level

        for col in df.columns:
            if col == FORECAST_COLUMN:
                continue
            dt = df.dtypes[col]
            df[col] = df[col].pint.m.interpolate(method='linear').diff().fillna(0).astype(dt)

        df = self.add_cumulatively(df)
        for col in df.columns:
            if col == FORECAST_COLUMN:
                continue
            multiplier = self.get_parameter_value('multiplier', required=False, units=True)
            if multiplier is not None:
                df[col] *= multiplier
            df[col] = self.ensure_output_unit(df[col])
        return df


class EmissionReductionAction(ActionNode):
    explanation = _("""Simple emission reduction impact""")

    no_effect_value = 0

    def compute_effect(self):
        df = self.get_input_dataset()
        df[VALUE_COLUMN] = 0 - df[VALUE_COLUMN]
        return df


class TrajectoryAction(ActionNode):
    explanation = _("""
    TrajectoryAction uses select_category() to select a category from a dimension
    and then possibly do some relative or absolute conversions.
    """)
    allowed_parameters = [
        *ActionNode.allowed_parameters,
        StringParameter(local_id='dimension'),
        StringParameter(local_id='category'),
        NumberParameter(local_id='category_number'),
        NumberParameter(local_id='baseline_year'),
        NumberParameter(local_id='baseline_year_level'),
        BoolParameter(local_id='keep_dimension'),
    ]
    input_port = InputPort.one('input', label=_('Trajectory'))
    input_port_declarations: ClassVar[tuple[InputPortDeclaration, ...]] = (input_port,)
    legacy_fixed_dataset_input_role: ClassVar[str | None] = 'input'
    legacy_untagged_dataset_input_role: ClassVar[str | None] = 'input'

    def compute_effect(self):
        df = self.require_input(self.input_port)
        dim_id = self.get_parameter_value_str('dimension', required=True)
        cat_id = self.get_parameter_value_str('category', required=False)
        cat_no = self.get_parameter_value_int('category_number', required=False)
        year = self.get_parameter_value_int('baseline_year', required=False)
        level = self.get_parameter_value('baseline_year_level', units=True, required=False)
        keep = self.get_typed_parameter_value('keep_dimension', bool, required=False)
        if not self.is_enabled():
            cat_id = 'baseline'  # FIXME Generalize this
            cat_no = None

        df = df.select_category(dim_id, cat_id, cat_no, year, level, keep)
        assert self.unit is not None
        df = df.ensure_unit(VALUE_COLUMN, self.unit)
        return df


class GpcTrajectoryAction(TrajectoryAction, DatasetNode):
    explanation = _("""
    GpcTrajectoryAction is a trajectory action that uses the DatasetNode to fetch the dataset.
    """)
    allowed_parameters = [*TrajectoryAction.allowed_parameters, *DatasetNode.allowed_parameters]
    input_port_declarations = DatasetNode.input_port_declarations
    legacy_fixed_dataset_input_role = DatasetNode.legacy_fixed_dataset_input_role
    legacy_untagged_dataset_input_role = DatasetNode.legacy_untagged_dataset_input_role

    def compute_effect(self):
        df = DatasetNode.compute(self)
        dim_id = self.get_parameter_value_str('dimension', required=True)
        cat_id = self.get_parameter_value_str('category', required=False)
        cat_no = self.get_parameter_value_int('category_number', required=False)
        year = self.get_parameter_value_int('baseline_year', required=False)
        level = self.get_parameter_value_float('baseline_year_level', units=True, required=False)
        keep = self.get_typed_parameter_value('keep_dimension', bool, required=False)
        if not self.is_enabled():
            cat_id = 'baseline'  # FIXME Generalize this
            cat_no = None

        df = df.select_category(dim_id, cat_id, cat_no, year, level, keep)
        assert self.unit is not None
        df = df.ensure_unit(VALUE_COLUMN, self.unit)
        return df


class ParameterAction(ActionNode):
    allowed_parameters = [
        *ActionNode.allowed_parameters,
        NumberParameter(local_id='from_value', description=_('Starting parameter value'), is_customizable=True),
        NumberParameter(local_id='from_year', description=_('Starting year (inclusive)'), is_customizable=True),
        NumberParameter(local_id='to_value', description=_('Ending parameter value'), is_customizable=True),
        NumberParameter(local_id='to_year', description=_('Ending year (inclusive)'), is_customizable=True),
        NumberParameter(local_id='constant', description=_('Constant to apply to parameter value'), is_customizable=False),
        NumberParameter(local_id='default_value', description=_('Default parameter value'), is_customizable=False),
        NumberParameter(
            local_id='percent_change', description=_('Annual percent change in parameter value'), is_customizable=True
        ),
        NumberParameter(
            local_id='default_change', description=_('Default annual percent change in parameter value'), is_customizable=False
        ),
    ]

    def compute_effect(self):
        fromyear = self.get_parameter_value_int('from_year', required=False)
        if fromyear is None:
            fromyear = self.context.instance.maximum_historical_year + 1  # type: ignore
        toyear = self.get_parameter_value_int('to_year', required=False)
        if toyear is None:
            toyear = self.context.instance.target_year

        df = pl.DataFrame({YEAR_COLUMN: range(fromyear, toyear + 1)})

        constant = self.get_parameter_value('constant', required=False)
        if constant is None:
            constant = 0.0

        fromvalue = self.get_parameter_value('from_value', required=False)
        if fromvalue is None:
            if self.is_enabled():
                tovalue = self.get_parameter_value('to_value', required=True) + constant  # type: ignore
            else:
                tovalue = self.get_parameter_value('default_value', required=True)

            df = df.with_columns((pl.lit(tovalue) * (pl.col(YEAR_COLUMN) - fromyear) / (toyear - fromyear)).alias(VALUE_COLUMN))

        else:
            if self.is_enabled():
                fromvalue = fromvalue + constant  # type: ignore
                rate = self.get_parameter_value('percent_change', required=False)
            else:
                fromvalue = self.get_parameter_value('default_value', required=True)
                rate = self.get_parameter_value('default_change', required=False)

            if rate is None:
                rate = 1.0
            else:
                rate = 1.0 + (rate / 100.0)  # type: ignore

            df = df.with_columns((pl.lit(fromvalue) * pl.lit(rate) ** (pl.col(YEAR_COLUMN) - fromyear)).alias(VALUE_COLUMN))

        df = df.with_columns(pl.lit(value=True).alias(FORECAST_COLUMN))
        meta = ppl.DataFrameMeta(units={VALUE_COLUMN: self.unit}, primary_keys=[YEAR_COLUMN])  # type: ignore
        df = ppl.to_ppdf(df, meta=meta)

        return df
