"""
The outer loop over samples: option B of the plan (§5), kept as the reference implementation.

It runs the model once per sample and stacks the outputs with a ``sample`` column. In each
sample, every dataset cell with a distribution or a shared variable has that sample's value
(`Context.active_sample`), and so has every number parameter that refers to a variable or is
given a distribution. It is slow, because the per-node overhead of an uncertain node is paid N
times, but it needs no change to any node and is obviously right. A fast route (option C) is
correct when it gives the same samples of every node output as this loop, for the same design.

All samples are computed in one run with only the run cache, so a node with no uncertain
input is computed once and serves every sample, and the N variants of the uncertain nodes
fill neither the local nor the external cache. They do stay in the run cache until the loop
ends, which bounds N by memory.
"""

from typing import TYPE_CHECKING

import polars as pl

from common import polars as ppl
from common.cache import CacheKind
from nodes.constants import SAMPLE_COLUMN
from params.param import NumberParameter

from .parameters import parameter_factors, sample_parameter_values
from .sampling import ActiveSample, SampleDesign, UncertainVariable, sample_all

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from contextlib import AbstractContextManager

    from nodes.actions.action import ActionNode
    from nodes.context import Context
    from nodes.node import Node


def run_samples(
    context: Context,
    node: Node,
    design: SampleDesign | None = None,
    parameters: Mapping[str, UncertainVariable] | None = None,
) -> ppl.PathsDataFrame:
    """
    Compute ``node`` once per sample of ``design``, by default the instance's (`Context.sample_design`).

    Every number parameter that refers to an uncertain variable (`NumberParameter.uncertainty`)
    is multiplied by the variable's factor in each sample. ``parameters`` additionally maps
    global number parameter ids to distributions of their own, whose samples are the values, in
    the parameter's own unit. The result is the node's output for every sample, with an integer
    ``sample`` column (`SAMPLE_COLUMN`) added to the primary keys. The active sample, the
    parameters and the allowed cache kinds are restored afterwards.
    """
    return run_samples_of(context, node.get_output_pl, design, parameters)


def run_action_impact_samples(
    context: Context, action: ActionNode, target: Node, design: SampleDesign | None = None
) -> ppl.PathsDataFrame:
    """Compute the impact of ``action`` on ``target`` once per sample (`ActionNode.compute_impact`); see `run_samples`."""
    return run_samples_of(context, lambda: action.compute_impact(target), design)


def run_samples_of(
    context: Context,
    compute: Callable[[], ppl.PathsDataFrame],
    design: SampleDesign | None = None,
    parameters: Mapping[str, UncertainVariable] | None = None,
) -> ppl.PathsDataFrame:
    """Return what ``compute`` gives in each sample, stacked with a ``sample`` column; see `run_samples`."""
    design = design or context.sample_design
    if design is None:
        raise ValueError(f'Instance {context.instance.id} has no sample design (sample_size is 0) and none was given')
    parameters = parameters or {}
    params: dict[str, NumberParameter] = {}
    for param_id in parameters:
        param = context.get_parameter(param_id)
        if not isinstance(param, NumberParameter):
            raise TypeError('Only number parameters can be uncertain, not %s' % param_id)
        params[param_id] = param
    samples = sample_all(parameters.values(), design)
    shared = [param for param in context.uncertain_parameters() if param.global_id not in params]
    factors = parameter_factors(context, shared, design)

    previous_values = {param_id: param.value for param_id, param in params.items()}
    previous_sample = context.active_sample
    previous_kinds = set(context.cache.allowed_kinds)
    context.cache.set_allowed_cache_kinds({CacheKind.RUN})
    frames: list[ppl.PathsDataFrame] = []
    # As in `vectorised.computing_all_samples`: inside a run already, only the cache run is nested.
    run: AbstractContextManager[object] = context.run() if context.perf_run is None else context.cache
    try:
        with run:
            for i in range(design.size):
                for param_id, param in params.items():
                    param.set(float(samples[parameters[param_id].id][i]))
                context.set_active_sample(ActiveSample(design=design, index=i))
                with sample_parameter_values(shared, factors, i, notify=True):
                    df = compute()
                frames.append(df.with_columns(pl.lit(i, dtype=pl.Int64).alias(SAMPLE_COLUMN)))
    finally:
        context.set_active_sample(previous_sample)
        context.cache.set_allowed_cache_kinds(previous_kinds)
        for param_id, param in params.items():
            param.restore_value(previous_values[param_id])

    meta = frames[0].get_meta()
    meta.primary_keys = [*meta.primary_keys, SAMPLE_COLUMN]
    return ppl.to_ppdf(pl.concat([pl.DataFrame(df) for df in frames], how='vertical'), meta=meta)
