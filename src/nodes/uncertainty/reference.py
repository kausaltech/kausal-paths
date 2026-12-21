"""
The outer loop over samples: option B of the plan (§5), kept as the reference implementation.

It runs the whole model once per sample, with each uncertain global parameter set to that
sample's value, and stacks the outputs with an iteration column. It is slow, because the
per-node overhead is paid N times, but it needs no change to any node and is obviously right.
A fast route (option C) is correct when it gives the same samples of every node output as this
loop, for the same design.

Only global number parameters are varied here. Uncertain dataset cells need a way to hand a
dataset the sample of the current iteration, which the runtime does not yet have.
"""

from typing import TYPE_CHECKING

import polars as pl

from common import polars as ppl
from common.cache import CacheKind
from nodes.constants import UNCERTAINTY_COLUMN
from params.param import NumberParameter

from .sampling import SampleDesign, UncertainVariable, sample_all

if TYPE_CHECKING:
    from collections.abc import Mapping

    from nodes.context import Context
    from nodes.node import Node


def run_parameter_samples(
    context: Context, node: Node, variables: Mapping[str, UncertainVariable], design: SampleDesign
) -> ppl.PathsDataFrame:
    """
    Compute ``node`` once per sample, with the global parameters named by ``variables`` set to the sample's values.

    ``variables`` maps a global parameter id to its distribution. The result is the node's
    output for every sample, with an integer ``iteration`` column added to the primary keys.
    Within the loop only the run cache is used, so the N parameter combinations do not fill the
    local or external cache; the parameters are restored afterwards.
    """
    params: dict[str, NumberParameter] = {}
    for param_id in variables:
        param = context.get_parameter(param_id)
        if not isinstance(param, NumberParameter):
            raise TypeError('Only number parameters can be uncertain, not %s' % param_id)
        params[param_id] = param
    samples = sample_all(variables.values(), design)

    previous_values = {param_id: param.value for param_id, param in params.items()}
    previous_kinds = set(context.cache.allowed_kinds)
    context.cache.set_allowed_cache_kinds({CacheKind.RUN})
    frames: list[ppl.PathsDataFrame] = []
    try:
        for i in range(design.size):
            for param_id, param in params.items():
                # A sample is in the parameter's own unit.
                param.set(float(samples[variables[param_id].id][i]))
            with context.run():
                df = node.get_output_pl()
            frames.append(df.with_columns(pl.lit(i, dtype=pl.Int64).alias(UNCERTAINTY_COLUMN)))
    finally:
        context.cache.set_allowed_cache_kinds(previous_kinds)
        for param_id, param in params.items():
            param.restore_value(previous_values[param_id])

    meta = frames[0].get_meta()
    meta.primary_keys = [*meta.primary_keys, UNCERTAINTY_COLUMN]
    return ppl.to_ppdf(pl.concat([pl.DataFrame(df) for df in frames], how='vertical'), meta=meta)
