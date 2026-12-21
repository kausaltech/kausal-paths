"""
Every sample at once: option C of the plan (§5), in its hybrid form.

Values that differ between samples travel as sample vectors (`nodes.uncertainty.sample_frames`),
so a node that can compute with them (`Node.vectorised`) runs once for all samples. A node or
dataset pipeline that cannot is computed once per sample, reading only that sample
(`Context.sample_slice`), and its results are stacked. The result is the same as the
reference loop's (`nodes.uncertainty.reference`) sample by sample; how much faster it is
depends on how many of the uncertain nodes are vectorised.
"""

from typing import TYPE_CHECKING

from common.cache import CacheKind

from .sampling import AllSamples, SampleDesign

if TYPE_CHECKING:
    from common import polars as ppl
    from nodes.context import Context
    from nodes.node import Node


def run_all_samples(context: Context, node: Node, design: SampleDesign | None = None) -> ppl.PathsDataFrame:
    """
    Compute ``node`` for every sample of ``design`` at once, by default the instance's (`Context.sample_design`).

    The output holds a sample vector wherever a value differs between samples, and a plain
    value elsewhere. As in the reference loop, only the run cache is used, and the active
    sample and the allowed cache kinds are restored afterwards.
    """
    design = design or context.sample_design
    if design is None:
        raise ValueError(f'Instance {context.instance.id} has no sample design (sample_size is 0) and none was given')
    previous_sample = context.active_sample
    previous_kinds = set(context.cache.allowed_kinds)
    context.cache.set_allowed_cache_kinds({CacheKind.RUN})
    try:
        with context.run():
            context.set_active_sample(AllSamples(design=design))
            return node.get_output_pl()
    finally:
        context.set_active_sample(previous_sample)
        context.cache.set_allowed_cache_kinds(previous_kinds)
