"""
Every sample at once: option C of the plan (§5), in its hybrid form.

Values that differ between samples travel as sample vectors (`nodes.uncertainty.sample_frames`),
so a node that can compute with them (`Node.vectorised`) runs once for all samples. A node or
dataset pipeline that cannot is computed once per sample, reading only that sample
(`Context.sample_slice`), and its results are stacked. The result is the same as the
reference loop's (`nodes.uncertainty.reference`) sample by sample; how much faster it is
depends on how many of the uncertain nodes are vectorised.
"""

from contextlib import AbstractContextManager, contextmanager
from typing import TYPE_CHECKING

from common.cache import CacheKind

from .sampling import AllSamples, SampleDesign

if TYPE_CHECKING:
    from collections.abc import Iterator

    from common import polars as ppl
    from nodes.actions.action import ActionNode
    from nodes.context import Context
    from nodes.node import Node


@contextmanager
def computing_all_samples(context: Context, design: SampleDesign | None = None) -> Iterator[SampleDesign]:
    """
    Compute every sample of ``design`` at once within the block, by default the instance's (`Context.sample_design`).

    Outputs computed in the block hold a sample vector wherever a value differs between
    samples, and a plain value elsewhere. As in the reference loop, only the run cache is
    used, and the active sample and the allowed cache kinds are restored afterwards.
    """
    design = design or context.sample_design
    if design is None:
        raise ValueError(f'Instance {context.instance.id} has no sample design (sample_size is 0) and none was given')
    previous_sample = context.active_sample
    previous_kinds = set(context.cache.allowed_kinds)
    context.cache.set_allowed_cache_kinds({CacheKind.RUN})
    # Inside a run already, as in a request, only the cache run is nested: the samples' frames
    # go with it, and the request's own run cache is back afterwards.
    run: AbstractContextManager[object] = context.run() if context.perf_run is None else context.cache
    try:
        with run:
            context.set_active_sample(AllSamples(design=design))
            yield design
    finally:
        context.set_active_sample(previous_sample)
        context.cache.set_allowed_cache_kinds(previous_kinds)


def run_all_samples(context: Context, node: Node, design: SampleDesign | None = None) -> ppl.PathsDataFrame:
    """Compute the output of ``node`` for every sample at once; see `computing_all_samples`."""
    with computing_all_samples(context, design):
        return node.get_output_pl()


def run_all_action_impact(
    context: Context, action: ActionNode, target: Node, design: SampleDesign | None = None
) -> ppl.PathsDataFrame:
    """
    Compute the impact of ``action`` on ``target`` for every sample at once (`ActionNode.compute_impact`).

    Both sides of the difference use the same samples, so the impact's spread is that of the
    action's effect alone, without sampling noise from comparing different draws.
    """
    with computing_all_samples(context, design):
        return action.compute_impact(target)
