"""
Number parameters that refer to a shared uncertain variable (`NumberParameter.uncertainty`).

Such a parameter's value stays its expectation; in sample *i* it is multiplied by the variable's
factor *i* (`variables.factor_samples`). Nodes read a parameter as one number, so:

- **The reference loop** (`reference.run_samples`) sets each such parameter to its sample's
  value before computing the sample, and notifies its readers, as any parameter change does.
- **Every sample at once** (`vectorised`): a node that reads such a parameter is computed once
  per sample, like a node that cannot take sample vectors (`Node._compute_validated`), with the
  parameter set to that sample's value while it computes (`sample_parameter_values`). Its output
  is then a sample vector like any other, so the nodes downstream are vectorised as before. The
  parameter's hash names the sample mode, not the value of the sample being computed, so that a
  hash worked out inside the loop is the hash of the all-samples output.

Which nodes read a parameter is known from its subscriptions, as for a change notification; a
node class that reads a global parameter it does not declare in ``global_parameters`` would not
be found. The variable's draws are the same as those of every data point referring to it, and
the same in every scenario.
"""

from contextlib import contextmanager
from typing import TYPE_CHECKING

from .variables import factor_samples, resolve

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

    from nodes.context import Context
    from nodes.node import Node
    from params.param import NumberParameter

    from .distributions import Samples
    from .sampling import SampleDesign


def parameter_factors(context: Context, params: Sequence[NumberParameter], design: SampleDesign) -> dict[str, Samples]:
    """Return each parameter's factor per sample, by its global id."""
    factors: dict[str, Samples] = {}
    for param in params:
        assert param.uncertainty is not None
        variable = resolve(context.uncertain_variables, param.uncertainty, f'Parameter {param.global_id}')
        factors[param.global_id] = factor_samples(variable, design, param.uncertainty.exponent)
    return factors


def uncertain_parameters_read_by(node: Node) -> list[NumberParameter]:
    """Return the uncertain parameters ``node`` reads: its own, and the global ones it subscribes to."""
    return [param for param in node.context.uncertain_parameters() if param.is_read_by(node)]


@contextmanager
def sample_parameter_values(
    params: Sequence[NumberParameter], factors: dict[str, Samples], index: int, *, notify: bool
) -> Generator[None]:
    """
    Set each parameter to its value in sample ``index`` within the block, and back afterwards.

    With ``notify`` the change is announced as a parameter change is (the reference loop, where
    the hash follows the value). Without it, the parameter's hash is fixed first and left alone,
    so that it keeps naming the all-samples run while one node computes one sample.
    """
    previous = {param.global_id: param.value for param in params}
    try:
        for param in params:
            base = previous[param.global_id]
            if base is None:
                continue
            value = float(base * factors[param.global_id][index])
            if notify:
                param.restore_value(value)
            else:
                param.calculate_hash()
                param.value = value
        yield
    finally:
        for param in params:
            if notify:
                param.restore_value(previous[param.global_id])
            else:
                param.value = previous[param.global_id]
