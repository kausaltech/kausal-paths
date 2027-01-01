"""
Samples drawn by variable.

Three properties the plan asks for (§7), and how this module gives them:

- **Correlation by variable.** A quantity used in several places is one ``UncertainVariable``,
  and every use reads the same array of samples. Independent draws per cell would understate
  the variance of anything that reuses the quantity.
- **Common random numbers.** A variable's samples depend only on its id and the design's seed,
  never on the scenario, the node or which other variables exist. Two scenarios therefore see
  the same sample in each iteration, and an action's impact (their difference) is not swamped
  by sampling noise.
- **Fewer samples.** The default design is a Latin hypercube: each variable's N uniforms fall
  one into each of N equal strata, in an order permuted independently per variable. For smooth
  models this reaches a given accuracy with far fewer samples than plain random draws.

Sobol sequences are left out on purpose: a Sobol point assigns dimensions to variables jointly,
so adding one variable would change the samples of the others, which breaks the second
property.
"""

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict

import numpy as np

from .distributions import Distribution, Samples, parse_distribution

if TYPE_CHECKING:
    from collections.abc import Iterable

type SampleMethod = Literal['random', 'lhs']


@dataclass(frozen=True)
class SampleDesign:
    size: int
    method: SampleMethod = 'lhs'
    seed: int = 0

    def __post_init__(self) -> None:
        if self.size < 1:
            raise ValueError('A sample design needs at least one sample')


@dataclass(frozen=True)
class ActiveSample:
    """The sample a Monte Carlo run is computing: index ``index`` of ``design``."""

    design: SampleDesign
    index: int

    def __post_init__(self) -> None:
        if not 0 <= self.index < self.design.size:
            raise ValueError(f'Sample {self.index} is outside a design of {self.design.size} samples')


@dataclass(frozen=True)
class AllSamples:
    """
    A Monte Carlo run computing every sample of ``design`` at once.

    Values that differ between samples travel as ``pl.Array(pl.Float64, design.size)`` columns
    (`nodes.uncertainty.sample_frames`). A node or dataset that cannot compute with such
    columns is computed once per sample and its results stacked; see `Node.vectorised`.
    """

    design: SampleDesign


type SampleSelection = ActiveSample | AllSamples


class UncertainVariable(BaseModel):
    """One uncertain quantity. Every use of it reads the same samples."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    id: str
    distribution: Distribution

    @classmethod
    def from_text(cls, variable_id: str, text: str) -> UncertainVariable:
        """Build a variable from the old text grammar; for importing only."""
        return cls(id=variable_id, distribution=parse_distribution(text))


def variable_seed(variable_id: str, seed: int) -> int:
    """Derive a seed from the variable's id and the design's seed only; stable across processes, unlike ``hash()``."""
    digest = hashlib.blake2b(f'{seed}:{variable_id}'.encode(), digest_size=8).digest()
    return int.from_bytes(digest, 'little')


def uniforms(variable_id: str, design: SampleDesign) -> Samples:
    rng = np.random.default_rng(variable_seed(variable_id, design.seed))
    if design.method == 'random':
        return rng.random(design.size)
    # One uniform in each of N equal strata, the strata in random order.
    return (rng.permutation(design.size) + rng.random(design.size)) / design.size


def sample(variable: UncertainVariable, design: SampleDesign) -> Samples:
    return variable.distribution.ppf(uniforms(variable.id, design))


def sample_all(variables: Iterable[UncertainVariable], design: SampleDesign) -> dict[str, Samples]:
    """Sample each variable once; an id given twice with different distributions is an error."""
    seen: dict[str, UncertainVariable] = {}
    for variable in variables:
        previous = seen.setdefault(variable.id, variable)
        if previous != variable:
            raise ValueError('Uncertain variable %r is declared with two different distributions' % variable.id)
    return {variable_id: sample(variable, design) for variable_id, variable in seen.items()}
