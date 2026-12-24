"""
Shared uncertain variables: one uncertain quantity that several data points or parameters use.

A data point with a distribution of its own is a variable of its own, drawn independently of
every other cell. Real uncertainty is usually shared: one emission factor for every year and
region, one assumption about an action's effectiveness for a whole series. Independent cells
cancel in sums (ten cells with independent 10 % errors give about 3 % on their total, a shared
error 10 %), so without sharing, totals look more certain than they are. See
`docs/plans/monte-carlo-uncertainty.md` §11, *Next steps*, A.

- `UncertainVariableSpec` declares a variable. It belongs to an instance and lives in its spec
  (`InstanceModelSpec.uncertain_variables`), so a YAML instance declares it in YAML, a module can
  declare it for every city that includes it, and a database instance stores it with its spec.
- `VariableReference` is what a data point (in place of a distribution of its own) or a number
  parameter (`NumberParameter.uncertainty`) holds to use one. It names the variable by
  identifier, so that a module's or a framework's datasets refer to the variable of whichever
  instance reads them.

Every use of a variable reads the same draws, sampled as `variable:<uuid>`, and the draws depend
on nothing else, so every scenario still sees the same samples.

**Role.** Only the *factor* role exists so far: the variable multiplies the value it is attached
to, divided by its own expectation, so that the value stays the expectation of the result
(`factor_samples`). "The emission factors of heating fuels are uncertain by ±15 %" is a
lognormal range from 0.85 to 1.15 used as a factor. A range form rarely has an expectation of exactly
1 (that one has 1.0016), which is why the draws are normalised rather than the expectation
required to be 1. A *value* role, where the variable's own draws are the cell's values, needs a
unit on the variable and a write path that updates every referring data point's value when the
variable changes; it is left for later, and `role` is a field so that adding it changes no stored
reference.

**Exponent.** A reference may raise the variable to a power first (`exponent`), and the result
is again divided by its expectation. That is for a lognormal variable only: a power of a
lognormal is a lognormal whose log-scale standard deviation is the exponent times the variable's.
One draw then widens over a series, as a projection's error grows with the years ahead, and every
year moves together. An exponent of 0 makes the factor exactly 1.
"""

from typing import TYPE_CHECKING, Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

import numpy as np

from kausal_common.i18n.pydantic import I18nBaseModel, I18nString

from paths.identifiers import Identifier, UncertainVariableId

from .distributions import Distribution, LogNormal, LogNormalRange
from .sampling import UncertainVariable, sample

if TYPE_CHECKING:
    from .distributions import Samples
    from .sampling import SampleDesign


type VariableRole = Literal['factor']


class VariableReference(BaseModel):
    """A use of a shared uncertain variable, named by its identifier; see the module docstring for the role."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    kind: Literal['variable'] = 'variable'
    variable: Identifier
    role: VariableRole = 'factor'
    exponent: float = Field(default=1.0, ge=0, exclude_if=lambda value: value == 1.0)
    """The power the variable is raised to before it is used as a factor; other than 1 for a lognormal only."""


type DataPointUncertainty = Annotated[Distribution | VariableReference, Field(discriminator='kind')]
"""What a data point's uncertainty is: a distribution of its own, or a reference to a shared variable."""

DataPointUncertaintyAdapter: TypeAdapter[DataPointUncertainty] = TypeAdapter(DataPointUncertainty)


class UncertainVariableSpec(I18nBaseModel):
    """One uncertain quantity of an instance, which several data points and parameters may use."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    uuid: UncertainVariableId = Field(default_factory=uuid4)
    id: Identifier
    name: I18nString | None = None
    description: I18nString | None = None
    """What the variable stands for and why it is uncertain, for city users."""
    distribution: Distribution
    sources: list[str] = Field(default_factory=list)
    """Where the distribution comes from: a publication, a dataset, or documented expert judgement."""

    @property
    def sample_id(self) -> str:
        """Name this variable is sampled as; the uuid survives a rename, so the draws do too."""
        return f'variable:{self.uuid}'

    def as_sampled(self) -> UncertainVariable:
        return UncertainVariable(id=self.sample_id, distribution=self.distribution)


class UnknownVariableError(KeyError):
    """A reference names a variable the instance does not declare."""

    def __str__(self) -> str:
        return str(self.args[0])


def resolve(variables: dict[str, UncertainVariableSpec], reference: VariableReference, where: str) -> UncertainVariableSpec:
    """Return the variable ``reference`` names; ``where`` says who refers to it, for the error."""
    variable = variables.get(reference.variable)
    if variable is None:
        raise UnknownVariableError(f'{where} refers to uncertain variable {reference.variable!r}, which is not declared')
    return variable


def factor_samples(variable: UncertainVariableSpec, design: SampleDesign, exponent: float = 1.0) -> Samples:
    """
    Return the variable's draws divided by its expectation: the factor role's multiplier per sample.

    Its expectation is 1, so a value multiplied by it keeps its value as its expectation. The draws
    need not be continuous or positive: a Poisson count of 2 gives factors 0, 0.5, 1, 1.5, ..., so a
    cell holding the expected total of two plants is multiplied into the total of 0, 1, 2, 3, ...
    plants. A variable with a negative expectation is normalised the same way, and its factors are
    positive where its draws are negative. Only an expectation of zero cannot be normalised: no
    factor of it keeps a nonzero value as the expectation.

    With an ``exponent`` other than 1 the draws are raised to it and divided by the expectation of
    that power, exp(k mu + k**2 sigma**2 / 2) for a lognormal with log-scale parameters mu and sigma,
    so the factor is a lognormal with mean 1 and log-scale standard deviation k sigma. Other distributions refuse it: a
    power of them has no closed-form expectation, and of a non-positive draw no power at all.
    """
    distribution = variable.distribution
    if exponent != 1.0:
        if not isinstance(distribution, LogNormal | LogNormalRange):
            raise ValueError(
                f'Uncertain variable {variable.id} is used with exponent {exponent}, which needs a lognormal distribution'
            )
        mu, sigma = distribution.log_params()
        draws = sample(variable.as_sampled(), design)
        return np.exp(exponent * (np.log(draws) - mu) - (exponent * sigma) ** 2 / 2)
    expectation = distribution.expectation
    if expectation == 0:
        raise ValueError(f'Uncertain variable {variable.id} is used as a factor, which needs a nonzero expectation')
    return sample(variable.as_sampled(), design) / expectation
