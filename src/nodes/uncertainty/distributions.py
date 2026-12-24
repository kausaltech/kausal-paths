"""
Distributions as typed objects.

A distribution is a Pydantic model with a ``kind`` tag and named, validated parameters. It is
stored as such (a JSON field beside a data point's value, a column beside a metric), never as
text, so that a form can be built from the models' JSON schema: choose a kind, fill in its
fields. ``Distribution`` is the tagged union of all kinds, and ``DistributionAdapter``
validates and dumps one.

Some kinds are entry forms rather than textbook parametrisations. City staff think in "a
likely range" more readily than in standard deviations, so ``normal_range`` and
``lognormal_range`` take the range a value falls in with a given probability, and keep those
numbers as entered. The code derives whatever sampling needs.

Every kind exposes its inverse CDF (``ppf``), so stratified uniforms (a Latin hypercube) map
onto it without the distribution knowing how they were drawn. It also exposes its exact
``expectation`` and ``median``; which of the two a deterministic run uses is discussed in
``docs/plans/monte-carlo-uncertainty.md`` §7.

``parse_distribution`` reads the text grammar of the retired ``DatasetSampler``
(``12±3(log)`` and so on). It exists for importing old data and spreadsheet shorthand only:
the text is parsed into an object at import, and the object is what gets stored.
"""

import math
import re
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, TypeAdapter, field_validator, model_validator

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from collections.abc import Callable

type Samples = NDArray[np.float64]

# The z value of a two-sided 95 % interval of the normal distribution.
Z_95 = 1.959963984540054


# scipy is imported inside the three functions below, on first use, rather than at the top:
# `scipy.stats` takes about 0.9 s to import (`scipy.special` 0.2 s), and this module is imported
# by a Django model, so a top-level import would slow every process start.


def _norm_ppf(u: Samples) -> Samples:
    from scipy.special import ndtri

    return np.asarray(ndtri(u), dtype=np.float64)


def _beta_ppf(u: Samples, a: float, b: float) -> Samples:
    from scipy.special import betaincinv

    return np.asarray(betaincinv(a, b, u), dtype=np.float64)


def _poisson_ppf(u: Samples, lam: float) -> Samples:
    from scipy.stats import poisson

    return np.asarray(poisson.ppf(u, lam), dtype=np.float64)


def _z(level: float) -> float:
    """Return the z value of a central interval holding ``level`` of a normal distribution."""
    return float(_norm_ppf(np.array([(1 + level) / 2]))[0])


class BaseDistribution(BaseModel, ABC):
    model_config = ConfigDict(frozen=True, extra='forbid')

    @abstractmethod
    def ppf(self, u: Samples) -> Samples:
        """Map uniforms in (0, 1) onto this distribution: the inverse of its CDF."""

    @property
    @abstractmethod
    def expectation(self) -> float:
        """The expected value (mean) of the distribution."""

    @property
    def median(self) -> float:
        return float(self.ppf(np.array([0.5]))[0])


class _Range(BaseDistribution, ABC):
    """The central range that holds ``level`` of the distribution."""

    low: float
    high: float
    level: float = Field(default=0.9, gt=0, lt=1)

    @model_validator(mode='after')
    def _check_range(self) -> Self:
        if not self.low < self.high:
            raise ValueError('A range needs low < high')
        return self


class Point(BaseDistribution):
    """A value known exactly."""

    kind: Literal['point'] = 'point'
    value: float

    def ppf(self, u: Samples) -> Samples:
        return np.full(u.shape, self.value)

    @property
    def expectation(self) -> float:
        return self.value


class Normal(BaseDistribution):
    kind: Literal['normal'] = 'normal'
    mean: float
    sd: PositiveFloat

    def ppf(self, u: Samples) -> Samples:
        return self.mean + self.sd * _norm_ppf(u)

    @property
    def expectation(self) -> float:
        return self.mean


class NormalRange(_Range):
    """A normal distribution given by the central range that holds ``level`` of it."""

    kind: Literal['normal_range'] = 'normal_range'

    @property
    def sd(self) -> float:
        return (self.high - self.low) / 2 / _z(self.level)

    def ppf(self, u: Samples) -> Samples:
        return self.expectation + self.sd * _norm_ppf(u)

    @property
    def expectation(self) -> float:
        return (self.low + self.high) / 2


class LogNormal(BaseDistribution):
    """A lognormal given by its arithmetic mean and standard deviation, as the old ``DatasetSampler`` read ``mean±sd(log)``."""

    kind: Literal['lognormal'] = 'lognormal'
    mean: PositiveFloat
    sd: PositiveFloat

    def log_params(self) -> tuple[float, float]:
        """Return the mean and standard deviation of the logarithm of the variable: the normal it is exp of."""
        sigma = math.sqrt(math.log(1 + self.sd**2 / self.mean**2))
        return math.log(self.mean) - sigma**2 / 2, sigma

    def ppf(self, u: Samples) -> Samples:
        mu, sigma = self.log_params()
        return np.exp(mu + sigma * _norm_ppf(u))

    @property
    def expectation(self) -> float:
        return self.mean


class LogNormalRange(_Range):
    """
    A lognormal given by the central range that holds ``level`` of it.

    The range is symmetric on a log scale, so the median is the geometric mean of ``low`` and
    ``high``, and the mean lies above it.
    """

    kind: Literal['lognormal_range'] = 'lognormal_range'
    low: PositiveFloat
    high: PositiveFloat

    def log_params(self) -> tuple[float, float]:
        """Return the mean and standard deviation of the logarithm of the variable: the normal it is exp of."""
        mu = (math.log(self.low) + math.log(self.high)) / 2
        sigma = (math.log(self.high) - math.log(self.low)) / 2 / _z(self.level)
        return mu, sigma

    def ppf(self, u: Samples) -> Samples:
        mu, sigma = self.log_params()
        return np.exp(mu + sigma * _norm_ppf(u))

    @property
    def expectation(self) -> float:
        mu, sigma = self.log_params()
        return math.exp(mu + sigma**2 / 2)


class Uniform(BaseDistribution):
    kind: Literal['uniform'] = 'uniform'
    low: float
    high: float

    @model_validator(mode='after')
    def _check(self) -> Self:
        if not self.low < self.high:
            raise ValueError('Uniform distribution needs low < high')
        return self

    def ppf(self, u: Samples) -> Samples:
        return self.low + u * (self.high - self.low)

    @property
    def expectation(self) -> float:
        return (self.low + self.high) / 2


class LogUniform(BaseDistribution):
    kind: Literal['loguniform'] = 'loguniform'
    low: PositiveFloat
    high: PositiveFloat

    @model_validator(mode='after')
    def _check(self) -> Self:
        if not self.low < self.high:
            raise ValueError('Log-uniform distribution needs low < high')
        return self

    def ppf(self, u: Samples) -> Samples:
        return np.exp(math.log(self.low) + u * (math.log(self.high) - math.log(self.low)))

    @property
    def expectation(self) -> float:
        return (self.high - self.low) / math.log(self.high / self.low)


class Triangular(BaseDistribution):
    """Lowest, most likely and highest value: the form people find easiest to give for an estimate."""

    kind: Literal['triangular'] = 'triangular'
    low: float
    mode: float
    high: float

    @model_validator(mode='after')
    def _check(self) -> Self:
        if not (self.low <= self.mode <= self.high and self.low < self.high):
            raise ValueError('Triangular distribution needs low <= mode <= high and low < high')
        return self

    def ppf(self, u: Samples) -> Samples:
        width = self.high - self.low
        split = (self.mode - self.low) / width
        rising = self.low + np.sqrt(u * width * (self.mode - self.low))
        falling = self.high - np.sqrt((1 - u) * width * (self.high - self.mode))
        return np.where(u < split, rising, falling)

    @property
    def expectation(self) -> float:
        return (self.low + self.mode + self.high) / 3


class Beta(BaseDistribution):
    kind: Literal['beta'] = 'beta'
    a: PositiveFloat
    b: PositiveFloat

    def ppf(self, u: Samples) -> Samples:
        return _beta_ppf(u, self.a, self.b)

    @property
    def expectation(self) -> float:
        return self.a / (self.a + self.b)


class Poisson(BaseDistribution):
    kind: Literal['poisson'] = 'poisson'
    lam: PositiveFloat

    def ppf(self, u: Samples) -> Samples:
        return _poisson_ppf(u, self.lam)

    @property
    def expectation(self) -> float:
        return self.lam


class Exponential(BaseDistribution):
    kind: Literal['exponential'] = 'exponential'
    mean: PositiveFloat

    def ppf(self, u: Samples) -> Samples:
        return -self.mean * np.log1p(-u)

    @property
    def expectation(self) -> float:
        return self.mean


class Discrete(BaseDistribution):
    """Each value equally likely. Kept sorted, so that stratified uniforms stay stratified."""

    kind: Literal['discrete'] = 'discrete'
    values: tuple[float, ...] = Field(min_length=1)

    @field_validator('values')
    @classmethod
    def _sort(cls, values: tuple[float, ...]) -> tuple[float, ...]:
        return tuple(sorted(values))

    def ppf(self, u: Samples) -> Samples:
        index = np.minimum((u * len(self.values)).astype(np.int64), len(self.values) - 1)
        return np.asarray(self.values, dtype=np.float64)[index]

    @property
    def expectation(self) -> float:
        return sum(self.values) / len(self.values)


type Distribution = Annotated[
    Point
    | Normal
    | NormalRange
    | LogNormal
    | LogNormalRange
    | Uniform
    | LogUniform
    | Triangular
    | Beta
    | Poisson
    | Exponential
    | Discrete,
    Field(discriminator='kind'),
]

DistributionAdapter: TypeAdapter[Distribution] = TypeAdapter(Distribution)


_NUM = r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?'
_PM = r'(?:\+-|±)'


def _floats(match: re.Match[str]) -> list[float]:
    return [float(group) for group in match.groups()]


def _normal_interval(match: re.Match[str]) -> Normal:
    mean, lower, upper = _floats(match)
    return Normal(mean=mean, sd=(upper - lower) / 2 / Z_95)


# The retired DatasetSampler's grammar. Tried in order; the first pattern that matches the whole cell wins.
_GRAMMAR: list[tuple[re.Pattern[str], Callable[[re.Match[str]], BaseDistribution]]] = [
    (re.compile(rf'({_NUM})-({_NUM})\(log\)'), lambda m: LogUniform(low=float(m[1]), high=float(m[2]))),
    (re.compile(rf'({_NUM})-({_NUM})'), lambda m: Uniform(low=float(m[1]), high=float(m[2]))),
    (re.compile(rf'({_NUM}){_PM}({_NUM})\(log\)'), lambda m: LogNormal(mean=float(m[1]), sd=float(m[2]))),
    (re.compile(rf'({_NUM}){_PM}({_NUM})'), lambda m: Normal(mean=float(m[1]), sd=float(m[2]))),
    (re.compile(rf'({_NUM})\(({_NUM}),({_NUM})\)'), _normal_interval),
    (re.compile(rf'(?i:beta)\(({_NUM}),({_NUM})\)'), lambda m: Beta(a=float(m[1]), b=float(m[2]))),
    (re.compile(rf'(?i:poisson)\(({_NUM})\)'), lambda m: Poisson(lam=float(m[1]))),
    (re.compile(rf'(?i:exponential)\(({_NUM})\)'), lambda m: Exponential(mean=float(m[1]))),
    (re.compile(rf'\[({_NUM}(?:,{_NUM})*)\]'), lambda m: Discrete(values=tuple(float(x) for x in m[1].split(',')))),
    (re.compile(rf'({_NUM})'), lambda m: Point(value=float(m[1]))),
]


def parse_distribution(text: str) -> Distribution:
    """
    Read the old text grammar into a distribution object; for importing only.

    Raise ValueError when the text is no distribution or its parameters are invalid.
    """
    compact = text.replace(' ', '')
    for pattern, build in _GRAMMAR:
        match = pattern.fullmatch(compact)
        if match is not None:
            try:
                built = build(match)
            except ValueError as e:  # pydantic's ValidationError is a ValueError
                raise ValueError('Invalid distribution parameters in %r: %s' % (text, e)) from e
            return DistributionAdapter.validate_python(built)
    raise ValueError('Text does not describe a distribution: %r' % text)
