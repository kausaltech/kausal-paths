"""
The samples of a dataset's uncertain cells, whatever stores the cells.

A database dataset keeps a cell's uncertainty on its data point (`DataPointDistribution`), a DVC
dataset in a companion column (`datasets.dvc_distributions`). Both build the same sample frame
from it: a metric column becomes a ``pl.Array(pl.Float64, N)`` per row, where a cell with a
distribution of its own holds its draws, a cell referring to a shared variable holds its value
times the variable's factor (`nodes.uncertainty.variables`), a cell with neither repeats its value
and a missing value stays null. This module is that common part, so that the two stores cannot
come to sample differently.
"""

from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import polars as pl

from .sampling import UncertainVariable, sample_all
from .variables import DataPointUncertainty, UncertainVariableSpec, VariableReference, factor_samples, resolve

if TYPE_CHECKING:
    from .distributions import Samples
    from .sampling import SampleDesign


class UncertainCell(NamedTuple):
    variable_id: str
    """What a distribution of the cell's own is sampled as; stable across edits, so its draws are too."""
    uncertainty: DataPointUncertainty


class CellDraw(NamedTuple):
    is_factor: bool
    """True when ``samples`` multiply the cell's value (a shared variable), False when they are its values."""
    samples: Samples


def draw_cells[K: Hashable](
    cells: Mapping[K, UncertainCell],
    design: SampleDesign,
    variables: Mapping[str, UncertainVariableSpec],
    where: Callable[[K], str],
) -> dict[K, CellDraw]:
    """
    Return the draws of each cell.

    A distribution of the cell's own is sampled as its ``variable_id``, a reference as the shared
    variable's factor, the same draws for every cell referring to it. ``where`` names a cell for
    the error raised when it refers to a variable ``variables`` does not declare.
    """
    own = sample_all(
        (
            UncertainVariable(id=cell.variable_id, distribution=cell.uncertainty)
            for cell in cells.values()
            if not isinstance(cell.uncertainty, VariableReference)
        ),
        design,
    )
    factors: dict[tuple[str, float], Samples] = {}
    draws: dict[K, CellDraw] = {}
    for key, cell in cells.items():
        reference = cell.uncertainty
        if not isinstance(reference, VariableReference):
            draws[key] = CellDraw(is_factor=False, samples=own[cell.variable_id])
            continue
        factor_key = (reference.variable, reference.exponent)
        if factor_key not in factors:
            variable = resolve(dict(variables), reference, where(key))
            factors[factor_key] = factor_samples(variable, design, reference.exponent)
        draws[key] = CellDraw(is_factor=True, samples=factors[factor_key])
    return draws


def sampled_column(values: pl.Series, draws: Sequence[CellDraw | None], size: int) -> pl.Expr:
    """
    Return the expression that replaces the column ``values`` with its samples, one draw (or None) per row.

    A row without a draw repeats its value. A null value stays null, whatever its draw: the cell
    exists and holds no number.
    """
    column = values.name
    plain = values.cast(pl.Float64).to_numpy().astype(np.float64)
    array = np.repeat(plain[:, None], size, axis=1)
    for row, draw in enumerate(draws):
        if draw is None:
            continue
        # A factor's expectation is 1, so the value stays the cell's expectation.
        array[row] = plain[row] * draw.samples if draw.is_factor else draw.samples
    series = pl.Series(column, array, dtype=pl.Array(pl.Float64, size))
    return pl.when(pl.col(column).is_null()).then(None).otherwise(series).alias(column)
