from __future__ import annotations

import collections.abc
import re
import typing
from dataclasses import dataclass
from functools import reduce
from typing import Any, cast
from warnings import deprecated

import polars as pl
from polars._utils.parse import parse_into_list_of_expressions
from polars._utils.wrap import wrap_expr

from common.qualifiers import qualified_metric, qualifier_column, qualifier_columns
from nodes.constants import FORECAST_COLUMN, TIME_INTERVAL, VALUE_COLUMN, YEAR_COLUMN
from nodes.units import Quantity, Unit, unit_registry

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping, Sequence

    import numpy as np
    import pandas as pd
    from dvc_pandas.dataset import Dataset as DVCDataset
    from polars._plr import PyDataFrame, PyExpr
    from polars._typing import JoinBuildSide, JoinStrategy, JoinValidation, MaintainOrderJoin
    from polars.type_aliases import ColumnNameOrSelector, IntoExpr, IntoExprColumn
    from rich.repr import RichReprResult

    from kausal_common.models.types import copy_signature

    from nodes.units import Quantity

    from .polars_ext import PathsExt
else:

    def copy_signature(_arg):
        return lambda x: x


@dataclass
class DataFrameMeta:
    units: dict[str, Unit]
    primary_keys: list[str]

    def __post_init__(self):
        for col, unit in self.units.items():
            if not isinstance(unit, Unit):
                raise TypeError(f'Unit for column {col} is not a Unit: {type(unit)}')

    @classmethod
    def get_dim_ids(cls, pks: list[str]) -> list[str]:
        if YEAR_COLUMN in pks:
            pks.remove(YEAR_COLUMN)
        return pks

    @property
    def dim_ids(self) -> list[str]:
        keys = self.primary_keys.copy()
        return self.get_dim_ids(keys)

    @property
    def metric_cols(self) -> list[str]:
        return list(self.units.keys())

    def copy(self) -> DataFrameMeta:
        return DataFrameMeta(
            units=self.units.copy(),
            primary_keys=self.primary_keys.copy(),
        )

    def serialize(self) -> dict[str, Any]:
        return dict(units={key: str(val) for key, val in self.units.items()}, primary_keys=self.primary_keys)

    def is_equal(self, other: DataFrameMeta, ignore_order: bool = False) -> bool:
        if self.units != other.units:
            return False
        if self.primary_keys != other.primary_keys:
            if ignore_order:
                if set(self.primary_keys) != set(other.primary_keys):
                    return False
            else:
                return False
        return True

    def select(self, cols: list[str]) -> DataFrameMeta:
        col_set = set(cols)
        unit_cols = set(self.units.keys()) & col_set
        primary_keys = set(self.primary_keys) & col_set
        return DataFrameMeta(
            units={key: self.units[key] for key in unit_cols},
            primary_keys=list(primary_keys),
        )


def keep_null_rows(result: pl.Expr, operands: collections.abc.Sequence[pl.Expr]) -> pl.Expr:
    """
    Make ``result`` null wherever one of ``operands`` is, as arithmetic on plain floats does.

    For sample vectors (``pl.Array`` columns, see `nodes.uncertainty.sample_frames`) Polars
    broadcasts a null float into a vector of nulls instead of giving a null row, and a vector
    of nulls survives ``drop_nulls``. A null operand is missing in every sample, so the row is.
    """
    return pl.when(pl.any_horizontal([operand.is_null() for operand in operands])).then(None).otherwise(result)


def keep_null_rows_of(
    df: pl.DataFrame,
    result: pl.Expr,
    columns: collections.abc.Sequence[str],
    *,
    vector_columns: collections.abc.Sequence[str] = (),
) -> pl.Expr:
    """
    `keep_null_rows` with ``columns`` of ``df`` as the operands whose null makes the row null.

    Applied when one of ``columns`` or ``vector_columns`` (other operands, filled where null)
    holds sample vectors; otherwise ``result`` is already right and is returned as it is.
    """
    if any(isinstance(df.schema[column], pl.Array) for column in (*columns, *vector_columns)):
        return keep_null_rows(result, [pl.col(column) for column in columns])
    return result


def _keep_null_rows_series(result: pl.Series, operands: collections.abc.Sequence[pl.Series]) -> pl.Series:
    if not any(isinstance(series.dtype, pl.Array) for series in (result, *operands)):
        return result
    return pl.select(keep_null_rows(pl.lit(result), [pl.lit(series) for series in operands])).to_series().alias(result.name)


class PathsDataFrame(pl.DataFrame):
    _units: dict[str, Unit]
    _primary_keys: list[str]
    _explanation: list[str]
    paths: PathsExt

    @copy_signature(pl.DataFrame.__init__)
    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._units = {}
        self._primary_keys = []
        self._explanation = []

    @classmethod
    def _from_pydf(
        cls,
        py_df: PyDataFrame,
        meta: DataFrameMeta | None = None,
        source_df: PathsDataFrame | None = None,
    ) -> PathsDataFrame:
        df = cls.__new__(cls)
        df._df = py_df
        df._units = {}
        df._primary_keys = []
        # Preserve explanations from source if provided
        df._explanation = source_df._explanation.copy() if source_df is not None else []

        if meta is None:
            return df
        for col, unit in meta.units.items():
            if col in df.columns:
                df._units[col] = unit
        for col in meta.primary_keys:
            if col in df.columns:
                df._primary_keys.append(col)

        validate_ppdf(df)

        return df

    @property
    def primary_keys(self) -> list[str]:
        return list(self._primary_keys)

    @property
    def dim_ids(self) -> list[str]:
        return DataFrameMeta.get_dim_ids(list(self._primary_keys))

    @property
    def metric_cols(self) -> list[str]:
        return list(self._units.keys())

    @property
    def qualifier_cols(self) -> dict[str, str]:
        """Map each metric column that carries a qualifier to its qualifier column; see `common.qualifiers`."""
        return qualifier_columns(self.columns, list(self._units.keys()))

    def replace_meta(self, meta: DataFrameMeta):
        return self._from_pydf(self._df, meta=meta, source_df=self)

    def serialize_meta(self) -> dict[str, Any]:
        meta = self.get_meta().serialize()
        meta['columns'] = list(self.columns)
        meta['dtypes'] = [str(dt) for dt in self.dtypes]
        meta['height'] = self.height
        return meta

    def filter(
        self,
        *predicates: (IntoExprColumn | Iterable[IntoExprColumn] | bool | list[bool] | np.ndarray[Any, Any]),
        **constraints: Any,
    ) -> PathsDataFrame:
        meta = self.get_meta()
        df = super().filter(*predicates, **constraints)
        return PathsDataFrame._from_pydf(df._df, meta=meta, source_df=self)

    def rename(self, mapping: Mapping[str, str] | Callable[[str], str], *, strict: bool = True) -> PathsDataFrame:
        meta = self.get_meta()
        units = dict(meta.units)
        primary_keys = list(meta.primary_keys)
        assert not callable(mapping)
        # A metric's qualifier is paired by name, so it is renamed along with the metric.
        quals = self.qualifier_cols
        mapping = dict(mapping)
        for old_col, new_col in list(mapping.items()):
            if old_col in quals and quals[old_col] not in mapping:
                mapping[quals[old_col]] = qualifier_column(new_col)
        for old_col, new_col in mapping.items():
            if old_col in meta.units:
                units[new_col] = meta.units[old_col]
            elif old_col in meta.primary_keys:
                primary_keys[meta.primary_keys.index(old_col)] = new_col
        meta.units = units
        meta.primary_keys = primary_keys
        df = super().rename(mapping)
        return PathsDataFrame._from_pydf(df._df, meta=meta, source_df=self)

    def drop(  # noqa: C901
        self,
        *columns: ColumnNameOrSelector | Iterable[ColumnNameOrSelector],
        strict: bool = True,
    ) -> PathsDataFrame:
        if strict:
            requested: list[str] = []
            for col in columns:
                if isinstance(col, str):
                    requested.append(col)
                elif isinstance(col, collections.abc.Iterable):
                    requested.extend(c for c in col if isinstance(c, str))
            missing = [col for col in requested if col not in self.columns]
            if missing:
                # Polars' own message names only the first missing column and none of the
                # available ones, which is too little to fix a misnamed dataset column.
                raise pl.exceptions.ColumnNotFoundError(
                    'Cannot drop non-existent column(s) %s; available columns: %s' % (', '.join(missing), ', '.join(self.columns))
                )
        meta = self.get_meta()
        df = super().drop(*columns, strict=strict)
        orphaned = [qual for metric, qual in self.qualifier_cols.items() if metric not in df.columns and qual in df.columns]
        if orphaned:
            df = pl.DataFrame.drop(df, orphaned)
        for col in list(meta.units.keys()):
            if col not in df.columns:
                del meta.units[col]
        for col in list(meta.primary_keys):
            if col not in df.columns:
                meta.primary_keys.remove(col)
        return PathsDataFrame._from_pydf(df._df, meta=meta, source_df=self)

    def _pyexprs_to_meta(self, exprs: list[PyExpr], units: dict[str, Unit]) -> DataFrameMeta:
        meta = self.get_meta()
        for expr in exprs:
            if expr.meta_has_multiple_outputs():
                continue
            output_col = expr.meta_output_name()
            root_cols = expr.meta_root_names()
            if qualified_metric(output_col) is not None:
                meta.units.pop(output_col, None)
                continue
            if output_col in units:
                meta.units[output_col] = units[output_col]
                continue
            if len(root_cols) == 1 and root_cols[0] in meta.units:
                meta.units[output_col] = meta.units[root_cols[0]]
        return meta

    def qualified(self, cols: Sequence[str]) -> list[str]:
        """
        Return ``cols`` with the qualifier of every metric among them appended.

        `select` already carries the qualifier of every metric it passes through; this names
        them explicitly, for a caller that needs the full column list itself. See
        `common.qualifiers`.
        """
        quals = self.qualifier_cols
        extra = [quals[col] for col in cols if col in quals and quals[col] not in cols]
        return [*cols, *extra]

    def select(  # type: ignore[override]
        self,
        *exprs: IntoExpr | Iterable[IntoExpr],
        units: dict[str, Unit] | None = None,
        **named_exprs: IntoExpr,
    ) -> PathsDataFrame:
        pyexprs = parse_into_list_of_expressions(*exprs, **named_exprs)
        carried = self._carried_qualifiers(pyexprs)
        if carried:
            # The parsed expressions, not ``exprs``: polars reads a list among several
            # positional arguments as a literal rather than as a list of columns.
            df = super().select(*(wrap_expr(expr) for expr in pyexprs), *carried)
        else:
            df = super().select(*exprs, **named_exprs)
        meta = self._pyexprs_to_meta(pyexprs, units or {})
        return PathsDataFrame._from_pydf(df._df, meta=meta, source_df=self)

    def _carried_qualifiers(self, pyexprs: list[PyExpr]) -> list[pl.Expr]:
        """
        Return the qualifier columns a projection must carry along with the metrics it passes through.

        A metric selected as it is, or only renamed, keeps its qualifier under the matching name,
        the way `rename` and `drop` keep the pair together. A computed column gets none: what
        an arbitrary expression does to a qualifier is for the operation to decide, through
        `common.qualifiers`. A qualifier the projection already names is left as named.
        """
        quals = self.qualifier_cols
        if not quals:
            return []
        single = [expr for expr in pyexprs if not expr.meta_has_multiple_outputs()]
        outputs = {expr.meta_output_name() for expr in single}
        carried: list[pl.Expr] = []
        for expr in single:
            source = expr.meta_undo_aliases()
            if not source.meta_is_column():
                continue
            qual = quals.get(source.meta_output_name())
            target = qualifier_column(expr.meta_output_name())
            if qual is None or target in outputs:
                continue
            outputs.add(target)
            carried.append(pl.col(qual).alias(target))
        return carried

    def select_metrics(self, metric_cols: list[str] | str, rename: list[str] | str | None = None) -> PathsDataFrame:
        if isinstance(metric_cols, str):
            metric_cols = [metric_cols]
        if rename is not None and isinstance(rename, str):
            rename = [rename]
        for col in metric_cols:
            if col not in self._units:
                raise Exception('No unit for column %s' % col)
        cols = [*self._primary_keys, *metric_cols]
        if FORECAST_COLUMN in self.columns:
            cols.append(FORECAST_COLUMN)
        df = self.select(self.qualified(cols))
        if rename is not None:
            df = df.rename(dict(zip(metric_cols, rename, strict=True)))
        return df

    def with_columns(  # type: ignore[override]
        self,
        *exprs: IntoExpr | Iterable[IntoExpr],
        units: dict[str, Unit] | None = None,
        **named_exprs: IntoExpr,
    ) -> PathsDataFrame:
        pyexprs = parse_into_list_of_expressions(*exprs, **named_exprs)
        df = super().with_columns(*exprs, **named_exprs)
        meta = self._pyexprs_to_meta(pyexprs, units or {})
        return PathsDataFrame._from_pydf(df._df, meta=meta, source_df=self)

    @deprecated('Use with_columns() instead')
    def with_column(self, column: pl.Series | pl.Expr, unit: Unit | None = None, is_primary_key: bool = False) -> PathsDataFrame:  # pyright: ignore
        raise NotImplementedError('Use with_columns() instead')

    def drop_nulls(self, subset: ColumnNameOrSelector | Collection[ColumnNameOrSelector] | None = None) -> PathsDataFrame:
        df = super().drop_nulls(subset)
        return PathsDataFrame._from_pydf(df._df, meta=self.get_meta(), source_df=self)

    def sort(
        self,
        by: IntoExpr | Iterable[IntoExpr],
        *more_by: IntoExpr,
        descending: bool | Sequence[bool] = False,
        nulls_last: bool | Sequence[bool] = False,
        multithreaded: bool = True,
        maintain_order: bool = False,
    ) -> PathsDataFrame:
        df = super().sort(
            by,
            *more_by,
            descending=descending,
            nulls_last=nulls_last,
            multithreaded=multithreaded,
            maintain_order=maintain_order,
        )
        return PathsDataFrame._from_pydf(df._df, meta=self.get_meta(), source_df=self)

    def join(  # noqa: PLR0913
        self,
        other: pl.DataFrame | PathsDataFrame,
        on: str | pl.Expr | Sequence[str | pl.Expr] | None = None,
        how: JoinStrategy = 'inner',
        *,
        left_on: str | pl.Expr | Sequence[str | pl.Expr] | None = None,
        right_on: str | pl.Expr | Sequence[str | pl.Expr] | None = None,
        suffix: str = '_right',
        validate: JoinValidation = 'm:m',
        nulls_equal: bool = False,
        coalesce: bool | None = None,
        maintain_order: MaintainOrderJoin | None = None,
        build_side: JoinBuildSide = 'auto',
    ) -> pl.DataFrame:
        plain_df = pl.DataFrame._from_pydf(self._df)
        df = plain_df.join(
            other,
            on,
            how,
            left_on=left_on,
            right_on=right_on,
            suffix=suffix,
            validate=validate,
            nulls_equal=nulls_equal,
            coalesce=coalesce,
            maintain_order=maintain_order,
        )
        return df

    def get_meta(self) -> DataFrameMeta:
        meta = DataFrameMeta(
            units=self._units.copy(),
            primary_keys=self._primary_keys.copy(),
        )
        return meta

    def get_unit(self, col: str) -> Unit:
        if col not in self._units:
            raise KeyError('Column %s not found' % col)
        return self._units[col]

    def has_unit(self, col: str) -> bool:
        return col in self._units

    def set_unit(self, col: str, unit: Unit | str, force: bool = False) -> PathsDataFrame:
        assert col in self.columns
        if col in self._units and not force:
            raise Exception('Column %s already has a unit set' % col)
        meta = self.get_meta()
        if isinstance(unit, str):
            unit = unit_registry.parse_units(unit)
        meta.units[col] = unit
        return PathsDataFrame._from_pydf(self._df, meta=meta, source_df=self)

    def clear_unit(self, col: str) -> PathsDataFrame:
        if col not in self._units:
            raise Exception('Column %s does not have a unit' % col)
        meta = self.get_meta()
        del meta.units[col]
        return PathsDataFrame._from_pydf(self._df, meta=meta, source_df=self)

    def multiply_cols(self, cols: list[str], out_col: str, out_unit: Unit | None = None) -> PathsDataFrame:
        res_unit = cast('Unit', reduce(lambda x, y: x * y, [self._units[col] for col in cols]))  # pyright: ignore
        s = _keep_null_rows_series(reduce(lambda x, y: x * y, [self[col] for col in cols]), [self[col] for col in cols])
        df = self.with_columns([s.alias(out_col)])
        df._units[out_col] = res_unit
        if out_unit:
            df = df.ensure_unit(out_col, out_unit)
        return df

    def multiply_quantity(
        self, col: str, quantity: Quantity, out_unit: Unit | None = None, out_col: str | None = None
    ) -> PathsDataFrame:
        out_col = out_col or col
        res_unit = self.get_unit(col) * quantity.units
        df = self.with_columns((pl.col(col) * pl.lit(quantity.m)).alias(out_col))
        df = df.set_unit(out_col, res_unit, force=True)
        if out_unit:
            df = df.ensure_unit(out_col, out_unit)
        return df

    def divide_cols(self, cols: list[str], out_col: str, out_unit: Unit | None = None) -> PathsDataFrame:
        res_unit = cast('Unit', reduce(lambda x, y: x / y, [self._units[col] for col in cols]))  # pyright: ignore
        s = _keep_null_rows_series(reduce(lambda x, y: x / y, [self[col] for col in cols]), [self[col] for col in cols])
        df = self.with_columns([s.alias(out_col)])
        df._units[out_col] = res_unit
        if out_unit:
            df = df.ensure_unit(out_col, out_unit)
        return df

    def divide_quantity(self, col: str, quantity: Quantity, out_unit: Unit | None = None) -> PathsDataFrame:
        res_unit = cast('Unit', quantity.units / self._units[col])
        df = self.with_columns((pl.lit(quantity.m) / pl.col(col)).alias(col))
        df._units[col] = res_unit
        if out_unit:
            df = df.ensure_unit(col, out_unit)
        return df

    def divide_by_quantity(self, col: str, quantity: Quantity, out_unit: Unit | None = None) -> PathsDataFrame:
        res_unit = cast('Unit', self._units[col] / quantity.units)
        df = self.with_columns((pl.col(col) / pl.lit(quantity.m)).alias(col))
        df._units[col] = res_unit
        if out_unit:
            df = df.ensure_unit(col, out_unit)
        return df

    def sum_cols(self, cols: list[str], out_col: str, out_unit: Unit | None = None, skip_missing: bool = False) -> PathsDataFrame:
        res_unit = None
        s = None
        operands: list[pl.Series] = []
        for col in cols:
            if col not in self.columns and skip_missing:
                continue
            if res_unit is None:
                res_unit = self._units[col]
                s = self[col]
            else:
                s = s + self.ensure_unit(col, res_unit)[col]
            operands.append(self[col])

        assert s is not None
        assert res_unit is not None
        s = _keep_null_rows_series(s, operands)
        df = self.with_columns([s.alias(out_col)])
        df._units[out_col] = res_unit
        if out_unit:
            df = df.ensure_unit(out_col, out_unit)
        return df

    def subtract_cols(self, cols: list[str], out_col: str, out_unit: Unit | None = None) -> PathsDataFrame:
        assert len(cols) > 0
        first_col = cols[0]
        res_unit = self._units[first_col]
        s = self[first_col]
        for col in cols[1:]:
            s = s - self.ensure_unit(col, res_unit)[col]
        s = _keep_null_rows_series(s, [self[col] for col in cols])

        assert res_unit is not None
        df = self.with_columns([s.alias(out_col)])
        df._units[out_col] = res_unit
        if out_unit:
            df = df.ensure_unit(out_col, out_unit)
        return df

    def cumulate(self, col: str) -> PathsDataFrame:
        meta = self.get_meta()
        unit = unit_registry.parse_units(TIME_INTERVAL)
        meta.units[col] *= unit

        df = self.paths.to_wide()
        for df_col in df.columns:
            if col + '@' in df_col or col == df_col:
                df = df.with_columns(pl.col(df_col).cum_sum())
            else:
                continue
        df = df.paths.to_narrow()

        df = to_ppdf(df, meta=meta)
        return df

    def cumprod(self, col: str, complement: bool = False) -> PathsDataFrame:
        meta = self.get_meta()
        unit = unit_registry.parse_units(TIME_INTERVAL)
        meta.units[col] *= unit
        df = to_ppdf(self, meta=meta)
        df = df.ensure_unit(VALUE_COLUMN, 'dimensionless')
        if complement:
            df = df.with_columns((pl.lit(1.0) - pl.col(VALUE_COLUMN)).alias(VALUE_COLUMN))

        df = df.paths.to_wide()
        for df_col in df.metric_cols:
            if col + '@' in df_col or col == df_col:
                df = df.with_columns(pl.col(df_col).cum_prod().alias(df_col))
            else:
                continue
        df = df.paths.to_narrow()

        return df

    def diff(self, col: str, n: int = 1) -> PathsDataFrame:
        """
        Compute the change of `col` over `n` years.

        The first `n` years (the last `|n|` if `n` is negative) have no year to
        compare against, so their change is zero by definition. Those rows are
        kept, so that the time scope of the output equals that of the input.
        Cells that are null in the input stay null and get dropped.
        """
        meta = self.get_meta()
        time_unit = unit_registry.parse_units(TIME_INTERVAL)
        meta.units[col] = cast('Unit', meta.units[col] / time_unit)

        df = self.paths.to_wide()
        row_idx = pl.int_range(pl.len(), dtype=pl.Int64)
        no_year_to_compare = row_idx < n if n >= 0 else row_idx >= pl.len() + n
        for df_col in df.columns:
            if col + '@' in df_col or col == df_col:
                dtype = df.schema[df_col]
                df = df.with_columns(
                    pl
                    .when(pl.col(df_col).is_null())
                    .then(pl.lit(None, dtype=dtype))
                    .when(no_year_to_compare)
                    .then(pl.lit(0).cast(dtype))
                    .otherwise(pl.col(df_col).diff(n))
                    .alias(df_col),
                )
            else:
                continue
        df = df.paths.to_narrow().drop_nulls()

        df = to_ppdf(df, meta=meta)
        return df

    def add_to_index(self, cols: str | list[str]) -> PathsDataFrame:
        if isinstance(cols, str):
            cols = [cols]

        df = self.copy()

        for col in cols:
            assert col in self.columns
            assert col not in self._primary_keys
            df._primary_keys.append(col)

        return df

    def ensure_unit(self, col: str, unit: Unit | str | None) -> PathsDataFrame:
        assert unit is not None, 'Unit is missing.'
        if isinstance(unit, str):
            unit_obj = unit_registry.parse_units(unit)
        else:
            unit_obj = unit
        col_unit = self._units[col]
        if col_unit == unit_obj:
            return self
        if not col_unit.is_compatible_with(unit_obj):
            raise Exception("Unit '%s' for column %s is not compatible with '%s'" % (col_unit, col, unit_obj))

        assert isinstance(unit_obj, Unit), f'Unit is not a Unit: {type(unit)}'
        src = self[col]
        vls = src.to_numpy()
        vls = (vls * col_unit).to(unit_obj).m
        converted = pl.Series(name=col, values=vls)
        if src.null_count():
            # `to_numpy()` renders nulls as NaN, and they would come back as NaN. A null means
            # "no value" and must stay one: NaN poisons every downstream sum and `Node.check()`
            # rejects it. Genuine NaNs in the input are untouched — only the null mask is restored.
            converted = converted.zip_with(src.is_not_null(), pl.Series(name=col, values=[None], dtype=converted.dtype))
        df = self.with_columns([converted], units={col: unit_obj})
        return df

    def to_pandas(
        self,
        *args: Any,
        date_as_object: bool = False,
        meta: DataFrameMeta | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        from pint_pandas import PintType

        if meta is None:
            meta = self.get_meta()
        # Qualifiers stay behind: pandas frames are the legacy path, and nothing there knows them.
        quals = list(self.qualifier_cols.values())
        source = pl.DataFrame.drop(self, quals) if quals else self
        df = pl.DataFrame.to_pandas(source, *args, date_as_object=date_as_object, **kwargs)
        primary_keys = meta.primary_keys if meta else self._primary_keys
        units = meta.units if meta else self._units
        if primary_keys:
            df = df.set_index(primary_keys)
        for col, unit in units.items():
            pt = PintType(unit)
            df[col] = df[col].astype(pt)
        return df

    def copy(self) -> PathsDataFrame:
        return PathsDataFrame._from_pydf(self._df, meta=self.get_meta(), source_df=self)

    def get_last_historical_values(self, year=None):
        meta = self.get_meta()
        df = self.paths.to_wide()

        if year is None:
            last_hist_year = df.filter(pl.col(FORECAST_COLUMN).eq(other=False))[YEAR_COLUMN].max()
        else:
            last_hist_year = year
        df = df.filter(pl.col(YEAR_COLUMN).eq(last_hist_year))
        df = df.paths.to_narrow()
        return to_ppdf(df, meta=meta)

    def __str__(self) -> str:  # noqa: C901
        meta = self.get_meta()
        df = self.copy()
        renames = {}
        print_dimensions = []
        for col, unit in meta.units.items():
            new_col = col
            # Wide format
            if '@' in col:
                new_col = new_col.replace('@', '\n')
            if '/' in col:
                new_col = new_col.replace('/', '\n')

            lines = new_col.splitlines()
            for idx, line in enumerate(list(lines)):
                m = re.match(r'^(.*):(.*)$', line)
                if not m:
                    continue
                dim_id, cat = m.groups()
                if dim_id not in print_dimensions:
                    print_dimensions.append(dim_id)
                lines[idx] = cat
            new_col = '\n'.join(lines)

            new_col = '<%s> %s' % (str(unit), new_col)
            renames[col] = new_col

        for col in meta.primary_keys:
            if col not in df:
                print('WARNING: primary key %s not in columns' % col)
                continue
            renames[col] = '[idx] %s' % col

        if renames:
            df = df.rename(renames)

        out = ''
        if print_dimensions:
            out += 'Dimensions:\n%s\n' % '\n'.join('  %d. %s' % (idx + 1, dim) for idx, dim in enumerate(print_dimensions))
        out += df._df.as_str()
        return out

    def __rich_repr__(self) -> RichReprResult:
        col_repr = []
        for col in self.columns:
            col_parts = [col]
            if col in self._units:
                col_parts.append(f'({self._units[col]})')
            if col in self._primary_keys:
                col_parts.append('<idx>')
            col_repr.append(' '.join(col_parts))

        yield 'columns', col_repr

    def print(self):
        from rich.console import Console
        from rich.table import Table

        console = Console()
        table = Table()
        for col in self.columns:
            col_newlines = col.replace('@', '\n').replace(':', ':\n')
            table.add_column(col_newlines)
        for row in self.iter_rows():
            vals = []
            for val in row:
                if isinstance(val, float | int):
                    vals.append(str(val))
                else:
                    vals.append(val)
            table.add_row(*vals)
        console.print(table)

    def select_category(
        self,
        dimension: str,
        category: str | None = None,
        category_number: int | None = None,
        baseline_year: int | None = None,
        baseline_year_level: Quantity | None = None,
        keep_dimension: bool | None = None,
    ) -> PathsDataFrame:
        """
        Select one category of a dimension and further process that.

        The purpose is to choose a hypothesis of scenario among several ones.
        * Give the dimension name (often in the node class).
        * Give the category name (often in a string parameter).
        * Or, give the category as an integer that is used to select from a list of categories.
        * Give the output as such.
        * Or, give the output as a ratio relative to the baseline year value.
        * Or, give the output as a difference to the baseline year level.
        """
        if category_number is not None:
            assert category is None
            category = sorted(self[dimension].unique())[category_number]  # FIXME Improve ordering method
        df = self.filter(pl.col(dimension).eq(category))
        if keep_dimension is not True:
            df = df.drop(dimension)

        if baseline_year is not None:
            df = df.filter(pl.col(YEAR_COLUMN).ge(baseline_year))
            if baseline_year_level is None:  # Assume a relative change
                level = df.filter(pl.col(YEAR_COLUMN).eq(baseline_year))[VALUE_COLUMN][0]
                df = df.with_columns(
                    pl.col(VALUE_COLUMN) / pl.lit(level) - pl.lit(1),
                )
                df = df.clear_unit(VALUE_COLUMN)
                df = df.set_unit(VALUE_COLUMN, 'dimensionless')
            else:
                unit = df.get_unit(VALUE_COLUMN)
                baseline_year_level = baseline_year_level.to(unit)
                df = df.with_columns(pl.col(VALUE_COLUMN) - pl.lit(baseline_year_level.m))
        return df


def validate_ppdf(df: PathsDataFrame):
    for key, val in df._units.items():
        if not isinstance(val, Unit):
            raise TypeError(f'Unit for column {key} is not a Unit: {type(val)}')

    units = list(df._units.keys())
    pks = list(df._primary_keys)
    for col in units + pks:
        if col not in df.columns:
            raise KeyError(f'Column {col} in metadata not found in DF columns')


def to_ppdf(df: pl.DataFrame | PathsDataFrame, meta: DataFrameMeta | None = None) -> PathsDataFrame:
    if isinstance(df, PathsDataFrame) and meta is None:
        validate_ppdf(df)
        return df

    # Preserve explanations if df is already a PathsDataFrame
    source_df = df if isinstance(df, PathsDataFrame) else None

    if meta is None:
        meta = DataFrameMeta(
            units={},
            primary_keys=[],
        )

    pdf = PathsDataFrame._from_pydf(df._df, meta=meta, source_df=source_df)
    validate_ppdf(pdf)
    return pdf


def from_pandas(df: pd.DataFrame) -> PathsDataFrame:
    import pandas as pd
    from pint_pandas import PintType

    dtypes = df.dtypes
    units: dict[str, Unit] = {}
    primary_keys: list[str] = []
    for col, dt in dtypes.items():
        assert isinstance(col, str)
        if isinstance(dt, PintType):
            units[col] = dt.units  # type: ignore
            df[col] = df[col].pint.m

    if isinstance(df.index, pd.MultiIndex):
        primary_keys = [str(x) for x in df.index.names]
    else:
        name = df.index.name
        assert name is not None
        primary_keys = [str(name)]

    pldf = PathsDataFrame(df.reset_index())
    # for col in primary_keys:
    #    if not isinstance(col, str):
    #        raise Exception("Column name is not a string (it is %s)" % type(col))
    pldf._units = units
    pldf._primary_keys = primary_keys
    return pldf


def from_dvc_dataset(ds: DVCDataset):
    assert ds.df is not None
    units: dict[str, Unit] = {}
    if ds.units:
        for col, unit in ds.units.items():
            units[col] = unit_registry.parse_units(unit)
    # ds.index_columns may contain dict-format range-index descriptors from old parquet
    # pandas metadata (e.g. {"kind": "range", "name": "Year", ...}) rather than plain
    # column name strings.  Filter to strings only so DataFrameMeta column matching works.
    raw_keys = ds.index_columns or []
    primary_keys = [k for k in raw_keys if isinstance(k, str)]
    pldf = PathsDataFrame._from_pydf(ds.df._df, meta=DataFrameMeta(units, primary_keys))
    return pldf


if not pl.using_string_cache():
    pl.enable_string_cache()


pl.Config.set_fmt_str_lengths(100)
pl.Config.set_tbl_rows(100)
pl.Config.set_tbl_cols(20)

__ALL__ = ['pl', 'PathsDataFrame', 'DataFrameMeta', 'to_ppdf', 'from_pandas', 'from_dvc_dataset']
