"""The runtime dataset interface the computation reads its inputs through."""

import hashlib
import inspect
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import KW_ONLY, dataclass, field
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Concatenate, Literal, TypedDict

import orjson

from kausal_common.deployment import get_deployment_build_id
from kausal_common.perf.perf_context import PerfKind, estimate_size_bytes

from common import polars as ppl, qualifiers
from nodes.defs.transform_def import (
    TEMPORAL_FILL_KINDS,
    PortTransformOp,
    forecast_from_transformations,
    unit_from_transformations,
    with_forecast_from,
)
from nodes.transforms import PipelineEnv, QualifierSource, apply_port_transformations
from nodes.uncertainty.sample_frames import slice_samples
from nodes.uncertainty.sampling import ActiveSample, AllSamples
from params.param import NumberParameter

if TYPE_CHECKING:
    from rich.repr import RichReprResult

    from kausal_common.perf.perf_context import PerfAttrs, PerfSpanEntry

    from datasets.prepared import PreparedRecipe
    from nodes.context import Context
    from nodes.defs.node_defs import InputDatasetDef
    from nodes.units import Unit


type DatasetMethod[DS: Dataset, **P, R] = Callable[Concatenate[DS, P], R]


def measure_dataset_call[DS: Dataset, **P, R](
    event_name: str,
    *,
    capture_df_result: bool = True,
    capture_df_arg: bool = False,
) -> Callable[[DatasetMethod[DS, P, R]], DatasetMethod[DS, P, R]]:
    def decorator(fn: DatasetMethod[DS, P, R]) -> DatasetMethod[DS, P, R]:
        @wraps(fn)
        def wrapped(self: DS, *args: P.args, **kwargs: P.kwargs) -> R:
            dataset = self
            assert isinstance(dataset, Dataset)
            context = dataset.context
            attrs = dataset.get_span_attrs()
            with context.perf_context.exec_named(
                kind=PerfKind.DATASET,
                id=dataset.id,
                op=event_name.removeprefix('dataset.'),
                attrs=attrs,
            ) as event:
                result = fn(self, *args, **kwargs)
                if capture_df_result:
                    assert isinstance(result, ppl.PathsDataFrame)
                    dataset.set_dataframe_span_attrs(event, result, kind='result')
                if capture_df_arg:
                    df = args[0]
                    assert isinstance(df, ppl.PathsDataFrame)
                    dataset.set_dataframe_span_attrs(event, df, kind='arg')
            return result

        return wrapped

    return decorator


class DatasetKwargs(TypedDict):
    tags: list[str]
    transformations: list[PortTransformOp]


@dataclass
class Dataset(ABC):
    _class_hash: ClassVar[bytes | None] = None

    id: str
    context: Context
    _: KW_ONLY
    tags: list[str] = field(default_factory=list)
    transformations: list[PortTransformOp] = field(default_factory=list)
    """The binding's complete ordered transformation recipe."""
    qualifier_source: QualifierSource | None = None
    """Where the selected values get their qualifiers; None for a dataset that says nothing about them."""
    df: ppl.PathsDataFrame | None = field(init=False, repr=False, default=None)
    df_parameters: tuple[object, ...] | None = field(init=False, repr=False, default=None)
    """The hashes of the parameters `df` was filtered with; see `memoized_df`."""
    hash: bytes | None = field(init=False, repr=False, default=None)

    def __rich_repr__(self) -> RichReprResult:
        yield 'id', self.id
        if self.df is None:
            yield 'df', '<not loaded>'
        else:
            yield 'columns', len(self.df.columns)
            yield 'rows', len(self.df)

    def __post_init__(self):  # noqa: B027
        pass

    def __init_subclass__(cls, **kwargs: Any):
        super().__init_subclass__(**kwargs)
        cls._class_hash = cls.get_class_hash()

    @classmethod
    def kwargs_from_def(cls, ds_def: InputDatasetDef) -> DatasetKwargs:
        return DatasetKwargs(
            tags=ds_def.tags,
            transformations=ds_def.to_transformations(),
        )

    @abstractmethod
    def load_internal(self) -> ppl.PathsDataFrame:
        """
        Load the dataset into a PathsDataFrame.

        This method is only for subclassess to implement. Do not call this directly, call `.get_copy()` instead.
        """
        raise NotImplementedError()

    @abstractmethod
    def hash_data(self) -> dict[str, Any]:
        """Return subclass-specific data to include in the hash."""
        raise NotImplementedError()

    @classmethod
    def get_class_hash(cls) -> bytes:
        h = hashlib.md5(usedforsecurity=False)
        for parent_class in cls.mro():
            if parent_class is object:
                continue
            try:
                class_file = inspect.getfile(parent_class)
            except TypeError:
                continue
            mod_mtime = Path(class_file).stat().st_mtime_ns
            h.update(str(mod_mtime).encode('ascii'))
        return h.digest()

    def calculate_hash(self) -> bytes:
        if self.hash is not None:
            return self.hash
        class_hash = type(self)._class_hash
        if class_hash is None:
            class_hash = type(self).get_class_hash()
            type(self)._class_hash = class_hash
        d = {
            'id': self.id,
            'qualifier_version': qualifiers.QUALIFIER_VERSION,
            'transformations': [op.cache_hash_data(self.context) for op in self.transformations],
        }
        if build_id := get_deployment_build_id():
            d['build_id'] = build_id
        else:
            # Development workers share file mtimes, unlike a process-local namespace.
            # Transformation implementations are versioned by their operation classes.
            d['class_hash'] = class_hash.hex()
        d.update(self.hash_data())
        if (sample := self.sample_hash_data()) is not None:
            d['sample'] = sample
        h = hashlib.md5(orjson.dumps(d, option=orjson.OPT_SORT_KEYS), usedforsecurity=False).digest()
        # Keep the hash only while nothing in it can change. A transformation that reads a
        # parameter (a `filter_column` with `ref`) hashes the parameter's current value, and
        # keeping the first hash served the frame for the first value after it changed.
        if not self.referenced_parameters():
            self.hash = h
        return h

    def uncertain_columns(self) -> frozenset[str]:
        """
        Return the metric columns declared uncertain, whose values change with the active sample.

        Only datasets that carry the declaration (`DatasetMetricMeta.uncertain`) can name any;
        the others are certain.
        """
        return frozenset()

    def sample_hash_data(self) -> dict[str, Any] | None:
        """Return the active sample, for the hash, when it changes this dataset's frame; see `Context.active_sample`."""
        active = self.context.active_sample
        if active is None or not self.uncertain_columns():
            return None
        design = active.design
        index = active.index if isinstance(active, ActiveSample) else 'all'
        return {'size': design.size, 'method': design.method, 'seed': design.seed, 'index': index}

    def forget_sample(self) -> None:
        """Drop the frame and hash kept for the previous sample; `Context.set_active_sample` calls this."""
        self.df = None
        self.df_parameters = None
        self.hash = None

    def referenced_parameters(self) -> list[str]:
        """Ids of the parameters this binding's transformations read."""
        return [param_id for op in self.transformations for param_id in op.referenced_parameters()]

    def _parameter_state(self) -> tuple[object, ...]:
        return tuple(
            self.context.get_parameter(param_id, required=True).calculate_hash() for param_id in self.referenced_parameters()
        )

    def memoized_df(self) -> ppl.PathsDataFrame | None:
        """
        Return the frame `memoize_df` kept, unless a parameter it was filtered with has changed since.

        A transformation that reads a parameter (a `filter_column` with `ref`) makes the processed
        frame depend on the parameter's current value. Keeping the first frame regardless served the
        rows of the first value, e.g. one scenario's values in every scenario.
        """
        if self.df is None or self.df_parameters != self._parameter_state():
            return None
        return self.df

    def memoize_df(self, df: ppl.PathsDataFrame) -> None:
        self.df = df
        self.df_parameters = self._parameter_state()

    def get_cache_key(self) -> str:
        ds_hash = self.calculate_hash().hex()
        return 'ds:%s:%s' % (self.id, ds_hash)

    def get_span_attrs(self) -> PerfAttrs:
        return {
            'dataset.id': self.id,
        }

    def set_dataframe_span_attrs(
        self, event: PerfSpanEntry[Any] | None, df: ppl.PathsDataFrame, kind: Literal['arg', 'result'] | None = None
    ) -> None:
        if event is None:
            return
        midfix = f'{kind}.' if kind is not None else ''
        event.set_attr(f'dataset.{midfix}rows', len(df))
        event.set_attr(f'dataset.{midfix}columns', len(df.columns))
        event.set_attr(f'dataset.{midfix}in_memory.bytes', estimate_size_bytes(df))

    def dvc_source_id(self) -> str | None:
        """Identify an external DVC source, if this binding uses one."""
        return None

    def prepared_recipe(self) -> PreparedRecipe | None:
        """Describe the shareable source prefix, if this source supports one."""
        return None

    def post_process(self, df: ppl.PathsDataFrame) -> ppl.PathsDataFrame:
        """Compatibility entry point for datasets whose whole recipe runs after loading."""
        return self.after_transformations(self.apply_transformations(df))

    def after_transformations(self, df: ppl.PathsDataFrame) -> ppl.PathsDataFrame:
        """Subclass hook for source overlays that run after the binding recipe."""
        return df

    def before_temporal_fill(self, df: ppl.PathsDataFrame) -> ppl.PathsDataFrame:
        """Subclass hook for source overlays that need raw join keys temporal filling may remove."""
        return df

    def transformation_groups_at_temporal_fill(self) -> tuple[list[PortTransformOp], list[PortTransformOp]]:
        """Split the recipe before its first temporal fill operation without reordering it."""
        first_temporal = next(
            (index for index, op in enumerate(self.transformations) if op.kind in TEMPORAL_FILL_KINDS),
            len(self.transformations),
        )
        return self.transformations[:first_temporal], self.transformations[first_temporal:]

    def apply_transformations(
        self,
        df: ppl.PathsDataFrame,
        transformations: list[PortTransformOp] | None = None,
        *,
        metric_column: str | None = None,
    ) -> ppl.PathsDataFrame:
        """Execute a transformation list with this dataset as its source environment."""
        self._refuse_uncertain_parameters(self.transformations if transformations is None else transformations)
        env = PipelineEnv(context=self.context, dataset=self, metric_column=metric_column)
        return apply_port_transformations(df, self.transformations if transformations is None else transformations, env)

    def _refuse_uncertain_parameters(self, transformations: list[PortTransformOp]) -> None:
        """
        Refuse a transformation that reads an uncertain parameter in a run of every sample at once.

        A dataset is processed once for all samples there, so it would read the parameter's
        expectation in every sample without saying so. The reference loop sets the parameter
        per sample and is right.
        """
        param_ids = [param_id for op in transformations for param_id in op.referenced_parameters()]
        if not param_ids or not isinstance(self.context.active_sample, AllSamples):
            return
        for param_id in param_ids:
            param = self.context.get_parameter(param_id, required=True)
            if isinstance(param, NumberParameter) and param.uncertainty is not None:
                raise ValueError(
                    f'Dataset {self.id}: a transformation reads parameter {param_id}, which refers to an '
                    'uncertain variable; that cannot be computed for every sample at once yet'
                )

    @measure_dataset_call('dataset.get')
    def get_copy(self) -> ppl.PathsDataFrame:
        df = self.load_internal()
        if (index := self.context.sample_slice) is not None:
            # A node computed once per sample reads this sample only; see `Context.sample_slice`.
            return slice_samples(df, index)
        return df.copy()


class FilterDatasetKwargs(DatasetKwargs):
    column: str | None
    unit: Unit | None
    forecast_from: int | None


@dataclass
class DatasetWithFilters(Dataset, ABC):
    column: str | None = None
    """
    The metric column this binding selects, or None when it consumes the frame whole.

    Read by the ``select_metric`` operation, which says *where* in the pipeline
    the selection happens.
    """

    unit: Unit | None = None

    # The year from which the time series becomes a forecast
    forecast_from: int | None = None

    @classmethod
    def kwargs_from_def(cls, ds_def: InputDatasetDef) -> FilterDatasetKwargs:
        # A YAML-authored definition carries the legacy flat fields, a DB-backed
        # one carries the pipeline directly. Converting here means there is one
        # execution path, whichever the config source was.
        kwargs = super().kwargs_from_def(ds_def)
        return FilterDatasetKwargs(
            **kwargs,
            column=ds_def.column,
            unit=ds_def.unit if ds_def.transformations is None else unit_from_transformations(kwargs['transformations']),
            forecast_from=(
                ds_def.forecast_from
                if ds_def.transformations is None
                else forecast_from_transformations(kwargs['transformations'])
            ),
        )

    @staticmethod
    def apply_forecast_defaults(kwargs: FilterDatasetKwargs, context: Context, dataset_default: int | None = None) -> None:
        """
        Give a binding that does not say where the forecast begins the year from its dataset or instance.

        The binding's own year wins, then the dataset's, then — when the
        instance opts in with ``forecast_after_maximum_historical_year`` — the
        year after the instance's last historical year: the model's history
        ends there, whatever the data says. A ``Forecast`` column the data
        carries itself still wins over all of them (see ``set_forecast_from``).

        With ``hold_inputs_after_maximum_historical_year`` the instance's year
        also ends the data: values after the last historical year are left out,
        so that an extension holds that year's value (``hold_last_value`` on
        the forecast operation). A binding or dataset with a year of its own
        keeps its values.
        """
        if kwargs['forecast_from'] is not None:
            return
        instance = context.instance
        features = instance.features
        last_historical = instance.maximum_historical_year
        if dataset_default is not None:
            year = dataset_default
            hold = False
        elif last_historical is not None and (
            features.forecast_after_maximum_historical_year or features.hold_inputs_after_maximum_historical_year
        ):
            year = last_historical + 1
            hold = features.hold_inputs_after_maximum_historical_year
        else:
            return
        kwargs['forecast_from'] = year
        kwargs['transformations'] = with_forecast_from(kwargs['transformations'], year, hold_last_value=hold)

    def __rich_repr__(self) -> RichReprResult:
        yield from super().__rich_repr__()
        if self.column is not None:
            yield 'column', self.column
        if self.transformations:
            yield 'transformations', len(self.transformations)

    def pipeline_hash_data(self) -> dict[str, Any]:
        """Return the complete recipe and runtime inputs used to materialize this binding."""
        data: dict[str, Any] = {
            'column': self.column,
            'unit': str(self.unit) if self.unit is not None else None,
            'forecast_from': self.forecast_from,
            'transformations': [op.cache_hash_data(self.context) for op in self.transformations],
        }
        # Only when set, so the cache keys of datasets without qualifiers stay as they were.
        if self.qualifier_source is not None:
            data['qualifiers'] = self.qualifier_source.hash_data()
        return data

    @measure_dataset_call('dataset.filter', capture_df_result=True, capture_df_arg=True)
    def _filter_and_process_df(self, df: ppl.PathsDataFrame, *, prepared_prefix_length: int = 0) -> ppl.PathsDataFrame:
        """Run the binding's transform pipeline over a freshly loaded frame."""
        before_temporal, from_temporal = self.transformation_groups_at_temporal_fill()
        df = self.apply_transformations(df, before_temporal[prepared_prefix_length:], metric_column=self.column)
        df = self.before_temporal_fill(df)
        df = self.apply_transformations(df, from_temporal, metric_column=self.column)
        ppl.validate_ppdf(df)
        return df
