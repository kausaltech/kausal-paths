from __future__ import annotations

import hashlib
import inspect
import os
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, overload

import networkx as nx
import orjson
import rich
from rich.tree import Tree
from sentry_sdk import start_span

from kausal_common.debugging.helpers import hide_from_traceback
from kausal_common.debugging.perf import PerfCounter
from kausal_common.deployment import env_bool
from kausal_common.perf.perf_context import PerfContext, PerfKind, estimate_size_bytes

from paths.const import MODEL_CACHE_OP, MODEL_CALC_OP

from common import base32_crockford, qualifiers
from common.cache import Cache
from datasets.dvc_shapes import dvc_source_shape_is_recorded, record_dvc_source_shape
from datasets.manifests import persisted_manifest
from datasets.prepared import PreparedDatasetStore
from datasets.runtime import DVCDataset, FixedDataset
from frameworks.datasets import load_measure_datapoints
from frameworks.models import FrameworkConfig, MeasureDataPoint
from frameworks.qualifiers import qualifier_catalog_for_instance
from nodes.actions.action import ActionNode
from nodes.exceptions import NodeError, ParameterError
from nodes.node import Node
from nodes.node_cache import NodeHasher
from nodes.uncertainty.sampling import SampleDesign, SampleSelection
from params.param import NumberParameter

from .graph_layout import NodeGraphClassifier, NodeGraphClusterer
from .scenario import ScenarioKind
from .units import unit_registry

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from datetime import datetime
    from types import FrameType
    from uuid import UUID

    import dvc_pandas
    import networkx  # noqa: ICN001
    import polars as pl
    from rich.repr import RichReprResult
    from sentry_sdk.traces import Span

    from kausal_common.perf.perf_context import PerfAttrs, PerfRunContext, PerfSpanEntry

    from common import polars as ppl
    from common.qualifiers import QualifierCatalog
    from datasets.runtime import Dataset
    from nodes.defs.instance_defs import DatasetRepoSpec
    from nodes.explanations import NodeExplanationSystem
    from nodes.shapes import EffectiveShape
    from nodes.uncertainty.variables import UncertainVariableSpec
    from params import Parameter
    from params.storage import SettingStorage

    from .actions.action import ImpactOverview
    from .dimensions import Dimension
    from .instance import Instance
    from .instance_graph import InstanceGraph
    from .normalization import Normalization
    from .scenario import CustomScenario, Scenario
    from .units import CachingUnitRegistry, Unit


@dataclass
class FrameworkConfigData:
    last_modified_at: datetime
    id: int

    @cached_property
    def measure_datapoints(self) -> pl.DataFrame:
        """Raw measure values shared by bindings for this computation context's lifetime."""
        return load_measure_datapoints(self.id)


class Context:
    """
    The main calculation execution context managing nodes, parameters, and scenarios.

    Context manages the entire calculation graph, including nodes, their connections,
    global parameters, scenarios, and datasets. It provides methods for graph
    manipulation, calculation execution, and result management.

    It is initialized by a computation model `Instance`.
    """

    nodes: dict[str, Node]
    """All nodes in the context keyed by the node identifier."""

    datasets: dict[str, Dataset]
    """All datasets in the context keyed by the dataset identifier."""

    db_dataset_dfs: dict[int, ppl.PathsDataFrame]
    """Raw DB-backed dataset dataframes keyed by dataset primary key."""

    dvc_datasets: dict[str, dvc_pandas.Dataset]
    """All the loaded dvc-pandas datasets keyed by the dataset identifier."""

    global_parameters: dict[str, Parameter[Any]]
    """Global parameters not specific to any individual node."""

    node_explanation_system: NodeExplanationSystem | None
    """Explanations and validations for nodes and node graph. Built lazily; read via get_node_explanation_system()."""

    _nes_factory: Callable[[Context], NodeExplanationSystem] | None
    """Deferred builder for the explanation system, installed by the loader."""

    instance_graph: InstanceGraph | None = None
    """
    The structural graph this context was built from, kept by the loader.

    The loader already builds it for every source kind, including the YAML and
    framework paths that ``get_instance_graph`` cannot serve on its own (they
    need the loader's placeholder dataset catalog). Holding it here is the only
    way to reach that graph after construction.
    """

    scenarios: dict[str, Scenario]
    """All scenarios in the context keyed by the scenario identifier."""

    custom_scenario: CustomScenario
    """The custom scenario for the context."""

    options: dict[str, Any]
    """Options for the context."""

    normalizations: dict[str, Normalization]
    """Available normalizations keyed by the normalization identifier.

    A common normalization would be "per capita", where the normalizer
    node is the population node.
    """

    dimensions: dict[str, Dimension]

    shapes: dict[UUID, EffectiveShape]
    """Declared category shapes with their inheritance resolved, keyed by shape UUID."""
    """Global dimensions available for nodes."""

    target_year: int
    """The target year for the most important goals in the computation model."""

    model_end_year: int
    """The end year for the model. This is the last year for which data is computed."""

    sample_size: int
    """Samples in a Monte Carlo run, 0 for none; see `sample_design`."""

    uncertain_variables: dict[str, UncertainVariableSpec]
    """The instance's shared uncertain variables by identifier; see `nodes.uncertainty.variables`."""

    active_sample: SampleSelection | None = None
    """The sample, or all samples at once, a Monte Carlo run computes; None for the deterministic model."""

    sample_slice: int | None = None
    """
    The one sample a node that cannot take sample vectors is being computed for, in an `AllSamples` run.

    While it is set, every node output and dataset a node reads is cut to that sample. See
    `Node.vectorised`.
    """

    unit_registry: CachingUnitRegistry
    """The pint unit registry used for unit parsing, conversion, and formatting."""

    active_scenario: Scenario
    """The active scenario for the context."""

    active_normalization: Normalization | None
    """The currently active normalization."""

    default_normalization: Normalization | None = None
    """The default normalization for the context.

    Will be `None` if no normalization is the default.
    """

    cache: Cache
    """Cache for computation results and datasets."""

    skip_cache: bool = False
    """Can be set to disable caching for the context. Commonly used for debugging."""

    use_prepared_dataset_cache: bool = True
    """Disable independently to measure preparation costs while keeping normal run caching."""

    check_mode: bool = False
    """If set, extra checks will be performed during computation runs."""

    compare_pipeline_compatibility: bool = False
    """If set, the pipeline-compatible nodes will be compared against their pipeline-originated output."""

    tolerate_node_failures: bool = False
    """If set, node computation failures are quarantined (recorded as node status) instead of
    aborting the whole computation.

    Only for draft models in the model editor; the default fail-fast path is unchanged. A snapshot
    with any non-OK node must not be publishable. See ``docs/architecture/fault-tolerance.md``.
    """

    instance: Instance
    """The computation model instance."""

    impact_overviews: list[ImpactOverview]
    """List of action efficiency pairs available for the computation model."""

    setting_storage: SettingStorage | None
    """
    The setting storage for the context.

    This is used to store customized parameter values, the active scenario,
    the active normalization, and other settings.

    Will commonly be SessionStorage when in HTTP request context.
    """

    perf_context: PerfContext[Node]
    """Performance context for the context."""

    perf_run: PerfRunContext[Node] | None = None
    """Performance run context for the current execution run."""

    node_graph: networkx.DiGraph[str]
    """Directed NetworkX graph for the nodes and edges in the model."""

    baseline_values_generated: bool = False
    """If the baseline values have been generated."""

    obj_id: str
    """
    The identifier for the context.

    It is generated randomly and used mostly for logging.
    """

    def __init__(
        self,
        instance: Instance,
        dataset_repo_spec: DatasetRepoSpec | None,
        target_year: int,
        model_end_year: int | None = None,
        sample_size: int = 0,
        uncertain_variables: list[UncertainVariableSpec] | None = None,
    ):
        self.obj_id = base32_crockford.gen_obj_id(id(self))
        self.Action = ActionNode
        self.perf_context = PerfContext(supports_cache=True)
        if env_bool('ENABLE_MODEL_PERF_TRACING', default=False):
            self.perf_context.enabled = True
        self.nodes = {}
        self.datasets = {}
        self.db_dataset_dfs = {}
        self.dvc_datasets = {}
        self.global_parameters = {}
        self.scenarios = {}
        self.target_year = target_year
        self.model_end_year = model_end_year or target_year
        self.unit_registry = unit_registry
        self.dataset_repo_spec = dataset_repo_spec
        self.sample_size = sample_size
        self.uncertain_variables = {variable.id: variable for variable in uncertain_variables or []}
        self.active_sample = None
        # will be set later
        self.instance = None  # type: ignore
        self.active_scenario = None  # type: ignore
        self.custom_scenario = None  # type: ignore
        self.active_normalization = None
        self.impact_overviews = []
        self.dimensions = {}
        self.shapes = {}
        self.options = {}
        self.normalizations = {}
        self.instance = instance
        self.log = self.instance.log.bind(context=self.obj_id, markup=True)
        self.log.debug('Context initialized')
        self.cache = Cache(
            ureg=self.unit_registry,
            redis_url=os.getenv('REDIS_URL'),
            base_logger=self.log,
        )
        self.node_explanation_system = None
        self._nes_factory = None
        if env_bool('DISABLE_PATHS_MODEL_CACHE', default=False):
            self.skip_cache = True

    def __rich_repr__(self) -> RichReprResult:
        yield 'instance', self.instance.id
        yield 'obj_id', self.obj_id

    def __str__(self) -> str:
        instance_id = self.instance.id if self.instance is not None else None  # pyright: ignore[reportUnnecessaryComparison]
        if instance_id is None:
            instance_id = '<unknown>'
        return f'Context(instance={instance_id}, obj_id={self.obj_id})'

    def __repr__(self) -> str:
        return self.__str__()

    @property
    def sample_design(self) -> SampleDesign | None:
        """
        Return how a Monte Carlo run of this model draws its samples, or None when the model has none.

        The seed is fixed, so every run, scenario and process draws the same samples; that is
        what keeps an action's impact (a difference of two scenarios) free of sampling noise.
        """
        if self.sample_size <= 0:
            return None
        return SampleDesign(size=self.sample_size)

    @property
    def uncertain_variables_hash(self) -> str:
        """
        Return a digest of the uncertain variables' distributions and identities.

        They change the samples without changing any deterministic value (a factor keeps the
        expectation), so whatever is keyed by deterministic hashes, such as a cached summary,
        names this too.
        """
        dumped = sorted(
            orjson.dumps(
                {'uuid': str(v.uuid), 'id': v.id, 'distribution': v.distribution.model_dump(mode='json')},
                option=orjson.OPT_SORT_KEYS,
            )
            for v in self.uncertain_variables.values()
        )
        return hashlib.sha256(b'|'.join(dumped)).hexdigest()

    def uncertain_parameters(self) -> list[NumberParameter]:
        """Return the number parameters, global or a node's own, that refer to an uncertain variable."""
        params = [*self.global_parameters.values(), *(p for node in self.nodes.values() for p in node.parameters.values())]
        return [p for p in params if isinstance(p, NumberParameter) and p.uncertainty is not None]

    @contextmanager
    def slicing_samples(self, index: int | None) -> Generator[None]:
        """Set `sample_slice` for the duration of the block, restoring the previous one afterwards."""
        previous = self.sample_slice
        self.sample_slice = index
        try:
            yield
        finally:
            self.sample_slice = previous

    def set_active_sample(self, sample: SampleSelection | None) -> None:
        """
        Compute with ``sample`` (one sample, or `AllSamples`), or with the deterministic values when it is None.

        Only datasets with uncertain metrics and parameters referring to an uncertain variable
        read the sample. Each such dataset drops the frame and hash it kept, and the nodes
        reading it or the parameter are marked modified, which invalidates their hashes and
        those of everything downstream. A node with no uncertain input keeps its
        hash, so its result in the run cache serves every sample.
        """
        if sample == self.active_sample:
            return
        self.active_sample = sample
        for param in self.uncertain_parameters():
            # Its hash names the sample mode (`NumberParameter.calculate_hash`), so its readers'
            # hashes must be worked out again.
            param.notify_change()
        for node in self.nodes.values():
            affected = False
            for dataset in node.input_dataset_instances:
                if dataset.uncertain_columns():
                    dataset.forget_sample()
                    affected = True
            if affected:
                node.hasher.mark_modified()

    @cached_property
    def qualifiers(self) -> QualifierCatalog:
        return qualifier_catalog_for_instance(self.instance.__dict__.get('config'))

    @cached_property
    def instance_hash(self) -> bytes:
        """
        Return the cache identity shared by every node in this context.

        Node results are instance-specific even when the node definition and its
        explicit inputs happen to be identical. In particular, the instance
        timeline affects whether values are historical or forecast. Keep those
        global dependencies in one extensible namespace rather than requiring
        each affected node to declare them separately.
        """
        # Do not access Instance.config through its cached_property here: small
        # standalone runtimes and unit tests intentionally have no database row.
        config = self.instance.__dict__.get('config')
        cache_invalidated_at = config.cache_invalidated_at.isoformat() if config is not None else None
        data = {
            'instance_id': self.instance.id,
            'qualifiers': self.qualifiers.hash_data(),
            'qualifier_version': qualifiers.QUALIFIER_VERSION,
            'instance_uuid': str(config.uuid) if config is not None else None,
            'cache_invalidated_at': cache_invalidated_at,
            'config_mtime_hash': self.instance.config_mtime_hash,
            'timeline': {
                'reference_year': self.instance.reference_year,
                'minimum_historical_year': self.instance.minimum_historical_year,
                'maximum_historical_year': self.instance.maximum_historical_year,
                'target_year': self.target_year,
                'model_end_year': self.model_end_year,
            },
        }
        serialized = orjson.dumps(data, option=orjson.OPT_SORT_KEYS)
        return hashlib.md5(serialized, usedforsecurity=False).digest()

    @contextmanager
    def start_span(self, name: str, op: str | None = None, attributes: PerfAttrs | None = None) -> Generator[Span]:
        hide_from_traceback()
        span_attrs: dict[str, str | int | float | bool] = {}
        if op is not None:
            span_attrs['sentry.op'] = op
        if attributes is not None:
            # Span attributes must be primitives; an unset value is left out rather than sent as null.
            span_attrs.update({key: val for key, val in attributes.items() if val is not None})
        with start_span(name=name, attributes=span_attrs) as span:
            yield span

    @contextmanager
    def start_perf_span(
        self,
        name: str,
        *,
        kind: str,
        id: str,
        op: str,
        attributes: PerfAttrs | None = None,
    ) -> Generator[tuple[Span, PerfSpanEntry[Node] | None]]:
        hide_from_traceback()
        with (
            self.start_span(name=name, op=f'{kind}.{op}', attributes=attributes) as span,
            self.perf_context.exec_named(kind=kind, id=id, op=op, attrs=attributes) as perf_span,
        ):
            yield span, perf_span

    def finalize_nodes(self):
        """
        Finalize the node graph.

        Called when nodes and their connections have been configured.
        """
        g: nx.DiGraph[str] = nx.DiGraph()
        g.add_nodes_from([n.id for n in self.nodes.values()])
        for node in self.nodes.values():
            for output in node.output_nodes:
                g.add_edge(node.id, output.id)
            # An action acting on a node is upstream of that node's (effective) output.
            for hook in node.hook_targets:
                g.add_edge(node.id, hook.target.id)

        if not nx.is_directed_acyclic_graph(g):
            raise Exception('Node graph is not directed (there are loops between nodes)')

        for node in self.nodes.values():
            node.finalize_init()

        self.node_graph = g

        if self.instance.result_excels:
            for excel_res in self.instance.result_excels:
                excel_res.validate_for_instance(self.instance)

    @cached_property
    def node_graph_classifier(self) -> NodeGraphClassifier:
        return NodeGraphClassifier(self)

    @cached_property
    def node_graph_clusterer(self) -> NodeGraphClusterer:
        return NodeGraphClusterer(self)

    @cached_property
    def dataset_repo(self) -> dvc_pandas.Repository:
        """The dvc-pandas dataset repository for the computation model."""
        # Import after kausal_common configures the Polars allocator.
        import dvc_pandas

        if self.dataset_repo_spec is None:
            raise RuntimeError('Dataset repository not set')

        creds = dvc_pandas.RepositoryCredentials(
            git_username=os.getenv('DVC_PANDAS_GIT_USERNAME'),
            git_token=os.getenv('DVC_PANDAS_GIT_TOKEN'),
            git_ssh_public_key_file=os.getenv('DVC_SSH_PUBLIC_KEY_FILE'),
            git_ssh_private_key_file=os.getenv('DVC_SSH_PRIVATE_KEY_FILE'),
        )
        with self.start_perf_span(
            'dvc repo init',
            kind=PerfKind.DATASET_REPO,
            id='dvc',
            op='dvc_repo_init',
        ):
            dataset_repo = dvc_pandas.Repository(
                repo_url=self.dataset_repo_spec.url,
                dvc_remote=self.dataset_repo_spec.dvc_remote,
                repo_credentials=creds,
                # cache_prefix=instance_id
            )
        with self.start_perf_span(
            'dvc repo set target commit',
            kind=PerfKind.DATASET_REPO,
            id='dvc',
            op='dvc_repo_set_commit',
        ):
            dataset_repo.set_target_commit(self.dataset_repo_spec.commit)
        return dataset_repo

    @cached_property
    def dvc_source_manifest(self) -> dvc_pandas.RepositoryManifest | None:
        if self.dataset_repo_spec is None:
            return None
        return persisted_manifest(self.dataset_repo_spec, self.get_all_dvc_dataset_ids(), lambda: self.dataset_repo)

    @cached_property
    def dvc_manifest_loader(self) -> dvc_pandas.DatasetLoader:
        from dvc_pandas import DatasetLoader

        root = os.getenv('DVC_CACHE_DIR')
        return DatasetLoader(cache_root=Path(root) / 'files' / 'md5' if root else None)

    @cached_property
    def prepared_dataset_store(self) -> PreparedDatasetStore:
        return PreparedDatasetStore()

    def ensure_dvc_source_shape(self, ds_id: str) -> None:
        """
        Load a DVC dataset whose shape is not yet recorded, so that loading records it.

        A binding served from the prepared-dataset cache never reads its parquet, so without
        this a source would get no shape, or keep one in an outdated format, for as long as
        its prepared frames last. The load is once per content hash and shape version.
        """
        manifest = self.dvc_source_manifest
        source = manifest.datasets.get(ds_id) if manifest is not None else None
        if source is None or ds_id in self.dvc_datasets or dvc_source_shape_is_recorded(source.content_hash):
            return
        self.load_dvc_dataset(ds_id)

    def load_dvc_dataset(self, ds_id: str) -> dvc_pandas.Dataset:
        """
        Load a DVC dataset into the context.

        If the dataset hasn't yet been loaded, it will be read from the DVC
        repository.
        """

        ds = self.dvc_datasets.get(ds_id)
        if ds is not None:
            with self.perf_context.exec_named(
                kind=PerfKind.DATASET,
                id=ds_id,
                op='dvc.repo_cache_get',
                attrs={
                    'dataset.id': ds_id,
                    'cache.hit': True,
                    'cache.kind': 'context',
                },
            ) as event:
                if event is not None:
                    event.set_attr('dataset.in_memory.bytes', estimate_size_bytes(getattr(ds, 'df', None)))
            return ds

        if self.dataset_repo_spec is None:
            raise RuntimeError('Dataset repository not set')

        manifest = self.dvc_source_manifest
        if manifest is not None and ds_id in manifest.datasets:
            with self.start_perf_span(
                'load dataset: %s' % ds_id,
                kind=PerfKind.DATASET,
                id=ds_id,
                op='dvc.load',
            ):
                ds = self.dvc_manifest_loader.load(manifest.datasets[ds_id])
            self.dvc_datasets[ds_id] = ds
            record_dvc_source_shape(ds)
            return ds

        if not self.dataset_repo.has_dataset(ds_id):
            raise Exception('Dataset %s not found in DVC repo' % ds_id)
        if not self.dataset_repo.is_dataset_cached(ds_id):
            self.log.info("Dataset '%s' not found in DVC cache; loading all datasets" % ds_id)
            self.load_all_dvc_datasets()
        with self.start_perf_span(
            'load dataset: %s' % ds_id,
            kind=PerfKind.DATASET,
            id=ds_id,
            op='dvc.load',
            attributes={
                'dataset.id': ds_id,
                'cache.hit': False,
                'cache.kind': 'context',
            },
        ) as (_, event):
            ds = self.dataset_repo.load_dataset(ds_id)
            if event is not None:
                event.set_attr('dataset.in_memory.bytes', estimate_size_bytes(getattr(ds, 'df', None)))
        self.dvc_datasets[ds_id] = ds
        record_dvc_source_shape(ds)
        return ds

    def get_all_dvc_dataset_ids(self) -> set[str]:
        all_datasets = set()
        for node in self.nodes.values():
            for ds in node.input_dataset_instances:
                if (source_id := ds.dvc_source_id()) is not None:
                    all_datasets.add(source_id)
        return all_datasets

    def warm_dvc_cache(self) -> None:
        """Ensure model DVC inputs are on disk, independently of computation cache hits."""
        identifiers = self.get_all_dvc_dataset_ids()
        if not identifiers:
            return
        manifest = self.dvc_source_manifest
        if manifest is not None:
            self.dvc_manifest_loader.prefetch(list(manifest.datasets.values()))
            return
        repo = self.dataset_repo
        missing = sorted(identifier for identifier in identifiers if not repo.is_dataset_cached(identifier))
        if missing:
            # The public API also deserializes these files; only load missing inputs.
            repo.load_datasets(missing)

    def load_all_dvc_datasets(self):
        """
        Load all the DVC datasets that are needed by the nodes.

        Individual DVC operations can be slow, so loading all the datasets at once
        is generally faster.
        """

        if self.dataset_repo_spec is None:
            raise RuntimeError('Dataset repository not set')

        all_datasets = self.get_all_dvc_dataset_ids()
        with self.start_perf_span(
            'load all datasets',
            kind=PerfKind.DATASET_REPO,
            id='dvc',
            op='load_all',
        ):
            try:
                manifest = self.dvc_source_manifest
                if manifest is not None:
                    self.dvc_manifest_loader.prefetch(list(manifest.datasets.values()))
                else:
                    self.dataset_repo.load_datasets(list(all_datasets))
            except Exception:
                self.log.error('Unable to load DVC datasets: %s' % ', '.join(all_datasets))
                raise
        self.log.debug('All DVC datasets loaded')

    def add_node(self, node: Node):
        """
        Add a node to the context.

        Called only during the initialization phase.
        """

        if node.id in self.nodes:
            raise Exception('Node %s already defined' % (node.id))
        self.nodes[node.id] = node
        # A node hears of a change to the global parameters it reads itself and to those its
        # input datasets filter by. Without the second, a change to a parameter that only picks
        # a dataset row left the node's memoized hash, and so its cached output, in place.
        dataset_param_ids = [param_id for ds in node.input_dataset_instances for param_id in ds.referenced_parameters()]
        for param_id in dict.fromkeys([*node.global_parameters, *dataset_param_ids]):
            if param_id not in self.global_parameters:
                continue
            param = self.global_parameters[param_id]
            param.subscribe_changes(node)

    def get_node(self, id: str) -> Node:
        """
        Get a node from the context.

        Raises:
            KeyError: If the node is not found.

        """
        if id not in self.nodes:
            raise KeyError("Node '%s' not found" % id)
        return self.nodes[id]

    def get_action(self, id: str) -> ActionNode:
        """
        Get an action node from the context.

        Raises:
            TypeError: If the node is not an action node.
            KeyError: If the node is not found.

        """

        node = self.nodes[id]
        if not isinstance(node, self.Action):
            raise TypeError('Node %s is not an action node' % id)
        return node

    def add_global_parameter(self, parameter: Parameter[Any]):
        """
        Add a global parameter to the context.

        Called only during the initialization phase.
        """
        if parameter.local_id in self.global_parameters:
            msg = f'Global parameter {parameter.local_id} already defined'
            raise ParameterError(parameter, msg)
        assert parameter.node is None
        if parameter.context is not None:
            assert parameter.context == self
        else:
            parameter.set_context(self)
        self.global_parameters[parameter.local_id] = parameter

    def add_normalization(self, id: str, norm: Normalization):
        assert id not in self.normalizations
        if norm.spec.default:
            assert not self.default_normalization
            self.default_normalization = norm
        self.normalizations[id] = norm

    def _get_caller_node(self, frame: FrameType) -> Node | None:
        caller_frame: FrameType | None = inspect.getouterframes(frame, 0)[1].frame
        while caller_frame is not None:
            cl = caller_frame.f_locals
            cs = cl.get('self')
            if cs is None:
                return None
            if isinstance(cs, Context):
                caller_frame = caller_frame.f_back
                continue
            if isinstance(cs, Node):
                return cs
            break
        return None

    @overload
    def get_parameter(self, param_id: str, *, required: Literal[True] = True) -> Parameter[Any]: ...

    @overload
    def get_parameter(self, param_id: str, *, required: Literal[False]) -> Parameter[Any] | None: ...

    @overload
    def get_parameter(self, param_id: str, *, required: bool) -> Parameter[Any] | None: ...

    def get_parameter(self, param_id: str, *, required: bool = True) -> Parameter[Any] | None:
        if self.check_mode:
            frame = inspect.currentframe()
            if frame is not None:
                node = self._get_caller_node(frame)
                if node is not None and param_id not in node.global_parameters:
                    raise NodeError(
                        node,
                        "Attempting to access global parameter '%s', but it's not listed in global_parameters" % param_id,
                    )

        param = None
        try:
            node_id, param_name = param_id.split('.', 1)
        except ValueError:
            param = self.global_parameters.get(param_id)
        else:
            if node_id in self.nodes:
                param = self.nodes[node_id].get_parameter(param_name, required=required)
        if param is None and required:
            msg = f'Parameter {param_id} not found'
            raise Exception(msg)
        return param

    def get_parameter_value(self, param_id: str, *, required: bool = True) -> Any:
        param = self.get_parameter(param_id, required=required)
        if param is None:
            return None
        return param.value

    def set_parameter_value(self, param_id: str, value: Any):
        param = self.global_parameters.get(param_id)
        if param is None:
            msg = f'Parameter {param_id} not found'
            raise Exception(msg)
        param.set(value)

    def add_scenario(self, scenario: Scenario):
        if scenario.kind is not None and self.scenario_for(scenario.kind) is not None:
            raise ValueError(f'Scenario {scenario.id} cannot be the {scenario.kind.value} scenario: the role is already held')
        assert scenario.id not in self.scenarios
        scenario._context = self
        self.scenarios[scenario.id] = scenario
        for node in self.nodes.values():
            node.on_scenario_created(scenario)

    def set_custom_scenario(self, scenario: CustomScenario):
        assert self.custom_scenario is None
        self.add_scenario(scenario)
        self.custom_scenario = scenario

    def find_scenario(self, ref: str | UUID) -> Scenario | None:
        """
        Return the scenario a reference names, or None.

        A reference is an identifier or a UUID. `scenarios` is keyed by `Scenario.id`, which
        is the identifier where there is one, so a scenario with both is found by either.
        """
        ref = str(ref)
        scenario = self.scenarios.get(ref)
        if scenario is not None:
            return scenario
        return next((scenario for scenario in self.scenarios.values() if str(scenario.uuid) == ref), None)

    def get_scenario(self, ref: str | UUID) -> Scenario:
        scenario = self.find_scenario(ref)
        if scenario is None:
            raise KeyError(ref)
        return scenario

    def set_option(self, id: Literal['normalizer'], val: Any):
        if id == 'normalizer':
            if val is None:
                self.active_normalization = None
            else:
                if not isinstance(val, str):
                    raise TypeError('Expecting str')
                self.active_normalization = self.normalizations[val]
        else:
            raise KeyError('Unknown option: %s' % id)

    def get_root_nodes(self) -> list[Node]:
        """
        Get a list of all the root nodes.

        Root nodes are the ones that are not acting as inputs to any other nodes.
        """

        all_nodes = self.nodes.values()
        root_nodes = list(filter(lambda node: not node.output_nodes, all_nodes))
        return root_nodes

    def get_outcome_nodes(self) -> list[Node]:
        """
        Get a list of all the outcome nodes.

        Outcome nodes are chosen manually in the model configuration.
        They are meant to be the nodes that are the most important outcomes
        in the model.
        """
        return [node for node in self.nodes.values() if node.is_outcome]

    def activate_scenario(self, scenario: Scenario):
        """
        Activate a scenario.

        Sets the parameter values included in the scenario and marks the scenario as active.
        """
        scenario.activate()
        self.active_scenario = scenario

    def get_default_scenario(self) -> Scenario:
        """
        Get the default scenario.

        The default scenario is the "main" one in the model configuration.

        Raises:
            Exception: If no default scenario is found.

        """
        for scenario in self.scenarios.values():
            if scenario.default:
                return scenario
        raise Exception('No default scenario found')

    def scenario_for(self, kind: ScenarioKind) -> Scenario | None:
        """
        Return the scenario that holds a role, or None when this instance has none.

        The special scenarios are found by their role and never by a literal identifier:
        an identifier is a label, and an instance may have no baseline at all.
        """
        for scenario in self.scenarios.values():
            if scenario.kind == kind:
                return scenario
        return None

    @property
    def baseline_scenario(self) -> Scenario | None:
        return self.scenario_for(ScenarioKind.BASELINE)

    def prefetch_node_cache(self, nodes: list[Node]):
        """
        Prefetch the node cache for a list of nodes.

        This is used to speed up the cache access for a model run by
        attempting to prefetch the cached outputs from the external cache
        (Redis) with one request.
        """
        NodeHasher.prefetch_nodes(context=self, nodes=nodes)

    def generate_baseline_values(self):
        """
        Generate the baseline values for the model.

        Baseline values are the values that are used for the model run.
        """
        if self.baseline_values_generated:
            return
        baseline = self.baseline_scenario
        if baseline is None:
            return
        assert self.active_scenario

        pc = PerfCounter('generate baseline values')
        with self.start_span('Generate baseline values', op=MODEL_CALC_OP), baseline.override(set_active=True):
            self.log.info('Generating baseline values')
            nodes = list(self.nodes.values())
            with self.start_span('Prefetch node cache', op=MODEL_CACHE_OP):
                self.prefetch_node_cache(nodes)
            with self.start_span('Compute baseline values', op=MODEL_CALC_OP):
                for node in nodes:
                    _ = node.get_baseline_values()
        self.log.info('Baseline values generated in %.1f ms' % pc.measure())
        self.baseline_values_generated = True

    def get_all_parameters(self) -> Generator[Parameter[Any]]:
        """Return all the parameters (global and node-specific)."""

        for param in self.global_parameters.values():
            yield param
        for node in self.nodes.values():
            for param in node.get_parameters():
                yield param

    def print_all_parameters(self):
        """Print all the parameters (global and node-specific) together with their values."""

        for param in self.get_all_parameters():
            print('%s: %s' % (param.global_id, param.value))

    def pull_datasets(self):
        """
        Pull the datasets from the DVC repository.

        This is used to update the datasets to the latest version.

        Returns:
            str: The commit ID of the updated datasets.

        """
        if self.dataset_repo_spec is None:
            raise RuntimeError('Dataset repository not set for instance %s' % self.instance.id)
        self.dataset_repo.set_target_commit(None)
        self.dataset_repo.pull_datasets()
        commit_id = self.dataset_repo.commit_id
        self.dataset_repo.set_target_commit(commit_id)
        self.instance.update_dataset_repo_commit(commit_id)
        self.dataset_repo_spec = self.dataset_repo_spec.model_copy(update={'commit': commit_id})
        self.__dict__.pop('dvc_source_manifest', None)
        self.__dict__.pop('prepared_dataset_store', None)
        self.dvc_datasets.clear()

    def print_graph(self, include_datasets: bool = False) -> None:  # noqa: C901, PLR0915
        visited_nodes: set[Node] = set()
        node_class_cache: dict[type, str] = {}

        def make_node_tree(node: Node, tree: Tree | None = None) -> Tree:  # noqa: C901, PLR0912
            node_color = 'yellow'
            if isinstance(node, self.Action):
                node_color = 'green'
            elif node.quantity == 'emissions':
                node_color = 'magenta'

            node_icon = node.get_icon() or ''
            if node_icon:
                node_icon += ' '

            node_class = type(node)
            node_class_str = node_class_cache.get(node_class)
            if node_class_str is None:
                node_module = node_class.__module__
                module_file = inspect.getabsfile(node_class)
                line_nr = inspect.getsourcelines(node_class)[1]
                link = 'file://%s#%d' % (module_file, line_nr)
                node_class_str = f'[link={link}][grey50]{node_module}.[grey70]{node_class.__name__}[/link]'
                node_class_cache[node_class] = node_class_str

            metrics = ', '.join([f'{m.quantity} [#a63fa4]{m.unit}[orchid]' for m in node.output_metrics.values()])
            unit_quantity = f'({metrics})'
            node_id = node.id
            if node.config_location is not None:
                url = 'file://%s#%d' % (node.config_location['file_path'], node.config_location['line'])
                node_name = f'[link={url}]{node.name}[/link]'
                node_id = f'[link={url}]{node_id}[/link]'
            else:
                node_name = str(node.name)
            node_str = f'{node_icon}[{node_color}]{node_id}[/] [light_sea_green]{node_name}[/]'
            node_str += f' [orchid]{unit_quantity}[/] {node_class_str}'
            if include_datasets:
                for ds in node.input_dataset_instances:
                    if isinstance(ds, FixedDataset):
                        ds_icon = '⌨'
                    elif isinstance(ds, DVCDataset):
                        ds_icon = '🐼'
                    else:
                        ds_icon = '❓'
                    node_str += '\n  %s %s (%s)' % (ds_icon, ds.id, ', '.join(ds.get_copy().columns))
            if tree is None:
                branch = Tree(node_str)
            else:
                branch = tree.add(node_str)
            if node not in visited_nodes:
                for in_node in node.input_nodes:
                    make_node_tree(in_node, branch)
                visited_nodes.add(node)
            return branch

        tree = Tree('Nodes')
        all_nodes = self.nodes.values()
        root_nodes = list(filter(lambda node: not node.output_nodes, all_nodes))
        for node in root_nodes:
            tree = make_node_tree(node, tree)
            rich.print(tree)

    def summarize_graph(self):
        """Summarize the graph by printing the nodes with their properties."""

        for node in self.nodes.values():
            if node.unit is not None:
                unit_str = 'unit=%s  quantity=%s' % (str(node.unit), str(node.quantity))
            else:
                unit_str = ''
            print(
                'id="%s"  nr_inputs=%s  nr_outputs=%s  type=%s%s'
                % (
                    node.id,
                    len(node.input_nodes),
                    len(node.output_nodes),
                    type(node).__name__,
                    unit_str,
                ),
            )

    def describe_unit(self, unit: Unit) -> dict[str, str]:
        formats = dict(
            short='~P',
            long='P',
            html_short='~H',
            html_long='H',
        )
        return {k: self.unit_registry.formatter.format_unit_babel(unit) for k, _ in formats.items()}

    def get_actions(self) -> list[ActionNode]:
        """Get a list of all the action nodes in the context."""
        return [n for n in self.nodes.values() if isinstance(n, ActionNode)]

    def warning(self, msg: Any, *args, depth: int = 0, **kwargs) -> None:
        self.instance.warning(msg, *args, depth=depth + 1, **kwargs)

    def get_node_explanation_system(self) -> NodeExplanationSystem | None:
        """Return the explanation system, building it on first use."""
        if self.node_explanation_system is None and self._nes_factory is not None:
            self.node_explanation_system = self._nes_factory(self)
        return self.node_explanation_system

    @cached_property
    def framework_config_data(self) -> FrameworkConfigData | None:
        ic = self.instance.config
        if ic is None:
            # Standalone YAML tooling; no InstanceConfig means no FrameworkConfig either.
            return None
        fwc = FrameworkConfig.objects.filter(instance_config__uuid=ic.uuid).values_list('last_modified_at', 'id').first()
        if fwc is None:
            return None
        return FrameworkConfigData(last_modified_at=fwc[0], id=fwc[1])

    @cached_property
    def measure_datapoint_years(self) -> list[int] | None:
        """Years with framework measure datapoints, or None when not framework-configured."""
        fwd = self.framework_config_data
        if fwd is None:
            return None
        years = (
            MeasureDataPoint.objects
            .filter(measure__framework_config_id=fwd.id, value__isnull=False)
            .order_by()
            .values_list('year', flat=True)
            .distinct('year')
        )
        return sorted(years)

    @contextmanager
    def run(self):
        previous_aggregate_only = self.perf_context.aggregate_only
        try:
            with ExitStack() as stack:
                span = stack.enter_context(
                    self.start_span(
                        'context run',
                        op=MODEL_CALC_OP,
                        attributes=dict(instance_id=self.instance.id, context_id=self.obj_id),
                    )
                )
                sampled = span.sampled is True
                self.perf_context.aggregate_only = sampled and not self.perf_context.enabled
                stack.enter_context(self.cache)
                self.perf_run = stack.enter_context(self.perf_context)
                yield
                if sampled:
                    span.set_attribute('model.perf', orjson.dumps(self.perf_run.operation_breakdown()).decode())
        finally:
            self.perf_run = None
            self.perf_context.aggregate_only = previous_aggregate_only

    def clean(self):
        for param in self.get_all_parameters():
            param._context = None
            param._node = None
            param._subscription_nodes = []
            param._subscription_params = []
        for node in self.nodes.values():
            node.context = None  # type: ignore
            node.edges = []
            node.output_metrics = {}
            if node.db_obj is not None:
                node.db_obj._node = None
            node.db_obj = None
            node.parameters = {}
        self.nodes = {}
        self.global_parameters = {}
        for scenario in self.scenarios.values():
            scenario._context = None
        self.custom_scenario = None  # type: ignore
        self.setting_storage = None
        self.active_scenario = None  # type: ignore
        self.normalizations = {}
        self.active_normalization = None
        self.default_normalization = None
        self.scenarios = {}
        self.datasets = {}
        self.dvc_datasets = {}
        self.__dict__.pop('prepared_dataset_store', None)
        self.__dict__.pop('dvc_source_manifest', None)
        self.instance = None  # type: ignore
