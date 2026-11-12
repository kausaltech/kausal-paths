from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, cast
from uuid import NAMESPACE_URL, uuid4, uuid5

from factory import Factory, LazyAttribute, LazyFunction, RelatedFactory, SelfAttribute, Sequence, SubFactory, post_generation
from factory.django import DjangoModelFactory

from kausal_common.i18n.pydantic import TranslatedString

from datasets.runtime import FixedDataset
from nodes.actions.action import ActionNode
from nodes.actions.simple import AdditiveAction
from nodes.context import Context
from nodes.defs.node_defs import NodeSpec, SimpleConfig
from nodes.defs.port_def import OutputPortDef
from nodes.instance import Instance
from nodes.models import InstanceConfig, NodeConfig, make_empty_instance_spec
from nodes.node import Node
from nodes.scenario import CustomScenario, Scenario, ScenarioKind
from nodes.simple import SimpleNode
from nodes.units import unit_registry
from orgs.models import Organization
from orgs.tests.factories import OrganizationFactory

if TYPE_CHECKING:
    from uuid import UUID

    from factory.builder import Resolver

    from nodes.defs.instance_defs import DatasetRepoSpec


def _port_id(label: str) -> UUID:
    return uuid5(NAMESPACE_URL, f'kausal-paths:test-port:{label}')


class ContextFactory(Factory[Context]):
    class Meta:
        model = Context

    instance: SubFactory[Any, Instance] = SubFactory(
        'nodes.tests.factories.InstanceFactory',
    )
    dataset_repo_spec: DatasetRepoSpec | None = None  # TODO: Set appropriately when we have tests for datasets
    target_year = 2030

    @classmethod
    def create(cls, **kwargs: Any) -> Context:
        return super().create(**kwargs)

    @post_generation
    @staticmethod
    def post(obj: Context, create: bool, extracted, **kwargs) -> None:
        obj.instance.set_context(obj)
        default_scenario = ScenarioFactory.create(identifier='default', kind=ScenarioKind.DEFAULT, all_actions_enabled=True)
        obj.add_scenario(default_scenario)
        obj.activate_scenario(obj.get_default_scenario())


class InstanceFactory(Factory[Instance]):
    class Meta:
        model = Instance

    id = Sequence(lambda i: f'instance{i}')
    name = Sequence(lambda i: f'instance{i}')
    owner = 'owner'
    default_language = 'fi'
    context: RelatedFactory[Any, Context] = RelatedFactory(ContextFactory, 'instance')
    reference_year = 1990
    minimum_historical_year = 2010
    maximum_historical_year = 2018

    # pages: Optional[Dict[str, Page]] = None
    # content_refreshed_at: Optional[datetime] = field(init=False)

    @classmethod
    def create(cls, **kwargs: Any) -> Instance:
        ret = super().create(**kwargs)
        return ret

    @post_generation
    @staticmethod
    def post(obj: Instance, create: bool, extracted, **kwargs) -> None:
        obj.modified_at = datetime.now(UTC) + timedelta(hours=1)


class InstanceConfigFactory(DjangoModelFactory[InstanceConfig]):
    class Meta:
        model = InstanceConfig
        exclude = ('instance',)

    uuid = Sequence(lambda _i: uuid4())
    identifier = Sequence(lambda i: f'ic{i}')
    name = Sequence(lambda i: f'instanceconfig{i}')
    lead_title = 'lead title'
    lead_paragraph = 'Lead paragraph'
    config_source = 'yaml'
    spec = LazyFunction(make_empty_instance_spec)
    instance: SubFactory[str, Instance] = SubFactory(InstanceFactory, id=SelfAttribute('..identifier'))
    organization = SubFactory[Any, Organization](OrganizationFactory)

    @classmethod
    def create(cls, **kwargs: Any) -> InstanceConfig:
        instance = cast('Instance | None', kwargs.get('instance'))
        name = kwargs.pop('name', None)
        if not name:
            assert instance is not None
            name = instance.name

        obj: InstanceConfig = super().create(name=name, **kwargs)
        if instance:
            from nodes.models import test_instance_registry

            instance.config = obj
            # For tests we want to avoid reading a YAML file to configure the Instance
            test_instance_registry[instance.id] = instance

        return obj


class NodeConfigFactory(DjangoModelFactory[NodeConfig]):
    class Meta:
        model = NodeConfig

    instance: SubFactory[Any, InstanceConfig] = SubFactory(InstanceConfigFactory)
    identifier = Sequence(lambda i: f'nodeconfig{i}')
    name = Sequence(lambda i: f'Test node config {i}')
    short_description = 'short description'
    description = 'description'
    spec = LazyFunction(
        lambda: NodeSpec(
            type_config=SimpleConfig(node_class='nodes.simple.SimpleNode'),
            output_ports=[
                OutputPortDef(id=_port_id('default'), unit=unit_registry.parse_units('kt/a'), quantity='emissions', dimensions=[])
            ],
        )
    )


def make_fixed_datasets(node: Resolver[Node]):
    return [
        FixedDataset(
            id='test',
            context=node.context,
            unit=unit_registry.parse_units('kWh'),
            historical=[(2020, 1.23)],
            forecast=[(2021, 2.34)],
            tags=[],
        )
    ]


class NodeFactory(Factory[Node]):
    class Meta:
        model = Node

    id = Sequence(lambda i: f'node{i}')
    context: SubFactory[Any, Context] = SubFactory(ContextFactory)
    name = Sequence(lambda i: TranslatedString(f'Test node {i}', default_language='en'))
    description = TranslatedString('description', default_language='en')
    color = 'pink'
    unit = unit_registry.parse_units('kWh')
    quantity = 'energy'
    goals = [dict(values=[dict(year=2035, value=500)])]
    input_datasets = LazyAttribute(make_fixed_datasets)

    @post_generation
    @staticmethod
    def post(obj: Node, create: bool, extracted, **kwargs) -> None:
        assert obj.context.instance is not None
        obj.context.add_node(obj)
        obj.context.finalize_nodes()


class ActionNodeFactory(NodeFactory):
    class Meta:
        model = ActionNode


class AdditiveActionFactory(ActionNodeFactory):
    class Meta:
        model = AdditiveAction


class SimpleNodeFactory(NodeFactory):
    class Meta:
        model = SimpleNode


class ScenarioFactory[S: Scenario = Scenario](Factory[S]):
    class Meta:
        model = Scenario

    uuid = LazyFunction(uuid4)
    identifier = Sequence(lambda i: f'scenario{i}')
    name = TranslatedString('scenario', default_language='en')
    kind: ScenarioKind | None = None
    all_actions_enabled = False


class CustomScenarioFactory(ScenarioFactory[CustomScenario]):
    class Meta:
        model = CustomScenario

    identifier = Sequence(lambda _: 'custom')
    base_scenario = SubFactory[Any, Scenario](ScenarioFactory)


def register_dimensions(
    ic: InstanceConfig,
    dim_ids: list[str],
    categories: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """
    Populate both spec.dimensions and the ORM Dimension/DimensionScope rows.

    The DB-sourced config loader validates that every dimension referenced
    by InstanceSpec.dimensions exists in the ORM (categories included), so
    tests that assign spec.dimensions must create the matching rows too.
    The solver-backed binding validator likewise rejects transformations
    referencing dimensions the instance does not have.

    Returns the created ``Dimension`` rows by identifier, so a test can
    attach the same dimension to a dataset schema.
    """
    from django.contrib.contenttypes.models import ContentType

    from kausal_common.datasets.models import Dimension, DimensionCategory, DimensionScope

    categories = categories or {}
    assert ic.spec is not None
    ic.spec.dimensions = [
        {
            'id': dim_id,
            'label': dim_id.replace('_', ' ').title(),
            'categories': [{'id': cat_id, 'label': cat_id.title()} for cat_id in categories.get(dim_id, [])],
        }
        for dim_id in dim_ids
    ]
    ic.save(update_fields=['spec'])

    ct = ContentType.objects.get_for_model(ic)
    dimensions: dict[str, Dimension] = {}
    for dim_id in dim_ids:
        dim = Dimension.objects.create(name=dim_id.replace('_', ' ').title())
        DimensionScope.objects.create(dimension=dim, scope_content_type=ct, scope_id=ic.pk, identifier=dim_id)
        for cat_id in categories.get(dim_id, []):
            DimensionCategory.objects.create(dimension=dim, identifier=cat_id, label=cat_id.title())
        dimensions[dim_id] = dim
    return dimensions
