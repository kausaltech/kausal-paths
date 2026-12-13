from __future__ import annotations

import importlib
import inspect
import pkgutil
from functools import cache
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import Field, TypeAdapter

from params.global_params import (
    BoolGlobalParameter,
    GlobalParameter,
    NumberGlobalParameter,
    StringGlobalParameter,
)

from . import base as param_base, param as typed_params
from .base import Parameter

if TYPE_CHECKING:
    from collections.abc import Mapping


def translation_to_param(translation: type[GlobalParameter]) -> Parameter:
    from params.param import BoolParameter, NumberParameter, StringParameter

    if issubclass(translation, NumberGlobalParameter):
        return NumberParameter(local_id=translation.id, label=translation.name)
    if issubclass(translation, StringGlobalParameter):
        return StringParameter(local_id=translation.id, label=translation.name)
    if issubclass(translation, BoolGlobalParameter):
        return BoolParameter(local_id=translation.id, label=translation.name)
    raise ValueError(f'Unknown parameter translation type: {translation}')


SKIP_MODULES = ('discover', 'param', 'schema')


@cache
def discover_global_parameters() -> dict[str, Parameter]:
    """Discover all the supported parameter classes by iterating through package modules."""

    this_pkg = __package__
    this_path = Path(__file__).parent
    pkgs = list(pkgutil.iter_modules([str(this_path)], prefix='%s.' % this_pkg))
    nodes = find_spec('nodes.actions')
    assert nodes is not None
    assert nodes.submodule_search_locations
    pkgs.extend(pkgutil.iter_modules(nodes.submodule_search_locations, prefix='nodes.actions.'))

    all_params: dict[str, Parameter] = {}

    both_bases = param_base.__dict__ | typed_params.__dict__
    base_classes = {x for x in both_bases.values() if inspect.isclass(x) and issubclass(x, Parameter)}

    for p in pkgs:
        if p.name in ['%s.%s' % (this_pkg, m) for m in SKIP_MODULES]:
            continue

        parts = p.name.split('.')
        if len(parts) < 2 or not (parts[-1].endswith('param') or parts[-1].endswith('params')):
            continue

        mod = importlib.import_module(p.name)
        for attr in mod.__dict__.values():
            if not inspect.isclass(attr):
                continue
            if not issubclass(attr, (Parameter, GlobalParameter)):
                continue
            if attr in base_classes:
                continue
            param_id: str | None = getattr(attr, 'id', None)
            if param_id is None:
                continue

            if param_id in all_params:
                raise Exception('Module %s has duplicated parameter id: %s' % (p.name, param_id))
            assert issubclass(attr, GlobalParameter)
            param = translation_to_param(attr)
            all_params[param_id] = param

    return all_params


@cache
def get_parameter_type_union():
    from typing import Union  # pyright: ignore[reportDeprecated]

    from .registry import param_type_registry

    discover_global_parameters()
    return Union[tuple(param_type_registry)]  # noqa: UP007  # pyright: ignore[reportDeprecated]


@cache
def get_parameter_pydantic_annotation():
    return Annotated[get_parameter_type_union(), Field(discriminator='type')]


type AnyParameter = get_parameter_pydantic_annotation()  # type: ignore[valid-type]


DECLARABLE_PARAMETER_TYPES = frozenset({'bool', 'number', 'string', 'dimension_category'})
"""The types a node may declare itself. A plain choice needs its choices' labels parsed, so it waits."""


def declared_parameter_prototype(param_id: str, config: Mapping[str, Any]) -> Parameter:
    """
    Return the prototype of a parameter that a node declares itself, rather than its class.

    Only a formula node whose config sets `declares_parameters` may do this. The declaration names the type, and
    a category parameter its dimension; the caller then merges the rest of the declaration over
    the prototype, as it does over a class's own parameter.
    """
    param_type = config.get('type')
    if param_type not in DECLARABLE_PARAMETER_TYPES:
        allowed = ', '.join(sorted(DECLARABLE_PARAMETER_TYPES))
        msg = f'Parameter {param_id} is not defined by the node class, so it needs a `type`: one of {allowed}'
        raise ValueError(msg)
    shape = {'local_id': param_id, 'type': param_type}
    if 'dimension' in config:
        shape['dimension'] = config['dimension']
    return TypeAdapter(AnyParameter).validate_python(shape)
