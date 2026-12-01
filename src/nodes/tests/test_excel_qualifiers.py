"""Qualifiers in exported rows must describe those rows, including ungraded values."""

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import polars as pl
import pytest
from openpyxl import Workbook

from common import qualifiers
from common.polars import DataFrameMeta, to_ppdf
from nodes.excel_results import FIXED_COLUMNS_LONG, InstanceResultExcel
from nodes.tests.factories import InstanceFactory
from nodes.units import unit_registry

if TYPE_CHECKING:
    from nodes.node import Node

pytestmark = pytest.mark.django_db


def test_export_projects_reporting_and_missing_assessments_with_source_identity() -> None:
    context = InstanceFactory.create().context
    context.qualifiers = qualifiers.QualifierCatalog((
        *qualifiers.BUILTIN_QUALIFIERS.definitions,
        qualifiers.QualifierDefinition('assessment', qualifiers.Propagation.COVERED_SCORE),
    ))
    frame = to_ppdf(
        pl.DataFrame({'Year': [2020], 'Value': [0.0]}).with_columns(
            qualifiers.make(reported=pl.lit(value=True)).alias('Value__qual')
        ),
        meta=DataFrameMeta(units={'Value': unit_registry.parse_units('MWh/a')}, primary_keys=['Year']),
    )
    frame = qualifiers.with_selected_source(frame, 'node-uuid')
    exported = frame.select(InstanceResultExcel._qualifier_expressions(context, frame)).to_dicts()
    assert exported == [
        {
            'reported.any': True,
            'reported.all': True,
            'assessment.score': None,
            'assessment.coverage': None,
            'sources': 'node-uuid',
        }
    ]


def test_long_export_writes_no_qualifier_struct() -> None:
    context = InstanceFactory.create().context
    meta = DataFrameMeta(units={'Value': unit_registry.parse_units('MWh/a')}, primary_keys=['Year'])
    df = to_ppdf(
        pl.DataFrame({'Year': [2020], 'Value': [1.0], 'Forecast': [False]}).with_columns(
            qualifiers.make(reported=pl.lit(value=True)).alias('Value__qual')
        ),
        meta=meta,
    )
    bdf = to_ppdf(pl.DataFrame({'Year': [2020], 'Value': [2.0]}), meta=meta)
    wb = Workbook()
    sheet = wb.active
    assert sheet is not None
    exporter = InstanceResultExcel(name='test', base_excel_url=None)
    node = cast('Node', SimpleNamespace(id='node'))
    exporter._output_node_long(context, wb, sheet, node, df, bdf, 'Value', FIXED_COLUMNS_LONG, [], [], aseq=False)
    assert list(sheet.values) == [('node', 2020, 'MWh/a', 1.0, 2.0, False)]
