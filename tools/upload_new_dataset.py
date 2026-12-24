# ruff: noqa: INP001  # tools/ is an implicit namespace package by design; run with `-m`.
from __future__ import annotations

import argparse
import os
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import django

from dotenv import load_dotenv

# Set the Django settings module
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'paths.settings')

# Configure Django (must happen before polars is imported via dvc_pandas)
django.setup()

# import chardet
import dvc_pandas  # noqa: E402
import polars as pl  # noqa: E402
from dvc_pandas import Dataset, DatasetMeta, Repository  # noqa: E402

from kausal_common.i18n.pydantic import TranslatedString  # noqa: E402

from common import polars as ppl  # noqa: E402
from datasets.dvc_distributions import (  # noqa: E402
    DVCDistributionError,
    distributed_metric,
    distribution_column,
    read_distributions,
)
from nodes.constants import (  # noqa: E402
    COMMENT_SEPARATOR,
    DATASET_NAME_SEPARATOR,
    RESERVED_ROW_COLUMNS,
    SOURCE_NAME_SEPARATOR,
    SOURCE_TARGET_DATA_POINT,
    SOURCE_TARGET_DATASET,
    SOURCE_TARGETS,
    VALUE_COLUMN,
    YEAR_COLUMN,
)
from nodes.node import NodeMetric  # noqa: E402
from nodes.units import unit_registry  # noqa: E402
from tools.instance_support import get_context  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import Iterable

    from nodes.context import Context


DISTRIBUTION_INPUT_COLUMN = 'Distribution'
"""
The optional input column holding a row's distribution as JSON; see `datasets.dvc_distributions`.

Each row of the long format is one cell, so its distribution goes on the same row. The upload
pivots it into a ``<metric>__dist`` column beside the metric's values.
"""


def _node_metric_unit_str(m: NodeMetric) -> str:
    """Return unit as string for a NodeMetric (unit may be parsed Unit or default_unit string)."""
    u = getattr(m, 'unit', None) or getattr(m, 'default_unit', '')
    return str(u) if u else ''


def _node_metric_label_dict(m: NodeMetric) -> dict[str, str]:
    lab = m.label
    if lab is None:
        return {}
    if isinstance(lab, TranslatedString):
        return dict(lab.i18n)
    if isinstance(lab, dict):
        return {str(k): str(v) for k, v in lab.items()}
    return {}


def node_metric_to_metadata_dict(m: NodeMetric) -> dict[str, Any]:
    """Serialize NodeMetric for DVC metadata (id, column_id, quantity, unit, label)."""
    return {
        'id': m.id,
        'column_id': getattr(m, 'column_id', None) or m.id,
        'quantity': m.quantity,
        'unit': _node_metric_unit_str(m),
        'label': _node_metric_label_dict(m),
    }


def to_snake_case(string: str) -> str:
    """Convert a string to snake_case."""
    s = string.replace('-', ' ').replace('ä', 'a').replace('ö', 'o').lower().replace(' ', '_')
    s = re.sub(r'[^a-z0-9_]', '', s)
    s = re.sub(r'_+', '_', s)

    return s


def load_data(file_path: str, separator: str, encoding: str) -> pl.DataFrame:
    """Load CSV data from file."""
    # return pl.read_csv(file_path, separator=separator, infer_schema_length=1000)

    try:
        print(f'trying {encoding}')
        # infer_schema_length=0 reads every column as String, preventing polars from
        # coercing zero-padded codes (AGS, district) to integers and stripping their
        # leading zeros. Explicit casts downstream (Year → Int64, Value → Float64) handle
        # all required type conversions.
        return pl.read_csv(file_path, separator=separator, infer_schema_length=0, encoding=encoding)
    except pl.exceptions.ComputeError as e:
        print(f'encooding {encoding} failed.')
        print(e)

    raise Exception(f'Could not read {file_path} with any encoding')


def validate_required_columns(df: pl.DataFrame) -> None:
    """Validate that required columns exist in the dataframe."""
    required_columns = ['Quantity', 'Unit']
    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        raise ValueError(f'Missing required columns: {", ".join(missing_columns)}')

    # 'Description' and 'Comment' are not interchangeable and must not coexist:
    # clean_dataframe() drops 'Description' before the DVC write (its text survives only
    # as the dataset-level description), so per-row Description prose would be silently
    # lost while 'Comment' rides through. Fail here rather than discard data quietly.
    comment_columns = [col for col in df.columns if col.lower() in ('comment', 'description')]
    if len(comment_columns) > 1:
        raise ValueError(
            f'Both {" and ".join(comment_columns)} are present. Use "Comment" only: per-row '
            f'"Description" text is not written to DVC. Join several notes with '
            f'COMMENT_SEPARATOR ({COMMENT_SEPARATOR!r}) in one "Comment" cell.'
        )


def determine_metric_column(df: pl.DataFrame) -> str:
    """Determine which column to use for metrics."""
    if 'Metric' in df.columns:
        return 'Metric'  # backward compatibility
    if 'Quantity' in df.columns:
        return 'Quantity'
    raise ValueError("No metric column found. DataFrame must contain 'Metric' or 'Quantity' column.")


def create_metric_col(df: pl.DataFrame, metric_col: str) -> pl.DataFrame:
    """
    Create metric labels from metric and quantity.

    Uses the simplest combination of columns that maintains uniqueness.
    """
    # Get the full unique count with all columns
    if metric_col == 'Quantity':
        df = df.with_columns(pl.col('Quantity').alias('Metric'))
    elif metric_col != 'Metric':
        df.rename({metric_col: 'Metric'})
    unique_metrics = df.select(['Metric', 'Quantity', 'Unit']).unique()
    len_ms = len(unique_metrics)
    len_m_names = len(df.select('Metric').unique())
    if len_ms != len_m_names:
        print(unique_metrics.filter(pl.col(metric_col).is_duplicated()).sort(pl.col(metric_col)))
        raise ValueError(f'Column {metric_col} has {len_m_names} names but there are {len_ms} unique metrics.')

    df = df.with_columns(pl.col('Metric').alias('metric_col'))

    return df


def split_by_dataset(df: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Split the dataframe into separate dataframes by Dataset."""
    d = 'Dataset'
    if d not in df.columns:
        raise ValueError(f"Argument 'dataset' must be defined unless you use dataset names from column '{d}'.")

    datasets = {}
    for part in df.partition_by(d, maintain_order=True):
        name = part[d][0]
        if name is not None:
            part_df = part.drop(d)
            datasets[name] = part_df
            print(f'Created dataset for dataset: {name} with {len(part_df)} rows')

    return datasets


def extract_units(df: pl.DataFrame) -> dict[str, str]:
    """Extract units from the dataframe using metric labels."""
    units = {}

    # Use the already created metric labels
    unique_metrics = df.select(['metric_col', 'Unit']).unique()

    for row in unique_metrics.iter_rows(named=True):
        metric_col = row['metric_col']
        unit = row['Unit']

        if metric_col and unit:
            units[metric_col] = unit

    return units


def extract_units_from_row(df: pl.DataFrame) -> tuple[dict[str, str], pl.DataFrame]:
    """Extract units from the first row if it contains only strings, otherwise treat as data."""
    units: dict[str, str] = {}

    if df.height == 0:
        return units, df

    first_row = df.row(0, named=True)

    # Check if the first row contains any numeric values, i.e. is data row
    has_numeric = False
    for value in first_row.values():
        if value is not None:
            try:
                float(value)
                has_numeric = True
                break
            except ValueError, TypeError:
                continue
    if has_numeric:
        return units, df
    for col_name, unit_value in first_row.items():
        if unit_value is not None and str(unit_value).strip():
            units[col_name] = str(unit_value).strip()

    df_cleaned = df.slice(1)
    df_cleaned = df_cleaned.with_columns([pl.col(col).cast(pl.Float64, strict=False) for col in units.keys()])
    return units, df_cleaned


def extract_description(df: pl.DataFrame) -> str | None:
    """Extract description from the dataframe."""
    description = None  # FIXME Does not show up in admin UI.
    if 'Description' in df.columns:
        descriptions = []
        rows_with_description = df.filter(pl.col('Description').is_not_null())

        for row_idx in range(len(rows_with_description)):
            row = rows_with_description.row(row_idx, named=True)

            parts = []
            if row.get('Metric'):
                parts.append(row['Metric'])
            elif row.get('metric_col'):
                parts.append(row['metric_col'])

            # Add values from dimension columns
            for col in df.columns:
                if (
                    (df[col].dtype == pl.Utf8 or df[col].dtype == pl.String)
                    and (col not in ['metric_col', 'Unit', 'Value', 'Description', 'Quantity', 'Year'])
                    and (row.get(col))
                ):
                    parts.append(f'{col}: {row[col]}')  # noqa: PERF401

            if row['Description']:
                parts.append(row['Description'])

            if parts:
                descriptions.append(' - '.join(parts))

        if descriptions:
            description = '<br/>'.join(descriptions)
    return description


# RESERVED_ROW_COLUMNS (imported above) names the columns that ride through to DVC as
# literal per-row values but must never be treated as dimension/index columns: they are
# read back by load_dvc_dataset into DataSource/DataPointComment links, and dropped again
# by DVCDataset on load so that DVC and the database yield the same frame.


REGISTRY_MAPPED_COLUMNS = frozenset({'Name', 'Authority', 'URL', 'Description', 'Edition', 'Target', 'Datasets'})
"""Registry columns this reader understands; every other column is folded into Description."""


@dataclass
class SourceRegistryEntry:
    """One row of the sources registry CSV, resolved."""

    fields: dict[str, str | None] = field(default_factory=dict)
    """What goes into the dataset's metadata['sources'] entry, minus 'name'."""

    datasets: frozenset[str] | None = None
    """Datasets this source applies to; None means every dataset in the run."""

    @property
    def target(self) -> str:
        return self.fields.get('target') or SOURCE_TARGET_DATA_POINT

    def applies_to(self, dataset_name: str | None, dvc_path: str | None = None) -> bool:
        """
        Tell whether this source belongs in `dataset_name`'s metadata.

        A 'Datasets' entry may be spelled either way round, and both are matched:

        * the **leaf name**, as the input CSV's 'Dataset' column spells it
          (``emissionsfaktoren_endenergie``);
        * the **full DVC identifier** the run writes to (``de/emissionsfaktoren_endenergie``),
          which is what `dvc_path` carries.

        Prefer the full identifier when writing a registry. Leaf names repeat across
        namespaces -- six of the BISKO names exist in both ``de/`` and ``kommune/`` -- so a
        bare leaf restriction cannot say which of the two it means, and would attach a
        source describing the national factor table to a city's editable copy of it.

        A run that produces a single dataset and names neither passes ``None`` for both --
        there is nothing to choose between, so the restriction is moot and every
        dataset-level source applies.
        """
        if self.datasets is None or (dataset_name is None and dvc_path is None):
            return True
        return bool(self.datasets & {n for n in (dataset_name, dvc_path) if n is not None})


def _unregistered_source_fields() -> dict[str, str | None]:
    """Metadata for a source cited by a 'Source' cell but absent from the registry (or with no registry at all)."""
    return {'authority': None, 'url': None, 'description': None, 'edition': None, 'target': SOURCE_TARGET_DATA_POINT}


DATASET_ATTRIBUTE_KEYS = {
    'Name': 'name',
    'ForecastFrom': 'forecast_from',
    'TimeResolution': 'time_resolution',
    'IsEditable': 'is_editable',
}
"""Sidecar column -> the key it takes in metadata['dataset']. See docs/dataset-round-trip.md §4."""


def load_dataset_attributes(path: str, dataset_name: str | None) -> dict[str, Any] | None:
    """
    Read the dataset-level sidecar written by `export_dataset`.

    Facts the dataset can only have one of -- its forecast boundary, its time resolution,
    whether it is editable -- have no place in a table whose rows are values, so they
    travel beside it and land in `metadata['dataset']`. A file may describe several
    datasets, keyed by the same `Dataset` column the data file uses.

    Returns None when the file says nothing about this dataset, which is not an error: a
    missing key means "unchanged", exactly as a missing `target` means data_point.
    """
    df = pl.read_csv(path, infer_schema_length=0)
    if 'Dataset' not in df.columns:
        raise ValueError(f"Dataset attribute file '{path}' must have a 'Dataset' column.")
    rows = [r for r in df.iter_rows(named=True) if dataset_name is None or r.get('Dataset') == dataset_name]
    if not rows:
        return None
    if len(rows) > 1:
        raise ValueError(f"Dataset attribute file '{path}' has {len(rows)} rows for dataset '{dataset_name}'; expected one.")

    row = rows[0]
    attributes: dict[str, Any] = {}
    for column, key in DATASET_ATTRIBUTE_KEYS.items():
        raw = (row.get(column) or '').strip()
        if not raw:
            continue
        if key == 'forecast_from':
            attributes[key] = int(raw)
        elif key == 'is_editable':
            attributes[key] = raw.lower() not in ('false', '0', 'no')
        else:
            attributes[key] = raw
    return attributes or None


def load_sources_registry(path: str) -> dict[str, SourceRegistryEntry]:
    """
    Load a data source registry CSV: one row per unique source, keyed by 'Name'.

    Columns 'Authority', 'URL', 'Description' and 'Edition' map directly onto DataSource
    fields. Any other column (e.g. Arup's 'Format', 'Licensing', 'RAG Rating') isn't
    modeled by DataSource, so it's folded into the end of 'Description' as labeled text
    rather than silently dropped -- which is exactly why 'Target' and 'Datasets' have to be
    named in REGISTRY_MAPPED_COLUMNS: an unrecognised column becomes description prose.

    'Target' chooses what the reference attaches to (see nodes.constants.SOURCE_TARGETS).
    Not 'Scope': `DataSource.scope` is the instance that owns the source, and a data file's
    'Scope' column is the GHG scope, so the word is taken twice over. The values are:

    * ``data_point`` (the default, and what a registry without the column means) -- the
      source is cited from a row's 'Source' cell and links to that row's data points.
    * ``dataset`` -- the source attaches to the dataset as a whole, cites nothing per row,
      and needs no 'Source' column to exist at all. Any number of sources may do this.

    'Datasets' narrows a dataset-level source to named datasets (DATASET_NAME_SEPARATOR-
    joined, matching the values of the input CSV's 'Dataset' column). Left empty, the
    source applies to every dataset the run produces, which is the common case: a registry
    accompanies one upload of one workbook.
    """
    df = pl.read_csv(path, infer_schema_length=0)
    if 'Name' not in df.columns:
        raise ValueError(f"Sources registry '{path}' must have a 'Name' column.")
    extra_cols = [c for c in df.columns if c not in REGISTRY_MAPPED_COLUMNS]

    registry: dict[str, SourceRegistryEntry] = {}
    for row in df.iter_rows(named=True):
        name = row.get('Name')
        if not name:
            continue
        description_parts = [row['Description']] if row.get('Description') else []
        description_parts += [f'{col}: {row[col]}' for col in extra_cols if row.get(col)]
        # A misspelled target must not fall back to the default: the registry would read as
        # though the source were dataset-level while the import quietly made nothing at all.
        target = (row.get('Target') or SOURCE_TARGET_DATA_POINT).strip()
        if target not in SOURCE_TARGETS:
            raise ValueError(
                f"Source '{name}' in '{path}' has Target '{target}'; expected one of {', '.join(sorted(SOURCE_TARGETS))}."
            )
        datasets = [d.strip() for d in (row.get('Datasets') or '').split(DATASET_NAME_SEPARATOR) if d.strip()]
        if datasets and target != SOURCE_TARGET_DATASET:
            raise ValueError(
                f"Source '{name}' in '{path}' lists Datasets but has Target '{target}'. "
                'Only dataset-targeted sources choose their datasets; a data_point-targeted one '
                'is placed by the Source cells that cite it.'
            )
        registry[name] = SourceRegistryEntry(
            fields={
                'authority': row.get('Authority') or None,
                'url': row.get('URL') or None,
                'description': '; '.join(description_parts) or None,
                'edition': row.get('Edition') or None,
                'target': target,
            },
            datasets=frozenset(datasets) or None,
        )
    return registry


def check_registry_dataset_names(
    registry: dict[str, SourceRegistryEntry] | None,
    dataset_names: Iterable[str],
    namespace: str | None = None,
) -> None:
    """
    Report 'Datasets' restrictions that this run's upload does not reach.

    A restriction that matches nothing is silently inert: the source attaches to nothing and
    the dataset it was meant for imports with no provenance at all. That is worth saying out
    loud, and this says it.

    **It counts rather than raising, and the reason is structural.** A sources registry is one
    file per module, not one per upload -- `bisko_sources.csv` describes 23 datasets that are
    uploaded a few at a time, and the same file is read by `restamp_dataset_sources` for the
    ones that have no generator CSV at all. So on any given run most entries legitimately name
    datasets it does not produce, and "names something not in this run" cannot be told apart
    from "is a typo" without the module's full dataset list, which this command does not have.
    Raising on it made every upload from a module-wide registry fail.

    Naming the misses individually was tried and dropped: the one that looked like a sound
    discriminator -- an entry naming this run's leaf under another namespace, e.g.
    `kommune/emissionsfaktoren_erzeugung` on a run writing `de/` -- is also exactly what a
    correct registry looks like, because the local copy of a factor table is a real dataset
    with the same leaf name. It fired on every `de/` factor upload. A count is what this
    command can say honestly; the question it cannot answer, "which datasets have no
    provenance", is answered by a dry run of the restamp tool, which enumerates the module.

    ``namespace`` is the run's ``--output-dvc``. With it, a restriction written as a full
    identifier (``de/emissionsfaktoren_endenergie``) is matched against the identifier the run
    would actually write, so the two spellings agree -- and a ``de/``-restricted source is
    correctly seen as not applying to a ``kommune/`` run of the same leaf name. Without it
    (the ``--output-csv``-only dry run, which writes nothing) the comparison falls back to
    leaf names, giving up only a distinction the run has not been told enough to draw.
    """
    if not registry:
        return
    leaves = set(dataset_names)
    known = leaves | ({f'{namespace}/{leaf}' for leaf in leaves} if namespace else set())
    inert = 0
    for entry in registry.values():
        declared = entry.datasets or frozenset()
        if not declared:
            continue
        if namespace is None:
            matched = bool({d.rsplit('/', maxsplit=1)[-1] for d in declared} & leaves)
        else:
            matched = bool(declared & known)
        inert += not matched
    if inert:
        print(
            f'{inert} of {len(registry)} registry source(s) name no dataset in this run, which is normal for a '
            'module-wide registry. To see what provenance each dataset actually carries, dry-run '
            'tools.restamp_dataset_sources, which enumerates the whole module.'
        )


def build_sources_metadata(
    df: pl.DataFrame,
    registry: dict[str, SourceRegistryEntry] | None,
    dataset_name: str | None = None,
    dvc_path: str | None = None,
) -> list[dict[str, str | None]] | None:
    """
    Build the DVC metadata['sources'] entry for one dataset.

    A list of {name, authority, url, description, edition, target} dicts, matching the shape
    of the existing metadata['metrics'] list -- NOT a dict keyed by name. dvc_pandas writes
    the whole metadata dict straight to YAML (ruamel), and a long human-readable source name
    used as a YAML mapping *key* can get line-wrapped by the writer, producing YAML that's
    invalid to read back ("could not find expected ':'"). Names are safe as plain *values*,
    just not as keys.

    Two kinds of entry end up in the list:

    * every source cited by this dataset's 'Source' column. A cell may hold several names
      joined by SOURCE_NAME_SEPARATOR when a value was derived from more than one citation
      (see paths-data models/cork/scripts/trace_uuid_sources.py); load_dvc_dataset splits on the same separator
      to create one DatasetSourceReference each.
    * every dataset-level registry source that applies to this dataset. These are why the
      function can no longer return early when there is no 'Source' column: a dataset whose
      provenance is entirely dataset-level has no per-row citations to collect.

    ``target`` is written on every entry, so the reader never has to infer it -- though it
    does default a missing key to data_point, which is what a .dvc file written before
    dataset-level sources existed means.
    """
    registry = registry or {}
    source_col = next((c for c in df.columns if c.lower() == 'source'), None)
    cited: set[str] = set()
    if source_col is not None:
        cells = [c for c in df.select(source_col).unique().to_series().to_list() if c]
        cited = {n for cell in cells for n in cell.split(SOURCE_NAME_SEPARATOR) if n}

    for name in sorted(cited):
        entry = registry.get(name)
        if entry is None:
            if registry:
                warnings.warn(
                    f"Source '{name}' is cited in the data but is not in the sources registry; "
                    'it will be imported with no authority, URL or description.',
                    UserWarning,
                    stacklevel=2,
                )
        elif entry.target != SOURCE_TARGET_DATA_POINT:
            # Both attributions at once would create a dataset-level reference *and* one per
            # row for the same source, which is not a stronger claim, just a duplicated one.
            raise ValueError(
                f"Source '{name}' is registered with Target '{entry.target}' but is also cited by a "
                "'Source' cell. Choose one: drop the citations, or set Target to "
                f'{SOURCE_TARGET_DATA_POINT}.'
            )

    dataset_level = {n for n, e in registry.items() if e.target == SOURCE_TARGET_DATASET and e.applies_to(dataset_name, dvc_path)}
    names = sorted(cited | dataset_level)
    if not names:
        return None
    return [{'name': name, **(registry[name].fields if name in registry else _unregistered_source_fields())} for name in names]


def canonical_metric_column_id(raw: str) -> str:
    """Map a raw metric label to a valid Parquet / NodeMetric column identifier."""
    if raw == VALUE_COLUMN:
        return VALUE_COLUMN
    return to_snake_case(raw)


def canonicalize_metric_column_values(df: pl.DataFrame) -> pl.DataFrame:
    """Replace ``metric_col`` with canonical ids (pivot columns and DVC ``units`` keys match ``NodeMetric``)."""
    df = df.with_columns(pl.col('metric_col').fill_null(VALUE_COLUMN))
    raw_unique = [x for x in df.select('metric_col').unique().to_series().to_list() if x is not None]
    canonical = [canonical_metric_column_id(m) for m in raw_unique]
    if len(canonical) != len(set(canonical)):
        raise ValueError(
            'Two or more metric labels map to the same canonical id after normalization; use distinct source labels.'
        )
    mapping = {m: canonical_metric_column_id(m) for m in raw_unique}
    return df.with_columns(pl.col('metric_col').replace(mapping))


def extract_metrics(df: pl.DataFrame, language: str, units: dict[str, str]) -> list[NodeMetric]:
    """Build NodeMetric instances from metric labels; ``metric_col`` must already be canonicalized."""
    metrics: list[NodeMetric] = []
    unique_metrics = df.select(['metric_col', 'Metric', 'Quantity']).unique()

    for row in unique_metrics.iter_rows(named=True):
        metric_col = row['metric_col']
        metric_name = row['Metric']
        quantity = row['Quantity']

        if metric_name and quantity:
            unit_str = units.get(metric_col, '')
            metrics.append(
                NodeMetric(
                    unit=unit_str,
                    quantity=to_snake_case(quantity),
                    id=metric_col,
                    column_id=metric_col,
                    label=TranslatedString(default_language=language, **{language: metric_name}),
                )
            )

    return metrics


def clean_dataframe(df: pl.DataFrame, keep_empty_cells: bool = False) -> pl.DataFrame:
    """Remove metadata columns and empty columns."""
    # 1. Drop metadata columns that are now in metadata but keep CompoundID
    metadata_columns = ['Unit', 'Description', 'Metric']
    df = df.drop([c for c in metadata_columns if c in df.columns])

    # 2. Drop any columns that are entirely null — single pass over all columns.
    #    An empty template is the one case where an all-null column is the point rather than
    #    noise: every value cell is deliberately blank, and dropping the year column leaves
    #    convert_to_standard_format with nothing to unpivot.
    if not keep_empty_cells:
        all_null = df.select(pl.all().is_null().all()).row(0)
        df = df.drop([col for col, is_null in zip(df.columns, all_null, strict=True) if is_null])

    return df


def convert_to_standard_format(df: pl.DataFrame, keep_empty_cells: bool = False) -> pl.DataFrame:
    """Convert dataframe to standard format with Year column if needed."""
    if 'Year' in df.columns:
        return df.with_columns(pl.col('Year').cast(pl.Int64))

    year_columns = [col for col in df.columns if col.isdigit()]
    if not year_columns:
        raise ValueError('No year columns found and no Year column exists')

    context_columns = [col for col in df.columns if not col.isdigit()]

    # A blank cell normally means "this combination has no data" and is dropped, which is what
    # keeps a sparse wide file from becoming a dense one. In a template it means the opposite:
    # the row is the prompt, and the empty value is what a presence check has to be able to see
    # (BISKO Pruefschritt 1.4 turns on telling a confirmed zero from an untouched cell). Kept
    # behind a flag rather than made the default, because flipping it for every upload would
    # materialise every absent combination in every existing sparse dataset.
    value_is_usable = ~pl.col('Value').is_in(['.', '-'])
    if keep_empty_cells:
        value_is_usable = pl.col('Value').is_null() | value_is_usable
    else:
        value_is_usable = pl.col('Value').is_not_null() & value_is_usable

    return (
        df
        .unpivot(on=year_columns, index=context_columns, variable_name='Year', value_name='Value')
        # Cast to string regardless of source dtype (numeric columns are inferred as Float64
        # by load_data; downstream pivot_by_compound_id casts back to Float64).
        .with_columns(pl.col('Value').cast(pl.Utf8, strict=False))
        .filter(value_is_usable)
        .with_columns(pl.col('Year').cast(pl.Int64))
    )


def pivot_by_compound_id(df: pl.DataFrame) -> pl.DataFrame:
    """Convert dataframe to have metric labels as columns."""
    # Get unique metric labels
    unique_ids = df.select('metric_col').unique().to_series(0).to_list()
    unique_ids = [s for s in unique_ids if s is not None]

    # Get dimension columns (all except those used for pivoting and the value)
    dim_cols = [col for col in df.columns if col not in ['Quantity', 'Value', 'metric_col', DISTRIBUTION_INPUT_COLUMN]]

    # Ensure no null metric labels
    df = df.with_columns(
        pl.when(pl.col('metric_col').is_null()).then(pl.lit('Value')).otherwise(pl.col('metric_col')).alias('metric_col')
    )

    # Pivot to have metric labels as columns
    try:
        df = df.with_columns(pl.col('Value').cast(pl.Float64))
    except ValueError:
        warnings.warn(
            ' '.join(  # noqa: FLY002
                [
                    'Some values could not be converted to float and will be kept as strings.',
                    'This is normal for some datasets that contain non-numeric values.',
                ]
            ),
            UserWarning,
            stacklevel=2,
        )

    # Check for duplicates in the combination of index + pivot columns
    duplicate_check_cols = dim_cols + ['metric_col']
    duplicates_mask = df.select(duplicate_check_cols).is_duplicated()

    if duplicates_mask.any():
        print('Duplicates found:')
        duplicates = df.filter(duplicates_mask)
        print(duplicates)
        print(duplicates.columns)
        raise ValueError('Stopping execution due to unexpected duplicates')

    result_df = df.pivot(values='Value', index=dim_cols, on='metric_col')
    if DISTRIBUTION_INPUT_COLUMN in df.columns:
        result_df = join_distributions(result_df, df, dim_cols)

    return result_df


def join_distributions(result_df: pl.DataFrame, df: pl.DataFrame, dim_cols: list[str]) -> pl.DataFrame:
    """Pivot the rows' distributions into a ``<metric>__dist`` column per metric that has any, beside the values."""
    given = df.filter(pl.col(DISTRIBUTION_INPUT_COLUMN).str.strip_chars().fill_null('') != '')
    if given.height == 0:
        return result_df
    dists = given.pivot(values=DISTRIBUTION_INPUT_COLUMN, index=dim_cols, on='metric_col')
    dists = dists.rename({col: distribution_column(col) for col in dists.columns if col not in dim_cols})
    return result_df.join(dists, on=dim_cols, how='left', nulls_equal=True)


def payload_columns(df: pl.DataFrame, units: dict[str, str]) -> list[str]:
    """Return the metric columns and their ``<metric>__dist`` companions: the columns that are no key."""
    return [*units.keys(), *(col for col in df.columns if distributed_metric(col) in units)]


def with_distribution_expectations(df: pl.DataFrame, units: dict[str, str], dataset_name: str) -> pl.DataFrame:
    """Check the distributions, and fill each value left empty beside one with its expectation."""
    if not any(distributed_metric(col) is not None for col in df.columns):
        return df
    keys = [col for col in df.columns if col not in payload_columns(df, units) and col.lower() not in RESERVED_ROW_COLUMNS]
    frame = ppl.to_ppdf(
        df, ppl.DataFrameMeta(units={m: unit_registry.parse_units(u) for m, u in units.items()}, primary_keys=keys)
    )
    try:
        filled, _ = read_distributions(frame, dataset_name)
    except DVCDistributionError as error:
        raise ValueError(str(error)) from error
    return pl.DataFrame(filled)


def check_for_duplicates(
    df: pl.DataFrame,
    metric_columns: list[str] | None = None,
) -> None:
    """
    Check if the dataframe has duplicate rows by key (dimension columns + Year).

    Duplicates are determined by (Year, dimension columns); differing values
    in metric columns still count as duplicates. If metric_columns is None,
    checks by all columns (legacy: duplicate full rows).
    """
    if metric_columns is None:
        key_columns = df.columns
    else:
        key_columns = [c for c in df.columns if c not in metric_columns]
    if not key_columns:
        return
    dup = df.select(key_columns).is_duplicated()
    if dup.any():
        dups = df.filter(dup)
        print(dups.sort(key_columns))
        dims = [col for col in key_columns if col != YEAR_COLUMN]
        print(dups.select(dims).unique())
        raise ValueError('Dataframe has duplicate rows. Cannot upload to DVC.')
    return


def prepare_for_dvc(df: pl.DataFrame, units: dict[str, str]) -> pl.DataFrame:
    """Prepare dataframe for DVC by standardizing column names."""
    # Standardize column names (except 'Year')
    columns = df.columns
    metrics = list(units.keys())
    # A `<metric>__dist` column keeps its name: snake-casing would collapse the double underscore.
    new_columns = [
        col if col in metrics + ['Year'] or distributed_metric(col) in metrics else to_snake_case(col) for col in columns
    ]

    # Rename columns
    df = df.rename(dict(zip(columns, new_columns, strict=False)))

    # Convert string values in columns to snake case
    # cols = [col for col in new_columns if col not in ['metric']]
    # for col in cols:
    #     if col not in metrics + ['Year']:
    #         if df[col].dtype != pl.Utf8:
    #             print(df)
    #             print(units)
    #             raise ValueError(f"Column {col} does not contain strings.")
    #         print('column to convert', col)
    #         df = df.with_columns(
    #             pl.col(col).map_elements(to_snake_case, return_dtype=pl.Utf8).alias(col)
    #         )

    return df


def convert_names_to_cats(df: pl.DataFrame, context: Context) -> pl.DataFrame:
    """
    Convert dimension columns (those in context.dimensions) from names to category IDs.

    Data columns are left unchanged, and so are the provenance columns (`RESERVED_ROW_COLUMNS`),
    even when the instance has a dimension of the same name: a `Source` column holds source
    names, never categories of a `source` dimension.
    """
    cols = [col for col in df.columns if col.lower() in context.dimensions and col.lower() not in RESERVED_ROW_COLUMNS]
    if not cols:
        return df
    print(f'Converting names to categories for columns: {cols}')
    for col in cols:
        col_low = col.lower()
        df = df.rename({col: col_low})
        df = df.with_columns(context.dimensions[col_low].series_to_ids_pl(df[col_low], allow_null=True))
    return df


def write_dataframe_to_csv(
    df: pl.DataFrame,
    output_path: str | os.PathLike[str],
    verbose: bool = True,
) -> None:
    """Write dataframe to CSV; create parent dirs; optionally print df and path."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(path)
    if verbose:
        print(df)
        print(f'Data saved to {path}')


def save_to_csv(df: pl.DataFrame, file_stem: str, dataset_name: str) -> None:
    """Save dataframe to CSV if a path is provided."""
    if file_stem.upper() not in ['N', 'NONE']:
        dataset_file_path = f'{file_stem}_{to_snake_case(dataset_name)}.csv'
        write_dataframe_to_csv(df, dataset_file_path, verbose=True)


def build_dvc_metadata(
    output_path: str,
    dataset_name: str,
    language: str,
    description: str | None,
    metrics: list[NodeMetric] | None,
    sources: list[dict[str, str | None]] | None,
    dataset_attributes: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    Assemble the `.dvc` metadata block.

    Every key here is optional except the first two, and a reader must treat a missing key
    as "unchanged" rather than as a value -- that is what lets a file written before a key
    existed keep working without being republished. `target` inside `sources` follows the
    same rule, and so does `dataset`.
    """
    metadata: dict[str, Any] = {
        'name': {language: dataset_name},
        'identifier': output_path,
    }
    if description:
        metadata['description'] = {language: description}
    if metrics:
        metadata['metrics'] = [node_metric_to_metadata_dict(m) for m in metrics]
    if sources:
        metadata['sources'] = sources
    if dataset_attributes:
        metadata['dataset'] = dataset_attributes
    return metadata


def push_to_dvc(
    df: pl.DataFrame | ppl.PathsDataFrame,
    output_path: str,
    dataset_name: str,
    description: str | None,
    metrics: list[NodeMetric],
    language: str,
    units: dict[str, str] | None = None,
    index_columns_override: list[str] | None = None,
    sources: list[dict[str, str | None]] | None = None,
    dataset_attributes: dict[str, Any] | None = None,
) -> None:
    """
    Push dataset to DVC repository.

    Uses NodeMetric for metric definitions. Units are taken from the metrics when
    units is None; otherwise the provided units dict is used (e.g. from PathsDataFrame meta).

    When index_columns_override is provided, it replaces the auto-computed index_columns
    (which defaults to all columns not in units). Use this for multi-sector NZC-style flat
    datasets (plain_csv_wide) to explicitly exclude value columns ('Value', 'Unit', 'UUID')
    from the index so that from_dvc_dataset yields the correct primary_keys.

    ``sources`` is the data source registry (see build_sources_metadata) for any 'Source'
    column present in df; it's written to metadata['sources'] and read back by
    load_dvc_dataset to create DataSource/DatasetSourceReference rows.
    """
    if output_path.upper() in ['N', 'NONE']:
        return

    if units is None and metrics:
        units = {(getattr(m, 'column_id', None) or m.id): _node_metric_unit_str(m) for m in metrics}
    if units is None:
        units = {}

    check_for_duplicates(df, metric_columns=payload_columns(df, units))

    # Get index columns (excluding metric value columns, their `__dist` companions and reserved
    # passthrough columns like 'Source'/'Comment', which are read back per-row rather than
    # treated as dimensions)
    if index_columns_override is not None:
        index_columns = index_columns_override
    else:
        payload = payload_columns(df, units)
        index_columns = [col for col in df.columns if col not in payload and col.lower() not in RESERVED_ROW_COLUMNS]

    metadata = build_dvc_metadata(output_path, dataset_name, language, description, metrics, sources, dataset_attributes)

    # Persist index_columns in the .dvc file metadata so the round-trip is lossless.
    # dvc_pandas.Dataset.dvc_metadata does NOT include index_columns, so without this
    # the reading path falls back to parquet pandas-metadata detection, which fails when
    # Year values [0, 1] are stored as a virtual pandas RangeIndex (no physical column).
    metadata['index_columns'] = index_columns

    # Create dataset metadata with index_columns=None so to_parquet() skips set_index().
    # When set_index(['Year']) is called on Year=[0, 1] (or any 0-based consecutive range),
    # pandas stores the index as a virtual RangeIndex — no physical Year column is written
    # to the parquet, making the dataset unusable.  Keeping all columns physical and
    # relying on index_columns in the .dvc metadata (above) is the correct approach.
    meta = DatasetMeta(identifier=output_path, index_columns=None, units=units, metadata=metadata)

    # dvc_pandas.Dataset.to_parquet() calls df.to_pandas() then df.set_index(index_columns).
    # PathsDataFrame.to_pandas() already moves primary_keys into the index, so the columns
    # would be missing and set_index would raise. Pass a plain Polars DataFrame so
    # .to_pandas() keeps all columns and dvc_pandas can do set_index itself.
    df_for_dvc = df
    if hasattr(df, '_df'):
        df_for_dvc = pl.DataFrame._from_pydf(df._df)

    # Create dataset
    ds = Dataset(df_for_dvc, meta=meta)

    # Set up credentials
    creds = dvc_pandas.RepositoryCredentials(
        git_username=os.getenv('DVC_PANDAS_GIT_USERNAME'),
        git_token=os.getenv('DVC_PANDAS_GIT_TOKEN'),
        git_ssh_public_key_file=os.getenv('DVC_SSH_PUBLIC_KEY_FILE'),
        git_ssh_private_key_file=os.getenv('DVC_SSH_PRIVATE_KEY_FILE'),
    )

    # Initialize repository
    repo = Repository(repo_url='https://github.com/kausaltech/dvctest.git', dvc_remote='kausal-s3', repo_credentials=creds)

    # Add timestamp to force update
    import time

    if ds.meta.metadata is None:
        ds.meta.metadata = {}
    ds.meta.metadata['updated_at'] = str(int(time.time()))

    # TODO If pushing fails and you end up having a local commit, you cannot push again.
    # Then, you can just remove the local cache, e.g. rm -rf /Users/jouni/Library/Caches/dvc-pandas/
    # Or push the stranded commit by hand: git -C <cache clone> push origin master.
    # A push the server refuses for one branch fails *silently*: dvc-pandas' Repository.push() calls
    # pygit2's remote.push() with GitRemoteCallbacks, which has no push_update_reference callback,
    # and pygit2 reports a per-branch refusal only through that callback. The upload then prints
    # "Dataset pushed" while the commit exists only in the cache clone, and the next run fails with
    # "Current HEAD is 1 commits ahead". Fix in dvc-pandas: raise from push_update_reference when
    # its message is set, so push_dataset() rolls the local commit back as it does for other errors.
    repo.push_dataset(ds)
    print(f'Dataset pushed to DVC at {output_path}')


def build_dvc_frame(
    df: pl.DataFrame,
    language: str,
    context: Context | None,
    keep_empty_cells: bool = False,
    verbose: bool = True,
    dataset_name: str | None = None,
) -> tuple[pl.DataFrame, dict[str, str], list[NodeMetric], str | None]:
    """
    Run the read-side pipeline and return exactly what would be written to DVC.

    Split out of `process_dataset` so the transformation can be exercised without pushing
    anything: `nodes/tests/test_dataset_round_trip.py` feeds it an exported CSV and
    compares the frame it produces against the database it came from. A test that
    re-listed these steps itself would drift out of order the first time one moved.

    Returns the frame plus the three pieces of metadata the push needs: units, metrics
    and the dataset description.
    """

    def say(*args: Any) -> None:
        if verbose:
            print(*args)

    # 1. Validate required columns
    validate_required_columns(df)
    if DISTRIBUTION_INPUT_COLUMN in df.columns and YEAR_COLUMN not in df.columns:
        # A wide row holds a cell per year column, so one distribution cannot say which it belongs to.
        raise ValueError(f'A {DISTRIBUTION_INPUT_COLUMN} column needs the long format, with a {YEAR_COLUMN} column')

    # 1b. Normalise Unit: empty string is ambiguous — replace with explicit 'dimensionless'
    df = df.with_columns(
        pl
        .when(pl.col('Unit').is_null() | (pl.col('Unit') == ''))
        .then(pl.lit('dimensionless'))
        .otherwise(pl.col('Unit'))
        .alias('Unit')
    )

    # 2. Determine which column to use for metrics
    metric_col = determine_metric_column(df)
    say(f"Using '{metric_col}' as the metric column.")

    # 3. Create metric labels
    df = create_metric_col(df, metric_col)

    # 3b. Canonical Parquet/NodeMetric column names (valid identifiers; human names stay in Metric + labels)
    df = canonicalize_metric_column_values(df)

    # 4. Extract metadata using metric labels
    units = extract_units(df)
    metrics = extract_metrics(df, language, units)
    description = extract_description(df)
    say(f'Units: {units}')
    say(f'Metrics: {len(metrics)} entries')
    say(metrics)
    if description:
        say('Description extracted')

    # 5. Clean dataframe (remove metadata columns)
    df = clean_dataframe(df, keep_empty_cells)

    # 6. Convert to standard format with Year column if needed
    df = convert_to_standard_format(df, keep_empty_cells)
    say(f'Data converted to standard format with {len(df)} rows')

    # 7. Pivot by compound ID
    df = pivot_by_compound_id(df)

    # 8. Check for issues (duplicates = same Year + dimensions, any metric values)
    check_for_duplicates(df, metric_columns=payload_columns(df, units))

    # 9. Prepare for DVC (standardize column names)
    df = prepare_for_dvc(df, units)
    df = with_distribution_expectations(df, units, dataset_name or 'the upload')
    dim_ids = [s for s in df.columns if s not in payload_columns(df, units)]
    say(f'Data pivoted by compound identifiers with dimension columns: {dim_ids}')
    if context is not None:
        df = convert_names_to_cats(df, context)

    return df, units, metrics, description


def process_dataset(
    df: pl.DataFrame,
    dataset_name: str,
    outcsvpath: str,
    outdvcpath: str,
    language: str,
    context: Context | None,
    sources_registry: dict[str, SourceRegistryEntry] | None = None,
    keep_empty_cells: bool = False,
    dataset_attributes_csv: str | None = None,
) -> None:
    """Process a single dataset of data."""
    print(f'\n==== Processing dataset: {dataset_name} ====\n')

    if len(df) == 0:
        print(f'Dataset {dataset_name} has no data. Skipping.')
        return

    df, units, metrics, description = build_dvc_frame(df, language, context, keep_empty_cells, dataset_name=dataset_name)

    # 10. Save to CSV if requested
    if outcsvpath:
        save_to_csv(df, outcsvpath, dataset_name)

    # 11. Push to DVC if requested
    if outdvcpath:
        # Strip any source namespace prefix (e.g. 'aarhus/') then snake-case
        # the leaf segment so DVC paths are always normalised identifiers.
        # NOTE! Subfolder identifiers will break here, so be careful with them.
        identifier = to_snake_case(dataset_name.rsplit('/', maxsplit=1)[-1])
        dataset_dvc_path = f'{outdvcpath}/{identifier}'
        sources = build_sources_metadata(df, sources_registry, dataset_name, dataset_dvc_path)
        attributes = load_dataset_attributes(dataset_attributes_csv, dataset_name) if dataset_attributes_csv else None
        push_to_dvc(
            df,
            dataset_dvc_path,
            dataset_name,
            description,
            metrics,
            language,
            units=units,
            sources=sources,
            dataset_attributes=attributes,
        )


def process_datasets(
    full_df: pl.DataFrame,
    outcsvpath: str,
    outdvcpath: str,
    language: str,
    context: Context | None = None,
    dataset_name: str | None = None,
    sources_registry: dict[str, SourceRegistryEntry] | None = None,
    keep_empty_cells: bool = False,
    dataset_attributes_csv: str | None = None,
) -> None:
    # Process all datasets
    # Process datasets
    if dataset_name:
        if dataset_name == 'plain_csv':
            print('Uploading the csv file as is, but checking for units.')
            units, full_df = extract_units_from_row(full_df)
            sources = build_sources_metadata(full_df, sources_registry)
            push_to_dvc(full_df, outdvcpath, '', None, [], language, units=units, sources=sources)
        elif dataset_name == 'plain_csv_wide':
            print('Uploading csv with year columns pivoted to Year column.')
            units, full_df = extract_units_from_row(full_df)
            full_df = convert_to_standard_format(full_df, keep_empty_cells)
            full_df = full_df.with_columns(pl.col('Value').cast(pl.Float64))
            # 'Is_action' is never used by DatasetNode; drop it. 'Description'/'Source' are
            # kept as literal per-row columns (like 'UUID') for load_dvc_dataset to read back
            # into DataPointComment/DataSource links.
            if 'Is_action' in full_df.columns:
                full_df = full_df.drop('Is_action')
            sources = build_sources_metadata(full_df, sources_registry)
            # Exclude value/unit/id columns from the index so from_dvc_dataset produces
            # primary_keys matching the nzc/defaults format (all dimension cols + Year).
            # Including 'Value' in primary_keys would corrupt PathsDataFrame when
            # implement_unit_col later tries to promote it to a metric column.
            non_index = {'Value', 'Unit', 'UUID'}
            plain_index_cols = [c for c in full_df.columns if c not in non_index and c.lower() not in RESERVED_ROW_COLUMNS]
            push_to_dvc(
                full_df, outdvcpath, '', None, [], language, units=units, index_columns_override=plain_index_cols, sources=sources
            )
        else:
            d = 'Dataset'
            if d in full_df.columns:
                # Process only the specified
                print(f'Processing only dataset: {dataset_name}')
                dataset_df = full_df.filter(pl.col(d) == dataset_name).drop(d)
                process_dataset(
                    dataset_df,
                    dataset_name,
                    outcsvpath,
                    outdvcpath,
                    language,
                    context,
                    sources_registry,
                    keep_empty_cells,
                    dataset_attributes_csv,
                )
            else:
                print(f"No '{d}' column, treating the whole table as one dataset '{dataset_name}'.")
                process_dataset(
                    full_df,
                    dataset_name,
                    outcsvpath,
                    outdvcpath,
                    language,
                    context,
                    sources_registry,
                    keep_empty_cells,
                    dataset_attributes_csv,
                )
    else:
        # Process all datasets
        dataset_dfs = split_by_dataset(full_df)
        print(f'Found {len(dataset_dfs)} datasets to process')
        # Only here is the full set of names known, so only here can a 'Datasets'
        # restriction naming a dataset that doesn't exist be caught.
        check_registry_dataset_names(sources_registry, dataset_dfs.keys(), outdvcpath or None)

        for ds_name, dataset_df in dataset_dfs.items():
            process_dataset(
                dataset_df,
                ds_name,
                outcsvpath,
                outdvcpath,
                language,
                context,
                sources_registry,
                keep_empty_cells,
                dataset_attributes_csv,
            )


def main():
    """Process and convert data for all datasets."""
    load_dotenv()

    # Set up argument parser
    parser = argparse.ArgumentParser(description='Process and convert data for all datasets')

    # Required arguments
    parser.add_argument('--input-csv', '-i', required=True, help='Input CSV file path')

    parser.add_argument('--output-dvc', '-o', required=False, default=None, help='Output DVC file path')

    # Arguments with defaults
    parser.add_argument('--output-csv', '-c', required=False, default='NONE', help='Output CSV file stem')

    parser.add_argument(
        '--csv-separator', '-s', default=',', choices=[',', ';', '\t', '|'], help='CSV separator (default: comma)'
    )

    parser.add_argument(
        '--encoding', '-e', default='utf-8', choices=['utf-8', 'cp1252', 'latin-1'], help='CSV file encoding (default: utf-8)'
    )

    parser.add_argument('--language', '-l', default='en', help='Language code (default: en)')

    parser.add_argument('--dataset', '-d', default=None, help='Process only specific dataset (optional)')

    parser.add_argument('--instance', '-n', required=False, default=None, help='Use dimensions and categories from an instance')

    parser.add_argument(
        '--keep-empty-cells',
        action='store_true',
        help=(
            'Keep cells with no value instead of dropping them, and keep a year column that is '
            'entirely empty. Use for templates a city is meant to fill in: the blank cell is the '
            'prompt, and a presence check has to be able to tell it from an entered zero. Without '
            'this, an all-blank template uploads as no data at all.'
        ),
    )
    parser.add_argument(
        '--dataset-csv',
        required=False,
        default=None,
        help=(
            'Path to a dataset-level attribute CSV as written by `manage.py export_dataset` '
            "(columns: 'Dataset' plus any of 'Name'/'ForecastFrom'/'TimeResolution'/'IsEditable'). "
            'These are facts the dataset has one of, so they travel beside the data rather than in '
            "it, and land in the DVC metadata['dataset'] key for load_dvc_dataset to read back."
        ),
    )
    parser.add_argument(
        '--sources-csv',
        required=False,
        default=None,
        help=(
            "Path to a data source registry CSV (columns: 'Name' plus any of "
            "'Authority'/'URL'/'Description'/'Edition'/'Target'/'Datasets'; other columns are "
            "folded into Description). Sources with Target 'data_point' (the default) are looked "
            "up by the values of a 'Source' column in the input CSV; sources with Target 'dataset' "
            'attach to the dataset as a whole and need no citations, optionally narrowed to the '
            "datasets named in 'Datasets'."
        ),
    )

    # Parse arguments
    args = parser.parse_args()

    # Use the parsed arguments
    incsvpath = args.input_csv
    incsvsep = args.csv_separator
    outcsvpath = args.output_csv
    outdvcpath = args.output_dvc
    language = args.language
    dataset_name = args.dataset
    encoding = args.encoding
    instance = args.instance
    sources_registry = load_sources_registry(args.sources_csv) if args.sources_csv else None
    keep_empty_cells = args.keep_empty_cells

    context = get_context(instance) if instance is not None else None

    # Load data
    full_df = load_data(incsvpath, incsvsep, encoding)

    process_datasets(
        full_df,
        outcsvpath,
        outdvcpath,
        language,
        context,
        dataset_name,
        sources_registry,
        keep_empty_cells,
        args.dataset_csv,
    )


if __name__ == '__main__':
    main()
