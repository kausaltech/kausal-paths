"""
Find dataset bindings that leave dataset dimensions unaccounted for, and suggest the filters.

The check itself lives in `nodes.constraints.binding_dimensions`, which explains what it
finds and why the YAML loader hides it. This is its command line:

1. It loads the instance from YAML and makes sure every bound DVC dataset has a recorded
   shape (its columns), loading the dataset once where none is recorded yet.
2. It runs the check and prints each finding with its advice.
3. With `--fix`, it writes `- column: <dim>` filters for the dimensions a metric leaves
   empty, which changes no output, into whichever file of the include chain holds the
   binding. Instances built on a frozen module are never written to.

Usage::

    python -m tools.check_binding_dimensions -i king-county
    python -m tools.check_binding_dimensions -i king-county --fix
    python -m tools.check_binding_dimensions -c path/to/draft.yaml
    python -m tools.check_binding_dimensions --all
    python -m tools.check_binding_dimensions --changed configs/modules/nzc/nzc.yaml ...

`--changed` is the pre-push hook's mode (`.pre-commit-config.yaml`): given the YAML files a
push changes, it checks every top-level instance whose include chain contains one of them.

Exit status: 0 when nothing is found, 1 when there are findings, 2 when an instance could
not be loaded (not with `--changed`, where load errors are printed but do not fail: they
have other causes, and blocking a push on them is not this check's job). Other structural
conflicts and unchecked bindings are counted but do not affect the status; `-v` lists
them.

Limitation: only DVC-backed bindings are checked. A YAML load never reads the database's
dataset catalog (`InstanceLoader._stash_snapshot_bindings`), so a dataset that a YAML
instance reads from the database (`use_datasets_from_db`) is an external placeholder with
unknown columns, and its bindings are reported as not checked.

Why the check exists, and when to remove it: `docs/binding-dimension-check.md`.
"""

# ruff: noqa: E402, INP001  # tools/ is an implicit namespace package by design; run with `-m`.
from __future__ import annotations

from kausal_common.development.django import init_django

init_django()

import argparse
import re
import sys
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from nodes.constraints.binding_dimensions import BindingFinding, check_graph, unshaped_dvc_datasets
from nodes.instance_loader import InstanceLoader

if TYPE_CHECKING:
    from nodes.context import Context
    from nodes.instance_graph import InstanceGraph

CONFIGS_DIR = Path('configs')

# Config trees that are never written to. `modules/bisko` is the Difu-certified BISKO 1.3
# module and is frozen: development happens in `modules/bisko-base`, and a city moves there
# when that is agreed. `--fix` leaves alone every instance whose include chain reaches one
# of these, cities still on the frozen module included, and says so.
FROZEN_CONFIG_DIRS = (CONFIGS_DIR / 'modules' / 'bisko',)


@dataclass
class InstanceReport:
    instance_id: str
    config_path: Path
    findings: list[BindingFinding] = field(default_factory=list)
    other_conflicts: list[str] = field(default_factory=list)
    unchecked: list[str] = field(default_factory=list)
    error: str | None = None


# --- Loading -----------------------------------------------------------------------------


def _instance_config_paths() -> list[Path]:
    """Top-level instance configs: the YAML files in `configs/` that name an instance."""
    paths = []
    for path in sorted(CONFIGS_DIR.glob('*.yaml')):
        head = path.read_text(encoding='utf-8')[:5000]
        if re.search(r'^(id|instance):', head, re.MULTILINE):
            paths.append(path)
    return paths


def _instances_including(changed: list[Path]) -> list[Path]:
    """Return the top-level instance configs whose include chain contains a changed file."""
    targets = {path.resolve() for path in changed if path.suffix in {'.yaml', '.yml'} and path.exists()}
    if not targets:
        return []
    return [path for path in _instance_config_paths() if targets.intersection(_include_chain(path))]


def _config_path(instance_id: str) -> Path:
    path = CONFIGS_DIR / f'{instance_id}.yaml'
    if not path.exists():
        raise FileNotFoundError(f'No config at {path}')
    return path


def _load_graph(config_path: Path) -> tuple[InstanceGraph, Context]:
    """
    Load the instance and return its graph, with the shape of every bound DVC dataset known.

    A dataset's shape is recorded the first time a load reads it, and the graph is built
    from the recorded shapes, so a dataset no load has read yet has no columns in the
    graph. Those are loaded once and the instance is loaded again. Whatever is still
    unknown after that, `check_graph` reports as unchecked.
    """
    loader = InstanceLoader.from_yaml(config_path)
    graph = _graph_of(loader)
    missing = unshaped_dvc_datasets(graph)
    if missing:
        for identifier in missing:
            loader.context.ensure_dvc_source_shape(identifier)
        loader = InstanceLoader.from_yaml(config_path)
        graph = _graph_of(loader)
    return graph, loader.context


def _graph_of(loader: InstanceLoader) -> InstanceGraph:
    graph = loader.context.instance_graph
    if graph is None:
        raise RuntimeError('The loader built no instance graph')
    return graph


# --- Checking ----------------------------------------------------------------------------


def check_instance(config_path: Path) -> InstanceReport:
    graph, context = _load_graph(config_path)
    checked = check_graph(graph, context)
    return InstanceReport(
        instance_id=context.instance.id,
        config_path=config_path,
        findings=checked.findings,
        other_conflicts=checked.other_conflicts,
        unchecked=checked.unchecked,
    )


# --- Fixing ------------------------------------------------------------------------------


_INCLUDE_FILE = re.compile(r"""^\s*(?:-\s+)?file:\s*['"]?([^'"\s#]+)""")


@cache
def _includes(path: Path) -> tuple[Path, ...]:
    """
    Return the files a config includes directly, from its top-level `include:` block.

    Read from the text rather than parsed, because the hook scans every instance config
    for each push and a full parse of all of them takes many seconds.
    """
    found: list[Path] = []
    in_block = False
    for line in path.read_text(encoding='utf-8').splitlines():
        if re.match(r'^include:\s*(#.*)?$', line):
            in_block = True
            continue
        if in_block and re.match(r'^[A-Za-z_]', line):
            break
        if in_block and (match := _INCLUDE_FILE.match(line)):
            found.append((path.parent / match.group(1)).resolve())
    return tuple(found)


def _include_chain(entry: Path) -> list[Path]:
    """Return the entry config and every file it includes, recursively, in load order."""
    seen: list[Path] = []
    pending = [entry.resolve()]
    while pending:
        path = pending.pop(0)
        if path in seen or not path.exists():
            continue
        seen.append(path)
        pending.extend(_includes(path))
    return seen


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(' '))


def _is_content(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped) and not stripped.startswith('#')


def _block_end(lines: list[str], start: int, indent: int) -> int:
    """End of the list item starting at `start`, whose dash is at `indent`."""
    for index in range(start + 1, len(lines)):
        line = lines[index]
        if not _is_content(line):
            continue
        if _indent(line) < indent or (_indent(line) == indent and line.lstrip().startswith('- ')):
            return index
    return len(lines)


def _find_binding_entry(lines: list[str], finding: BindingFinding) -> tuple[int, int, int] | None:
    """Locate the node's `input_datasets` entry for the finding: (start, end, key indent)."""
    node_pattern = re.compile(rf'^(\s*)- id: {re.escape(finding.node_id)}\s*(#.*)?$')
    for node_start, line in enumerate(lines):
        match = node_pattern.match(line)
        if match is None:
            continue
        node_end = _block_end(lines, node_start, len(match.group(1)))
        entry_pattern = re.compile(rf'^(\s*)- id: {re.escape(finding.dataset_id)}\s*(#.*)?$')
        for entry_start in range(node_start + 1, node_end):
            entry_match = entry_pattern.match(lines[entry_start])
            if entry_match is None:
                continue
            dash = len(entry_match.group(1))
            entry_end = _block_end(lines, entry_start, dash)
            key_indent = dash + 2
            column_pattern = re.compile(rf'^\s{{{key_indent}}}column: {re.escape(finding.metric)}\s*(#.*)?$')
            if any(column_pattern.match(entry_line) for entry_line in lines[entry_start:entry_end]):
                return entry_start, entry_end, key_indent
    return None


def _apply_fix(lines: list[str], finding: BindingFinding) -> bool:
    """Insert `- column: <dim>` filters for the finding's empty dimensions. False if not found."""
    located = _find_binding_entry(lines, finding)
    if located is None:
        return False
    start, end, key_indent = located
    entry = lines[start:end]
    present = {m.group(1) for line in entry if (m := re.match(r'^\s*- column: (\S+)\s*(#.*)?$', line))}
    dims = [dim for dim in finding.droppable if dim not in present]
    if not dims:
        return True
    filters_at = next(
        (start + i for i, line in enumerate(entry) if line.startswith(' ' * key_indent + 'filters:')),
        None,
    )
    if filters_at is not None:
        following = next((line for line in lines[filters_at + 1 : end] if _is_content(line)), None)
        item_indent = _indent(following) if following is not None else key_indent
        new = [' ' * item_indent + f'- column: {dim}\n' for dim in dims]
        lines[filters_at + 1 : filters_at + 1] = new
        return True
    column_at = next(i for i in range(start, end) if lines[i].startswith(' ' * key_indent + 'column:'))
    new = [' ' * key_indent + 'filters:\n', *(' ' * key_indent + f'- column: {dim}\n' for dim in dims)]
    lines[column_at + 1 : column_at + 1] = new
    return True


def frozen_includes(config_path: Path) -> list[Path]:
    """Return the files in the instance's include chain that lie in a frozen config tree."""
    frozen = [directory.resolve() for directory in FROZEN_CONFIG_DIRS]
    return [path for path in _include_chain(config_path) if any(path.is_relative_to(d) for d in frozen)]


def fix_instance(report: InstanceReport) -> list[str]:
    """Write the droppable filters into the config files. Returns what could not be placed."""
    files = _include_chain(report.config_path)
    contents = {path: path.read_text(encoding='utf-8').splitlines(keepends=True) for path in files}
    changed: set[Path] = set()
    unplaced = []
    for finding in report.findings:
        if not finding.droppable:
            continue
        for path in files:
            if _apply_fix(contents[path], finding):
                changed.add(path)
                break
        else:
            unplaced.append(f'{finding.node_id} <- {finding.dataset_id}:{finding.metric}')
    for path in changed:
        path.write_text(''.join(contents[path]), encoding='utf-8')
        print(f'  wrote {path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path}')
    return unplaced


# --- Reporting ---------------------------------------------------------------------------


def _print_finding(finding: BindingFinding) -> None:
    print(f'  {finding.node_id}  <-  {finding.dataset_id} : {finding.metric}')
    print(f'    node declares {finding.declared or "no dimensions"}')
    for dim, state in finding.extra.items():
        advice = {
            'empty': 'drop it: `- column: %s`, changes no output' % dim,
            'partly filled': 'decide: select categories, sum over it (flatten), or declare it on the node',
            'filled': 'the metric uses it: declare it on the node, or select categories / flatten',
            'no data': 'the metric has no values in the dataset, so the data cannot tell: decide by hand',
        }[state]
        print(f'    {dim}: {state} -> {advice}')
    if finding.droppable:
        print('    paste into the binding:')
        print('      filters:')
        for dim in finding.droppable:
            print(f'      - column: {dim}')


def _print_report(report: InstanceReport, *, verbose: bool = False) -> None:
    if report.error is not None:
        print(f'{report.instance_id}: ERROR {report.error}')
        return
    notes = []
    if report.unchecked:
        notes.append(f'{len(report.unchecked)} binding(s) not checked')
    if report.other_conflicts:
        notes.append(f'{len(report.other_conflicts)} other structural conflict(s)')
    suffix = f' ({"; ".join(notes)})' if notes else ''
    if not report.findings:
        print(f'{report.instance_id}: OK{suffix}')
    else:
        print(f'{report.instance_id}: {len(report.findings)} binding(s) with unaccounted dimensions{suffix}')
    for finding in report.findings:
        _print_finding(finding)
    if not verbose:
        return
    for message in report.other_conflicts:
        print(f'  other structural conflict: {message}')
    for message in report.unchecked:
        print(f'  not checked: {message}')


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0] if __doc__ else None)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument('-i', '--instance', action='append', help='instance identifier (repeatable)')
    target.add_argument('-c', '--config', action='append', type=Path, help='path to an instance config (repeatable)')
    target.add_argument('--all', action='store_true', help='every top-level instance config in configs/')
    target.add_argument(
        '--changed',
        nargs='*',
        type=Path,
        metavar='FILE',
        help='the instances whose include chain contains one of these files (pre-push hook mode)',
    )
    parser.add_argument('--fix', action='store_true', help='write `- column:` filters for empty dimensions')
    parser.add_argument(
        '-v', '--verbose', action='store_true', help='list the other structural conflicts and the unchecked bindings'
    )
    return parser.parse_args()


def _target_paths(args: argparse.Namespace) -> list[Path]:
    if args.all:
        return _instance_config_paths()
    if args.changed is not None:
        paths = _instances_including(args.changed)
        if not paths:
            print('No instance config among the changed files or their includers.')
        else:
            print(f'Checking {len(paths)} instance(s) affected by the change: {", ".join(p.stem for p in paths)}')
        return paths
    if args.config:
        return list(args.config)
    return [_config_path(i) for i in args.instance]


def _check_one(path: Path, args: argparse.Namespace) -> int:
    """Check (and with --fix, fix) one instance. Returns its exit status."""
    try:
        report = check_instance(path)
    except Exception as error:  # one broken instance must not stop a sweep
        report = InstanceReport(instance_id=path.stem, config_path=path, error=f'{type(error).__name__}: {error}')
    _print_report(report, verbose=args.verbose)
    if report.error is not None:
        return 0 if args.changed is not None else 2
    if args.fix and any(finding.droppable for finding in report.findings):
        if frozen := frozen_includes(path):
            print(f'  not fixed: the instance builds on a frozen module ({", ".join(str(f) for f in frozen)})')
            return 1
        for item in fix_instance(report):
            print(f'  could not place the filter for {item}; add it by hand')
        report = check_instance(path)
        print('  after fix:', end=' ')
        _print_report(report, verbose=args.verbose)
    # Only this tool's own findings fail the run. The other conflicts are existing
    # modelling debt (mostly quantity mismatches) that this check is not about.
    return 1 if report.findings else 0


def main() -> None:
    args = _parse_args()
    status = 0
    for path in _target_paths(args):
        status = max(status, _check_one(path, args))
    if status == 1 and args.changed is not None:
        print(
            '\nA binding leaves dataset dimensions unaccounted for, which blocks publishing once the\n'
            'instance is in the database. `python -m tools.check_binding_dimensions -i <instance> --fix`\n'
            'drops the empty ones; see docs/binding-dimension-check.md.'
        )
    sys.exit(status)


if __name__ == '__main__':
    main()
