r"""
Name the premises a verdict turns on, for one person's values, beliefs and settings.

Every premise is a customizable parameter, as in a visitor's custom scenario. The model declares
which parameters stand for a person's position:

* a yes/no parameter with `diagnosis_value_node: NODE` says whether the person holds the value
  that the verdict node NODE computes;
* a category parameter with `diagnosis_belief: true` names the category of its dimension the
  person believes;
* any parameter with `diagnosis_premise: true` is one of their settings, such as an accepted
  warming limit.

Those are the premises by default. `--value PARAM=NODE` and `--belief PARAM=DIM` add or redefine
one, `--premise PARAM` adds any other parameter (such as an action's setting), and `--only` drops
the declared ones in favour of those given.

Each takes the parameter's present value unless `--set PARAM=VALUE` gives the person's own. The
command computes whether the subject is accepted, and which premises would turn the verdict if
changed: one at a time first, then in pairs. With `--supports` or `--opposes` it also says
whether the verdict conflicts with the person's stance.

    python manage.py diagnose_verdicts mainz-dev \
        --subject catering_package=vegetarian_days \
        --set vegetarian_catering_holds_choice_as_limit=true --supports

Read-only. The settings are applied to the command's own runtime the way the custom scenario
applies a visitor's, and nothing is saved. The instance loads from its own config source, as the
site loads it; `--config configs/<id>.yaml` loads a YAML file instead, for checking a change
before the instance is synced.
"""

from pathlib import Path
from typing import TYPE_CHECKING

from django.core.management.base import BaseCommand, CommandError

from nodes.diagnosis import (
    Change,
    Diagnosis,
    DiagnosisError,
    InstanceVerdict,
    Premise,
    PremiseKind,
    PremiseValue,
    Role,
    declared_roles,
    diagnose,
    premise_for,
    settings_runtime,
)
from nodes.instance_loader import InstanceLoader
from nodes.models import InstanceConfig
from params.param import BoolParameter, NumberParameter

if TYPE_CHECKING:
    from argparse import ArgumentParser

    from nodes.context import Context
    from params.base import Parameter


def _pairs(items: list[str], flag: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        key, sep, value = item.partition('=')
        if not sep or not key or not value:
            raise CommandError(f'{flag} takes KEY=VALUE, got {item!r}')
        if key in out:
            raise CommandError(f'{flag} names {key!r} twice')
        out[key] = value
    return out


class Command(BaseCommand):
    help = 'Name the premises (values, beliefs, parameters) that a verdict on a subject turns on'

    def add_arguments(self, parser: ArgumentParser) -> None:
        parser.add_argument('instance', nargs='?', metavar='INSTANCE_ID')
        parser.add_argument('--config', metavar='YAML', help='Load this YAML file instead of an instance from the database')
        parser.add_argument(
            '--subject',
            action='append',
            default=[],
            metavar='DIM=CAT',
            help='What is judged; fixed. Leave out when the value nodes judge the scenario itself',
        )
        parser.add_argument(
            '--value',
            action='append',
            default=[],
            metavar='PARAM=NODE',
            help='A yes/no parameter: whether the person holds the value that NODE computes',
        )
        parser.add_argument(
            '--belief',
            action='append',
            default=[],
            metavar='PARAM=DIM',
            help='A category parameter: the category of DIM the person believes',
        )
        parser.add_argument('--premise', action='append', default=[], metavar='PARAM', help='Any other parameter')
        parser.add_argument('--only', action='store_true', help='Use only the premises given here, not those the model declares')
        parser.add_argument(
            '--among',
            action='append',
            default=[],
            metavar='PARAM',
            help='Of the declared premises, use only these, as a page panel does with its own parameters',
        )
        parser.add_argument(
            '--set', action='append', default=[], metavar='PARAM=VALUE', help="The person's value for a premise parameter"
        )
        parser.add_argument(
            '--vary',
            action='append',
            default=[],
            metavar='PARAM=V1,V2',
            help='Alternatives to try for a number parameter (default: its min and max)',
        )
        parser.add_argument('--year', type=int, help="Year of the verdict (default: the instance's target year)")
        stance = parser.add_mutually_exclusive_group()
        stance.add_argument('--supports', action='store_true', help='The person supports the subject')
        stance.add_argument('--opposes', action='store_true', help='The person opposes the subject')
        parser.add_argument('--max-order', type=int, default=2, help='Largest set of premises to try together (default 2)')

    def handle(self, *_args, **options) -> None:
        ctx = self._load(options['instance'], options['config'])
        subject = _pairs(options['subject'], '--subject')
        try:
            declared = {} if options['only'] else declared_roles(ctx)
        except DiagnosisError as e:
            raise CommandError(str(e)) from e
        if options['among']:
            unknown = sorted(set(options['among']) - set(declared))
            if unknown:
                raise CommandError(f'--among names parameters with no declared role: {unknown}')
            declared = {pid: role for pid, role in declared.items() if pid in options['among']}
        roles = _roles(
            declared,
            _pairs(options['value'], '--value'),
            _pairs(options['belief'], '--belief'),
            options['premise'],
        )
        if not any(role.holds for role in roles.values()):
            raise CommandError('No value is declared or given: use --value PARAM=NODE')
        premises = self._premises(
            ctx,
            roles,
            settings=_pairs(options['set'], '--set'),
            varies={k: v.split(',') for k, v in _pairs(options['vary'], '--vary').items()},
        )
        year = options['year'] or ctx.target_year

        try:
            evaluate = InstanceVerdict(settings_runtime(ctx), premises, subject, year)
            diagnosis = diagnose(premises, evaluate, max_order=options['max_order'])
            rejecting = evaluate.rejecting({p.key: p.current for p in premises})
        except DiagnosisError as e:
            raise CommandError(str(e)) from e
        stance = True if options['supports'] else False if options['opposes'] else None
        self._report(ctx, subject, year, premises, diagnosis, rejecting, stance)

    def _load(self, identifier: str | None, config: str | None) -> Context:
        if (identifier is None) == (config is None):
            raise CommandError('Give an instance id or --config, not both')
        if config is not None:
            path = Path(config)
            if not path.exists():
                raise CommandError(f'No file {config}')
            return InstanceLoader.from_yaml(path.resolve()).instance.context
        ic = InstanceConfig.objects.filter(identifier=identifier).first()
        if ic is None:
            raise CommandError(f'No instance {identifier!r}')
        return ic.get_instance().context

    def _premises(
        self,
        ctx: Context,
        roles: dict[str, Role],
        *,
        settings: dict[str, str],
        varies: dict[str, list[str]],
    ) -> list[Premise]:
        for flag, names in (('--set', settings), ('--vary', varies)):
            unknown = sorted(set(names) - set(roles))
            if unknown:
                raise CommandError(f'{flag} names parameters that are not premises: {unknown}')

        premises: list[Premise] = []
        for param_id, role in roles.items():
            param = ctx.get_parameter(param_id, required=False)
            if param is None:
                raise CommandError(f'No parameter {param_id!r}')
            raw = settings.get(param_id)
            vary = varies.get(param_id)
            try:
                current = _setting(param, raw) if raw is not None else None
                alternatives = [_setting(param, v) for v in vary] if vary is not None else None
                premises.append(premise_for(param, role, current, alternatives))
            except DiagnosisError as e:
                raise CommandError(str(e)) from e
        return premises

    def _report(
        self,
        ctx: Context,
        subject: dict[str, str],
        year: int,
        premises: list[Premise],
        diagnosis: Diagnosis,
        rejecting: list[str],
        stance: bool | None,
    ) -> None:
        w = self.stdout.write
        subject_text = ', '.join(f'{d}={c}' for d, c in subject.items())
        w(self.style.MIGRATE_HEADING(f'== {ctx.instance.id}: {subject_text}, {year}'))
        for p in premises:
            target = f' -> {p.holds or p.selects}' if p.holds or p.selects else ''
            w(f'  {p.kind:<9} {p.parameter_id} = {_fmt(p)}{target}')

        if diagnosis.verdict:
            w(self.style.SUCCESS('Verdict: accepted by every value held'))
        else:
            w(self.style.WARNING(f'Verdict: rejected by {", ".join(rejecting)}'))
        if stance is not None:
            if stance == diagnosis.verdict:
                w('Stance: consistent with the verdict')
            else:
                w(self.style.WARNING('Stance: in conflict with the verdict'))

        if not diagnosis.critical:
            w(f'No set of up to {diagnosis.order} premise changes turns the verdict.')
        else:
            if diagnosis.order == 1:
                w('Critical premises: changing any one of these turns the verdict')
            else:
                w(f'No single premise turns the verdict. Sets of {diagnosis.order} that do:')
            for changes in diagnosis.critical:
                w('  - ' + '; '.join(_describe(c) for c in changes))
            critical_keys = {c.premise.key for changes in diagnosis.critical for c in changes}
            others = [p.parameter_id for p in premises if p.key not in critical_keys]
            if others:
                w(f'Not critical: {", ".join(others)}')
        w(f'({diagnosis.evaluations} positions evaluated)')


def _fmt(premise: Premise) -> str:
    if premise.kind == PremiseKind.VALUE:
        return 'held' if premise.current else 'not held'
    return str(premise.current)


def _describe(change: Change) -> str:
    p = change.premise
    if p.kind == PremiseKind.VALUE:
        return f'{"hold" if change.value else "give up"} the value {p.holds} ({p.parameter_id})'
    if p.kind == PremiseKind.BELIEF:
        return f'believe {p.selects}={change.value} instead of {p.current} ({p.parameter_id})'
    return f'set {p.parameter_id} to {change.value} instead of {p.current}'


def _roles(declared: dict[str, Role], values: dict[str, str], beliefs: dict[str, str], plain: list[str]) -> dict[str, Role]:
    """Return the premises' roles: the declared ones, redefined or extended by the flags."""
    given: dict[str, Role] = {pid: Role(holds=node_id) for pid, node_id in values.items()}
    for pid, role in [*((p, Role(selects=d)) for p, d in beliefs.items()), *((p, Role()) for p in plain)]:
        if pid in given:
            raise CommandError(f'{pid} is given two roles')
        given[pid] = role
    return {**declared, **given}


def _setting(param: Parameter, raw: str) -> PremiseValue:
    """Return a value given on the command line as the parameter's type."""
    if isinstance(param, BoolParameter):
        if raw not in ('true', 'false'):
            raise DiagnosisError(f'{param.global_id} is a yes/no parameter: give true or false')
        return raw == 'true'
    if isinstance(param, NumberParameter):
        try:
            return float(raw)
        except ValueError:
            raise DiagnosisError(f'{param.global_id} is a number parameter, not {raw!r}') from None
    return raw
