"""
Fill the cache with the Monte Carlo summaries visitors see, for every saved scenario.

The API computes a summary when one is asked for and not cached, which holds the instance
for the whole computation: seconds for most instances, longer for some. This command does
the work ahead of visitors, for the published model, in each scenario other than the custom
one: the distribution of each outcome node, and of each action's impact on each outcome node
it reaches, as `impactMetrics` lists them. Distributions with a goal, a normalisation or other
quantiles are computed when first asked for.
"""

import time
from typing import TYPE_CHECKING, Any

from django.core.management.base import BaseCommand, CommandError

from loguru import logger

from nodes.models import InstanceConfig, PreferredInstanceSource
from nodes.scenario import ScenarioKind
from nodes.uncertainty.summaries import impact_distribution, node_distribution

if TYPE_CHECKING:
    from django.core.management.base import CommandParser

    from nodes.context import Context


class Command(BaseCommand):
    help = 'Compute and cache the Monte Carlo distributions of outcome nodes and action impacts for the saved scenarios.'

    def add_arguments(self, parser: CommandParser) -> None:
        parser.add_argument('identifiers', nargs='*', help='Instance identifiers')
        parser.add_argument('--all', action='store_true', help='Every active instance whose sample size is above 0')
        parser.add_argument('--scenario', action='append', default=[], help='Only this scenario (repeatable)')
        parser.add_argument('--no-impacts', action='store_true', help='Only the outcome nodes, not the action impacts')
        parser.add_argument(
            '--refresh',
            action='store_true',
            help='Recompute and replace cached summaries, after a change their cache key misses (summaries._cache_key)',
        )

    def handle(self, *args: Any, **options: Any) -> None:
        identifiers: list[str] = options['identifiers']
        if not identifiers and not options['all']:
            raise CommandError('Provide instance identifiers or --all.')
        configs = InstanceConfig.objects.filter(is_active=True)
        if identifiers:
            configs = configs.filter(identifier__in=identifiers)
            missing = set(identifiers) - set(configs.values_list('identifier', flat=True))
            if missing:
                raise CommandError('No active instance: %s' % ', '.join(sorted(missing)))
        failed: list[str] = []
        for config in configs.order_by('identifier').iterator():
            started = time.monotonic()
            try:
                done = self.compute_instance(
                    config, options['scenario'], impacts=not options['no_impacts'], refresh=options['refresh']
                )
            except Exception:
                logger.exception('Unable to compute distributions for {}', config.identifier)
                failed.append(config.identifier)
                continue
            if done is None:
                if identifiers:
                    self.stderr.write(f'{config.identifier}: Monte Carlo is off (sample size 0); nothing to do')
                continue
            self.stdout.write(f'{config.identifier}: {done} distributions in {time.monotonic() - started:.1f} s')
        if failed:
            raise CommandError('Failed instances: %s' % ', '.join(failed))

    def compute_instance(self, config: InstanceConfig, scenario_ids: list[str], *, impacts: bool, refresh: bool) -> int | None:
        """Return how many distributions were computed or found cached, or None when the instance has no Monte Carlo."""
        with config.enter_instance_context(source=PreferredInstanceSource.PUBLISHED) as instance:
            try:
                context = instance.context
                if context.sample_design is None:
                    return None
                scenarios = [s for s in context.scenarios.values() if s.kind != ScenarioKind.CUSTOM]
                if scenario_ids:
                    unknown = set(scenario_ids) - {s.id for s in scenarios}
                    if unknown:
                        raise CommandError('%s has no saved scenario %s' % (config.identifier, ', '.join(sorted(unknown))))
                    scenarios = [s for s in scenarios if s.id in scenario_ids]
                done = 0
                for scenario in scenarios:
                    with scenario.override(set_active=True):
                        done += self.compute_scenario(context, impacts=impacts, refresh=refresh)
                return done
            finally:
                instance.clean()

    def compute_scenario(self, context: Context, *, impacts: bool, refresh: bool) -> int:
        done = 0
        outcomes = context.get_outcome_nodes()
        for node in outcomes:
            node_distribution(node, refresh=refresh)
            done += 1
        if not impacts:
            return done
        outcome_ids = {node.id for node in outcomes}
        for action in context.get_actions():
            for target in action.get_downstream_nodes(only_outcome=True):
                if target.id in outcome_ids:
                    impact_distribution(action, target, refresh=refresh)
                    done += 1
        return done
