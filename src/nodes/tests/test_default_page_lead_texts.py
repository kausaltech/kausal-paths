"""
Lead texts of the pages an instance's configuration declares.

`create_default_content()` used to create the configured pages with a title only, so a page's
`lead_title` and `lead_paragraph` from the YAML never reached it, and the UI showed the instance's
own lead text instead. A page that already existed was skipped, so re-running could not fix it.
"""

from wagtail.models import Locale, Page

import pytest

from nodes.models import InstanceConfig
from nodes.tests.factories import NodeConfigFactory
from pages.config import OutcomePage as OutcomePageConfig
from pages.models import OutcomePage

pytestmark = pytest.mark.django_db


def _config(**texts: str) -> OutcomePageConfig:
    return OutcomePageConfig.from_yaml_config({
        'id': 'plan',
        'name': 'Plan',
        'path': '/plan',
        'outcome_node': 'net_emissions',
        **texts,
    })


def _child_page(ic: InstanceConfig, **fields: str) -> OutcomePage:
    locale, _ = Locale.objects.get_or_create(language_code='en')
    wagtail_root = Page.get_first_root_node()
    assert wagtail_root is not None
    node = NodeConfigFactory.create(instance=ic)
    home = wagtail_root.add_child(instance=OutcomePage(locale=locale, title='Home', slug=ic.identifier, outcome_node=node))
    page = OutcomePage(locale=locale, title='Plan', slug='plan', outcome_node=node, **fields)
    home.add_child(instance=page)
    page.save_revision().publish()
    page.refresh_from_db()
    return page


def test_page_lead_texts_become_page_fields() -> None:
    texts = InstanceConfig._page_lead_texts(_config(lead_title='The title', lead_paragraph='Text with <tags> & more'))
    assert texts == {'lead_title': 'The title', 'lead_paragraph': '<p>Text with &lt;tags&gt; &amp; more</p>'}
    assert InstanceConfig._page_lead_texts(_config()) == {}


def test_empty_lead_texts_are_filled_and_published(instance_config: InstanceConfig) -> None:
    page = _child_page(instance_config)

    instance_config._fill_page_lead_texts(page, _config(lead_title='The title', lead_paragraph='The text'))

    page.refresh_from_db()
    assert page.lead_title == 'The title'
    assert page.lead_paragraph == '<p>The text</p>'
    assert not page.has_unpublished_changes
    latest = page.get_latest_revision_as_object()
    assert latest.lead_title == 'The title'


def test_lead_texts_written_in_the_admin_are_kept(instance_config: InstanceConfig) -> None:
    page = _child_page(instance_config, lead_title='Edited title', lead_paragraph='<p>Edited text</p>')
    revisions = page.revisions.count()

    instance_config._fill_page_lead_texts(page, _config(lead_title='The title', lead_paragraph='The text'))

    page.refresh_from_db()
    assert (page.lead_title, page.lead_paragraph) == ('Edited title', '<p>Edited text</p>')
    assert page.revisions.count() == revisions


def test_page_with_unpublished_changes_is_left_alone(instance_config: InstanceConfig) -> None:
    page = _child_page(instance_config)
    page.title = 'Draft title'
    page.save_revision()
    page.refresh_from_db()
    assert page.has_unpublished_changes

    instance_config._fill_page_lead_texts(page, _config(lead_title='The title'))

    page.refresh_from_db()
    assert page.lead_title == ''
    assert page.get_latest_revision_as_object().title == 'Draft title'
