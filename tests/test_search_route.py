"""Integration tests for /search route — verifies topbar form preserves filter state."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    from app.main import app
    return TestClient(app)


def test_search_topbar_preserves_category_and_paper_type_as_hidden_inputs(client):
    """A user landing on /search?q=foo&category=X&paper_type=Y who retypes in the
    topbar should land on /search with the SAME filters — so the topbar form must
    carry category + paper_type along as hidden inputs."""
    r = client.get("/search", params={"q": "foo", "category": "supplements", "paper_type": "RCT"})
    assert r.status_code == 200
    # The topbar searchbar form is the one with class="searchbar".
    # Rather than parse HTML, just assert the hidden inputs are in the rendered output
    # and pointed at /search (the searchbar form's action).
    assert 'class="searchbar"' in r.text
    assert '<input type="hidden" name="category" value="supplements"' in r.text
    assert '<input type="hidden" name="paper_type" value="RCT"' in r.text


def test_search_topbar_omits_hidden_inputs_when_filters_unset(client):
    """When the user has no active filters, the topbar form should be a plain
    `q`-only form (no leftover hidden inputs)."""
    r = client.get("/search", params={"q": "creatine"})
    assert r.status_code == 200
    assert 'class="searchbar"' in r.text
    assert 'name="category"' not in r.text or '<input type="hidden" name="category"' not in r.text
    assert '<input type="hidden" name="paper_type"' not in r.text


def test_home_topbar_has_no_filter_state(client):
    """Other pages don't have category/paper_type context — topbar must stay clean."""
    r = client.get("/")
    assert r.status_code == 200
    assert 'class="searchbar"' in r.text
    assert '<input type="hidden" name="category"' not in r.text
    assert '<input type="hidden" name="paper_type"' not in r.text


def test_search_topbar_preserves_only_category_when_paper_type_unset(client):
    r = client.get("/search", params={"q": "creatine", "category": "supplements"})
    assert r.status_code == 200
    assert '<input type="hidden" name="category" value="supplements"' in r.text
    assert '<input type="hidden" name="paper_type"' not in r.text
