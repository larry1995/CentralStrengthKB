"""Tests for /healthz status endpoint and home-page degraded banner."""
from __future__ import annotations

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    from app.main import app
    return TestClient(app)


def test_healthz_includes_paperclip_and_pdf_status_keys(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    body = r.json()
    # Pre-existing keys still present (additive change).
    assert body["status"] == "ok"
    assert isinstance(body["post_count"], int)
    assert isinstance(body["paper_count"], int)
    assert isinstance(body["corpus_root"], str)
    # New keys, with the right types.
    assert isinstance(body["paperclip_available"], bool)
    assert isinstance(body["pdf_indexed_count"], int)
    assert isinstance(body["pdf_persisted_count"], int)
    # Counts are non-negative and bounded by paper_count.
    assert 0 <= body["pdf_indexed_count"] <= body["paper_count"]
    assert 0 <= body["pdf_persisted_count"] <= body["paper_count"]


def test_healthz_paperclip_available_false_when_binary_missing(client):
    with patch("app.main.shutil.which", return_value=None):
        r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["paperclip_available"] is False


def test_healthz_paperclip_available_true_when_binary_present(client):
    with patch("app.main.shutil.which", return_value="/usr/local/bin/paperclip"):
        r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["paperclip_available"] is True


def test_home_renders_degraded_banner_when_paperclip_unavailable(client):
    with patch("app.main.shutil.which", return_value=None):
        r = client.get("/")
    assert r.status_code == 200
    assert "paperclip unavailable" in r.text
    assert "Q&amp;A disabled" in r.text


def test_home_hides_degraded_banner_when_paperclip_available(client):
    with patch("app.main.shutil.which", return_value="/usr/local/bin/paperclip"):
        r = client.get("/")
    assert r.status_code == 200
    assert "paperclip unavailable" not in r.text
