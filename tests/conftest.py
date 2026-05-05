"""pytest fixtures shared across the test suite."""
from __future__ import annotations

import os
from pathlib import Path

import pytest


def _corpus_data_present() -> bool:
    """Check if the sibling ContentPrinter corpus data is reachable."""
    root = Path(os.environ.get("CSKB_CORPUS_ROOT", "../ContentPrinter")).resolve()
    return (root / "audits" / "literature_candidates_2026-05-04.json").exists()


def pytest_collection_modifyitems(config, items):
    """Skip route/integration tests that need real corpus data when it's absent.

    `app.main` does `CORPUS = load_corpus()` at import time, so importing it
    requires the sibling ContentPrinter checkout. In CI / fresh-clone environments
    where that data isn't present, route tests would crash with FileNotFoundError
    before any mock could intercept. Skip them with a clear reason instead.
    """
    if _corpus_data_present():
        return
    skip_marker = pytest.mark.skip(
        reason="../ContentPrinter corpus data not present (set CSKB_CORPUS_ROOT or clone the sibling repo)"
    )
    for item in items:
        if any(name in item.nodeid for name in ("test_ask_route", "test_ask_live", "test_healthz", "test_search_route")):
            item.add_marker(skip_marker)
