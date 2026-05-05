"""Live integration test — exercises real paperclip CLI.

Skipped unless CSKB_LIVE_PAPERCLIP=1 is set, since paperclip calls cost money
and require network reachability.
"""
from __future__ import annotations

import os

import pytest


pytestmark = pytest.mark.skipif(
    not os.environ.get("CSKB_LIVE_PAPERCLIP"),
    reason="set CSKB_LIVE_PAPERCLIP=1 to run live paperclip tests",
)


def test_live_pipeline_against_real_corpus_returns_some_extract():
    from app.corpus import load_corpus
    from app.qa import qa_pipeline

    corpus = load_corpus()
    result = qa_pipeline(
        corpus,
        "What dose of ashwagandha improves resistance training strength?",
        deadline_seconds=120.0,
    )
    # At least one extract OR all candidates dropped with structured reasons
    if result.has_service_error:
        pytest.skip(f"paperclip unreachable in this environment: {result.results[0].drop_reason}")
    assert result.results, "expected ≥1 candidate"
    assert any(r.mapped for r in result.mapped_results), \
        f"expected ≥1 mapped extract; got dropped reasons: {[r.drop_reason for r in result.dropped_results]}"
