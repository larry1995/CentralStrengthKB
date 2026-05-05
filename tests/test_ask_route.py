"""Integration tests for /ask routes — uses TestClient with qa_pipeline mocked."""
from __future__ import annotations

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.corpus import Paper
from app.qa_types import PaperResult, QAResult


def _make_paper(slug, ref, title, pmid=None):
    pmid = pmid or f"100{ref}"
    return Paper(
        slug=slug, ref_num=ref, category="cat", title=title,
        first_author=f"author{ref}", year=2020 + ref, journal="J",
        doi=f"10.1/{slug}_{ref}", pmid=pmid, type="RCT",
        status="persisted_unpaywall", persisted_path=f"Posts/cat/pdfs/{slug}_ref{ref:02d}.pdf",
    )


@pytest.fixture
def client():
    # Defer import to avoid the corpus-load + pypdf cost during collection
    from app.main import app
    return TestClient(app)


def test_ask_get_renders_form(client):
    r = client.get("/ask")
    assert r.status_code == 200
    assert "Ask the corpus" in r.text
    assert '<form' in r.text and 'action="/ask"' in r.text


def test_ask_get_with_q_invokes_pipeline_and_renders_extracts(client):
    """GET /ask?q=… runs the pipeline so the question URL is bookmarkable/shareable."""
    p1 = _make_paper("a", 1, "Creatine RCT title")
    p2 = _make_paper("b", 2, "Beta-alanine study")
    fake = QAResult(
        question="creatine effects",
        results=[
            PaperResult(paper=p1, extract="Creatine increased strength.", s_id="s_x", pmc="PMC1111"),
            PaperResult(paper=p2, extract="Beta-alanine reduced fatigue.", s_id="s_y", pmc="PMC2222"),
        ],
        elapsed_seconds=4.2,
    )
    with patch("app.main.qa_pipeline", return_value=fake) as mock_pipe:
        r = client.get("/ask", params={"q": "  creatine effects  "})
    assert r.status_code == 200
    assert "creatine effects" in r.text
    assert "Creatine increased strength." in r.text
    assert "Beta-alanine reduced fatigue." in r.text
    args, kwargs = mock_pipe.call_args
    assert args[1] == "creatine effects"
    assert kwargs.get("deadline_seconds") == 60.0


def test_ask_post_with_empty_q_renders_hint(client):
    r = client.post("/ask", data={"q": ""})
    assert r.status_code == 200
    assert "Please enter a question" in r.text


def test_ask_post_form_data_invokes_pipeline_and_renders_extracts(client):
    p1 = _make_paper("a", 1, "Creatine RCT title")
    p2 = _make_paper("b", 2, "Beta-alanine study")
    fake = QAResult(
        question="creatine effects",
        results=[
            PaperResult(paper=p1, extract="Creatine increased strength.", s_id="s_x", pmc="PMC1111"),
            PaperResult(paper=p2, extract="Beta-alanine reduced fatigue.", s_id="s_y", pmc="PMC2222"),
        ],
        elapsed_seconds=4.2,
    )
    with patch("app.main.qa_pipeline", return_value=fake):
        r = client.post("/ask", data={"q": "creatine effects"})
    assert r.status_code == 200
    # Question echoed
    assert "creatine effects" in r.text
    # Both extracts rendered
    assert "Creatine increased strength." in r.text
    assert "Beta-alanine reduced fatigue." in r.text
    # CSKB paper links — keys are the distinct PMIDs
    assert 'href="/papers/1001"' in r.text
    assert 'href="/papers/1002"' in r.text
    # DOI links
    assert "https://doi.org/10.1/a_1" in r.text
    # PDF links (both have persisted_path)
    assert 'href="/papers/1001/pdf"' in r.text
    assert 'href="/papers/1002/pdf"' in r.text


def test_ask_post_query_string_fallback(client):
    """POST /ask?q=... (no form body) should still work — curl-friendly."""
    p = _make_paper("a", 1, "title")
    fake = QAResult(question="x", results=[
        PaperResult(paper=p, extract="extract text", s_id="s_x", pmc="PMC1"),
    ])
    with patch("app.main.qa_pipeline", return_value=fake):
        r = client.post("/ask?q=x")
    assert r.status_code == 200
    assert "extract text" in r.text


def test_ask_post_all_dropped_renders_dropped_section_with_reasons(client):
    p1 = _make_paper("a", 1, "Title A")
    p2 = _make_paper("b", 2, "Title B")
    fake = QAResult(
        question="ankle",
        results=[
            PaperResult(paper=p1, drop_reason="not_in_paperclip"),
            PaperResult(paper=p2, drop_reason="identifier_mismatch_lookup_vs_search"),
        ],
    )
    with patch("app.main.qa_pipeline", return_value=fake):
        r = client.post("/ask", data={"q": "ankle"})
    assert r.status_code == 200
    assert "Dropped candidates" in r.text
    assert "not indexed by paperclip" in r.text
    assert "PMID/title resolved to different papers" in r.text
    # No extracts to render
    assert "Per-paper extracts" not in r.text


def test_ask_post_all_service_error_renders_unavailable_banner(client):
    p1 = _make_paper("a", 1, "Title A")
    fake = QAResult(
        question="ashwagandha",
        results=[PaperResult(paper=p1, drop_reason="service_error")],
    )
    with patch("app.main.qa_pipeline", return_value=fake):
        r = client.post("/ask", data={"q": "ashwagandha"})
    assert r.status_code == 200
    assert "paperclip is unavailable" in r.text
    # Suggestion to try local search
    assert 'href="/search?q=ashwagandha"' in r.text


def test_ask_post_renders_in_candidate_order(client):
    """Mapped section preserves candidate order even if extracts come back unsorted."""
    papers = [_make_paper(chr(ord("a") + i), i + 1, f"Paper {i+1}") for i in range(3)]
    fake = QAResult(
        question="q",
        results=[
            PaperResult(paper=papers[0], extract="First", s_id="s_x", pmc="PMC1"),
            PaperResult(paper=papers[1], extract="Second", s_id="s_y", pmc="PMC2"),
            PaperResult(paper=papers[2], extract="Third", s_id="s_z", pmc="PMC3"),
        ],
    )
    with patch("app.main.qa_pipeline", return_value=fake):
        r = client.post("/ask", data={"q": "q"})
    # Indices 1, 2, 3 in order in the rendered output
    pos_first = r.text.index("First")
    pos_second = r.text.index("Second")
    pos_third = r.text.index("Third")
    assert pos_first < pos_second < pos_third


def test_home_has_question_form(client):
    r = client.get("/")
    assert r.status_code == 200
    assert 'action="/ask"' in r.text
    assert "Ask the corpus a question" in r.text


def test_home_stats_line_shows_pdf_indexed_count_from_corpus(client):
    """Hero stats line is dynamic: it must include the live pdf_indexed_count
    so users can see how many of the verified papers have full-text indexed."""
    import app.main as main_mod

    expected = sum(1 for p in main_mod.CORPUS.papers_by_key.values() if p.full_text)
    r = client.get("/")
    assert r.status_code == 200
    assert "with full text indexed" in r.text
    assert f"{expected} with full text indexed" in r.text


def test_base_footer_shows_corpus_stats_on_every_page(client):
    """Footer is in _base.html and renders on every templated page. The three
    stats (post count, paper count, PDF-indexed count) must reflect the live
    corpus, not hardcoded 12/58/34. Verify on a non-home page."""
    import app.main as main_mod

    expected_pdfs = sum(1 for p in main_mod.CORPUS.papers_by_key.values() if p.full_text)
    expected_posts = len(main_mod.CORPUS.posts)
    expected_papers = len(main_mod.CORPUS.papers_by_key)
    # /search renders _base.html and is reachable without paperclip.
    r = client.get("/search", params={"q": "x"})
    assert r.status_code == 200
    assert f"{expected_posts} posts" in r.text
    assert f"{expected_papers} verified papers" in r.text
    assert f"{expected_pdfs} with full text indexed" in r.text


def test_ask_post_pipeline_called_with_question_and_corpus(client):
    fake = QAResult(question="anything", results=[])
    with patch("app.main.qa_pipeline", return_value=fake) as mock_pipe:
        client.post("/ask", data={"q": "  whitespace stripped  "})
    mock_pipe.assert_called_once()
    args, kwargs = mock_pipe.call_args
    # Second positional arg is the question (first is CORPUS)
    assert args[1] == "whitespace stripped"
    assert kwargs.get("deadline_seconds") == 60.0


def test_ask_deadline_uses_module_constant_overridable_at_runtime(client, monkeypatch):
    """CSKB_QA_DEADLINE_SECONDS env var → app.main.QA_DEADLINE_SECONDS module
    constant → deadline_seconds kwarg passed to qa_pipeline. Operators tune the
    deadline by patching this constant (which the env var seeds at import time)."""
    import app.main
    monkeypatch.setattr(app.main, "QA_DEADLINE_SECONDS", 0.001)
    fake = QAResult(question="x", results=[])
    with patch("app.main.qa_pipeline", return_value=fake) as mock_pipe:
        client.post("/ask", data={"q": "anything"})
    args, kwargs = mock_pipe.call_args
    assert kwargs.get("deadline_seconds") == 0.001


def test_ask_get_deadline_also_uses_module_constant(client, monkeypatch):
    """The GET /ask handler (added in #2) must honor the same constant as POST."""
    import app.main
    monkeypatch.setattr(app.main, "QA_DEADLINE_SECONDS", 5.0)
    fake = QAResult(question="x", results=[])
    with patch("app.main.qa_pipeline", return_value=fake) as mock_pipe:
        client.get("/ask", params={"q": "anything"})
    args, kwargs = mock_pipe.call_args
    assert kwargs.get("deadline_seconds") == 5.0


def test_qa_deadline_default_is_sixty_seconds():
    """Default value must remain 60.0s — operators should opt in to a different
    cap, never accidentally inherit a tighter one."""
    import importlib
    import os

    import app.main
    # Confirm that with no override, the constant is 60.0.
    if "CSKB_QA_DEADLINE_SECONDS" in os.environ:
        # Test runner happens to have it set — verify by re-reading the env.
        assert app.main.QA_DEADLINE_SECONDS == float(os.environ["CSKB_QA_DEADLINE_SECONDS"])
    else:
        assert app.main.QA_DEADLINE_SECONDS == 60.0


def test_ask_get_empty_q_with_q_param_shows_hint(client):
    """GET /ask?q= (q present but empty) → form was submitted empty, show hint.
    GET /ask (no q at all) → user just landed on the page, stay quiet."""
    # Submitted empty (q in query string)
    r_submitted = client.get("/ask", params={"q": ""})
    assert r_submitted.status_code == 200
    assert "Please enter a question" in r_submitted.text
    # Whitespace-only is also "submitted empty"
    r_whitespace = client.get("/ask", params={"q": "   "})
    assert "Please enter a question" in r_whitespace.text
    # Bare landing — no q in query string at all → no hint
    r_landing = client.get("/ask")
    assert "Please enter a question" not in r_landing.text


# --- /ask?debug=1 local-scoring breakdown ----------------------------------

def test_ask_get_debug_renders_breakdown_section(client):
    """GET /ask?q=…&debug=1 should render the debug-breakdown section."""
    fake = QAResult(question="x", results=[])
    with patch("app.main.qa_pipeline", return_value=fake):
        r = client.get("/ask", params={"q": "creatine", "debug": "1"})
    assert r.status_code == 200
    assert "Debug: local-scoring breakdown" in r.text


def test_ask_get_without_debug_omits_breakdown_section(client):
    """No `debug=1` → no debug section even when q is set."""
    fake = QAResult(question="x", results=[])
    with patch("app.main.qa_pipeline", return_value=fake):
        r = client.get("/ask", params={"q": "creatine"})
    assert r.status_code == 200
    assert "Debug: local-scoring breakdown" not in r.text


def test_ask_post_debug_renders_breakdown_section(client):
    """POST /ask?debug=1 (form-submitted from a curl/script) should also render
    the debug section, since it shares the same pipeline + template."""
    fake = QAResult(question="x", results=[])
    with patch("app.main.qa_pipeline", return_value=fake):
        r = client.post("/ask?debug=1", data={"q": "creatine"})
    assert r.status_code == 200
    assert "Debug: local-scoring breakdown" in r.text


def test_ask_debug_breakdown_uses_top_10(client):
    """The debug section asks score_local_candidates_with_breakdown for n=10 so
    operators see the same set Stage B (verify) gets — not a longer or shorter list."""
    fake = QAResult(question="x", results=[])
    with patch("app.main.qa_pipeline", return_value=fake), \
         patch("app.main.score_local_candidates_with_breakdown", return_value=[]) as mock_break:
        client.get("/ask", params={"q": "creatine", "debug": "1"})
    args, kwargs = mock_break.call_args
    # Called as score_local_candidates_with_breakdown(CORPUS, question, n=10)
    assert args[1] == "creatine"
    assert kwargs.get("n") == 10


def test_debug_section_never_leaks_into_empty_render_paths(client):
    """Regression for the Jinja `is not none` vs Undefined gotcha: the template
    guard only suppresses the debug block when `debug_breakdown` is explicitly
    None. Every empty-render branch (bare landing, empty GET q, empty POST q)
    MUST pass `debug_breakdown=None` so the heading never accidentally appears."""
    # 1. Bare landing — no q in query string.
    r = client.get("/ask")
    assert r.status_code == 200
    assert "Debug: local-scoring breakdown" not in r.text
    # 2. GET with empty q (form submitted empty).
    r = client.get("/ask", params={"q": ""})
    assert r.status_code == 200
    assert "Debug: local-scoring breakdown" not in r.text
    # 3. GET with whitespace-only q.
    r = client.get("/ask", params={"q": "   "})
    assert r.status_code == 200
    assert "Debug: local-scoring breakdown" not in r.text
    # 4. POST with empty q.
    r = client.post("/ask", data={"q": ""})
    assert r.status_code == 200
    assert "Debug: local-scoring breakdown" not in r.text
    # 5. POST with empty q AND debug=1 — debug should still NOT render because
    #    there's no question to score.
    r = client.post("/ask?debug=1", data={"q": ""})
    assert r.status_code == 200
    assert "Debug: local-scoring breakdown" not in r.text
    # 6. GET with empty q AND debug=1 — same: no question, no debug block.
    r = client.get("/ask", params={"q": "", "debug": "1"})
    assert r.status_code == 200
    assert "Debug: local-scoring breakdown" not in r.text
