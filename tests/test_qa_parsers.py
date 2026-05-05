"""Parser fixture tests for paperclip CLI stdout shapes."""
from __future__ import annotations

from app.qa import _parse_lookup_pmc, _parse_map, _parse_search, _strip_anchors


# Realistic lookup output (from live `paperclip lookup pmid 26609282`).
LOOKUP_SUCCESS = """\
Found 1 papers

  1. Examining the effect of  Withania somnifera  supplementation on muscle strength and recovery: a randomized controlled trial
     Sachin Wankhede, Deepak Langade, Kedar Joshi, Shymal R. Sinha, Sauvik Bhattacharyya
     PMC4658772 · Journal of the International Society of Sports Nutrition · 2015
     https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4658772/

[27ms]
"""

LOOKUP_NO_RESULTS = "No documents found.\n[28ms]\n"


def test_parse_lookup_pmc_success():
    assert _parse_lookup_pmc(LOOKUP_SUCCESS) == "PMC4658772"


def test_parse_lookup_pmc_no_results():
    assert _parse_lookup_pmc(LOOKUP_NO_RESULTS) is None


def test_parse_lookup_pmc_no_pmc_in_output():
    out = "Found 1 papers\n\n  1. Some bioRxiv paper\n     bio_xxx · ...\n[20ms]\n"
    # No PMC line — should return None
    assert _parse_lookup_pmc(out) is None


# Realistic search output (from live `paperclip search "..." -e -n 1 --quiet`).
SEARCH_SUCCESS = """\
Found 1 papers  [s_bcc35772]

  1. Withania somnifera  (Ashwagandha) supplementation: a review of its mechanisms, health benefits, and role in sports performance
     Mateusz Sprengel, Radosław Laskowski, Zbigniew Jost
     PMC11800443 · PMC · 2025-02-05
     https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11800443/
     "This review examines Withania somnifera (Ashwagandha) supplementation's mechanisms and health benefits."

[236ms, saved to s_bcc35772]
"""

SEARCH_NO_RESULTS = "No documents found.\n[20ms]\n"


def test_parse_search_success():
    s_id, pmc = _parse_search(SEARCH_SUCCESS)
    assert s_id == "s_bcc35772"
    assert pmc == "PMC11800443"


def test_parse_search_no_results():
    s_id, pmc = _parse_search(SEARCH_NO_RESULTS)
    assert s_id is None
    assert pmc is None


def test_parse_search_extracts_first_pmc_when_multiple():
    out = """Found 2 papers  [s_abc123]
  1. First paper
     PMC1111 · PMC · 2024
  2. Second paper
     PMC2222 · PMC · 2023
"""
    s_id, pmc = _parse_search(out)
    assert s_id == "s_abc123"
    # Top-1 paper's PMC (first one encountered, which is the top result)
    assert pmc == "PMC1111"


# Realistic map output (from live `paperclip map --from s_xxx "question" --limit 3`).
MAP_SUCCESS = """\
  [######..............]  1/3 papers  [2s]
Map complete: 3/3 tasks succeeded in 3125ms
Results ID: m_02688f67
Full results: /.gxl/map_m_02688f67.txt

  [success] Effects of Ashwagandha (
 Withania somnifera ) standardized root extra
    The study used an ashwagandha dose of 300 mg twice daily (total 600 mg/day) of a standardized root extract (KSM-66 R) {{"document_id": "PMC11234", "line": "abc"}}
  [success] Muscle Strength and Size Relationships with Unilateral Progressive Res
    The paper does not mention the use of ashwagandha.
  [success] Effects of an Aqueous Extract of  Withania somnifera  on Strength Trai
    An aqueous extract of *Withania somnifera* (ashwagandha) was administered at a dose of 500 mg daily.

Use: paperclip cat /.gxl/map_m_02688f67.txt  to read full results
[4.1s, saved to m_02688f67]
"""


def test_parse_map_first_success_block():
    extract = _parse_map(MAP_SUCCESS)
    assert extract  # non-empty
    assert "300 mg" in extract
    # Anchors stripped
    assert "{{" not in extract
    assert "document_id" not in extract


def test_parse_map_empty_when_no_success_block():
    extract = _parse_map("Map complete: 0/3 tasks succeeded\n[failure] some paper\n")
    assert extract == ""


def test_strip_anchors_handles_multiple():
    text = "Foo {{a}} bar {{b: c}} baz"
    assert _strip_anchors(text) == "Foo  bar  baz"


def test_strip_anchors_no_op_when_no_anchors():
    assert _strip_anchors("plain text") == "plain text"


# Regressions for Codex round-1 P1/P2 fixes ----------------------------------

def test_parse_map_stops_at_blank_line_before_footer():
    """Regression: parser was over-capturing into the footer on multi-line extracts."""
    out = """\
Map complete: 1/1 tasks succeeded in 100ms
Results ID: m_aaa

  [success] paper title
    First sentence.
    Second sentence.

[100ms, saved to m_aaa]
"""
    extract = _parse_map(out)
    assert "First sentence." in extract
    assert "Second sentence." in extract
    assert "100ms" not in extract
    assert "saved to" not in extract


def test_parse_map_stops_at_next_success_block():
    """Regression: with multiple [success] blocks, only first is captured."""
    out = """\
Map complete: 2/2

  [success] paper one
    Extract for paper one.
  [success] paper two
    Extract for paper two — should NOT appear.
"""
    extract = _parse_map(out)
    assert "paper one" in extract
    assert "paper two" not in extract


def test_run_500_in_extract_text_does_not_trigger_service_error():
    """Regression: a paper extract mentioning '500 mg' must not be flagged service_error."""
    from app.qa import _Run
    r = _Run(args=["paperclip"], returncode=0, stdout="The dose was 500 mg daily.", stderr="")
    assert not r.has_service_error


def test_run_explicit_500_internal_server_error_does_trigger():
    from app.qa import _Run
    r = _Run(args=["paperclip"], returncode=0, stdout="500 Internal Server Error", stderr="")
    assert r.has_service_error


def test_run_500ms_timing_footer_does_not_trigger():
    from app.qa import _Run
    r = _Run(args=["paperclip"], returncode=0, stdout="some text\n[500ms]", stderr="")
    assert not r.has_service_error


def test_run_could_not_reach_server_triggers():
    from app.qa import _Run
    r = _Run(args=["paperclip"], returncode=1, stdout="", stderr="Could not reach the server")
    assert r.has_service_error


def test_parse_map_extract_starting_with_footer_word_is_kept():
    """Regression: 'Results showed' as the first word of a body line should NOT
    trigger the footer-sentinel check (the indentation says it's body)."""
    out = """\
Map complete: 1/1

  [success] paper title
    Results showed a 23% increase in strength.
    Findings were significant.
"""
    extract = _parse_map(out)
    assert "Results showed" in extract
    assert "23%" in extract
    assert "Findings were significant" in extract


def test_parse_map_extract_starting_with_bracket_text_is_kept():
    """Regression: '[Not reported]' as body content should be kept (indentation says body)."""
    out = """\
Map complete: 1/1

  [success] paper title
    [Not reported] in the abstract.
    Other detail here.
"""
    extract = _parse_map(out)
    assert "Not reported" in extract
    assert "Other detail" in extract


def test_run_paperclip_handles_missing_binary_as_service_error():
    """Regression: when the paperclip binary isn't installed, _run_paperclip
    must NOT raise FileNotFoundError — it must synthesize a service-error _Run
    so the pipeline drops the paper as service_error (not internal_error)."""
    from unittest.mock import patch
    from app.qa import _run_paperclip
    with patch("app.qa.subprocess.run", side_effect=FileNotFoundError("[Errno 2] paperclip not found")):
        r = _run_paperclip(["lookup", "pmid", "12345"], timeout=10)
    assert r.has_service_error
    assert r.returncode == 127
    assert "binary not found" in r.stderr


def test_parse_map_skips_wrapped_title_continuation_lines():
    """Regression: paperclip wraps long titles onto a 1-space-indented next line.
    That continuation must NOT be included in the extract — only the 4+space
    indented body lines."""
    out = """\
Map complete: 1/1 tasks succeeded in 100ms

  [success] Effects of Ashwagandha (
 Withania somnifera ) standardized root extract on physical endurance and VO
    The study used an ashwagandha dose of 300 mg twice daily.
"""
    extract = _parse_map(out)
    assert "300 mg" in extract
    assert "Withania somnifera" not in extract  # wrapped title, not body
    assert "Effects of" not in extract


def test_drop_reason_labels_cover_every_known_reason():
    """Guard against drift: a new DROP_REASONS entry without a label should fail here."""
    from app.qa_types import DROP_REASON_LABELS, DROP_REASONS

    missing = DROP_REASONS - DROP_REASON_LABELS.keys()
    assert not missing, f"DROP_REASONS missing humanized labels: {sorted(missing)}"
    extra = DROP_REASON_LABELS.keys() - DROP_REASONS
    assert not extra, f"DROP_REASON_LABELS has unknown reasons: {sorted(extra)}"


def test_drop_label_property_uses_label_when_known():
    from app.corpus import Paper
    from app.qa_types import PaperResult

    paper = Paper(
        slug="s", ref_num=1, category="c", title="t", first_author="a",
        year=2020, journal="j", doi="10.1/x", pmid="1", type="RCT",
        status="persisted_unpaywall", persisted_path=None,
    )
    r = PaperResult(paper=paper, drop_reason="not_in_paperclip")
    assert r.drop_label == "not indexed by paperclip"


def test_drop_label_property_falls_back_to_raw_reason_when_unknown():
    from app.corpus import Paper
    from app.qa_types import PaperResult

    paper = Paper(
        slug="s", ref_num=1, category="c", title="t", first_author="a",
        year=2020, journal="j", doi="10.1/x", pmid="1", type="RCT",
        status="persisted_unpaywall", persisted_path=None,
    )
    r = PaperResult(paper=paper, drop_reason="some_future_reason")
    assert r.drop_label == "some_future_reason"


def test_drop_label_empty_when_not_dropped():
    from app.corpus import Paper
    from app.qa_types import PaperResult

    paper = Paper(
        slug="s", ref_num=1, category="c", title="t", first_author="a",
        year=2020, journal="j", doi="10.1/x", pmid="1", type="RCT",
        status="persisted_unpaywall", persisted_path=None,
    )
    r = PaperResult(paper=paper, extract="hello", s_id="s_x", pmc="PMC1")
    assert r.drop_label == ""
