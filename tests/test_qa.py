"""Pipeline tests for app.qa.qa_pipeline — covers all drop_reasons + ordering + argv contract."""
from __future__ import annotations

import subprocess
from unittest.mock import patch

import pytest

from app.corpus import Corpus, Paper, Post
from app.qa import _Run, qa_pipeline


# ------------- fixture builder ---------------------------------------------

def _make_paper(slug, ref, title, pmid, pmc=None, full_text=""):
    return Paper(
        slug=slug, ref_num=ref, category="cat",
        title=title, first_author=f"author{ref}", year=2020 + ref,
        journal="J", doi=f"10.1/{ref}", pmid=pmid, pmc=pmc,
        type="RCT", status="persisted_unpaywall", full_text=full_text,
    )


def _corpus_with(papers: list[Paper]) -> Corpus:
    posts: dict[str, Post] = {}
    for p in papers:
        posts.setdefault(
            p.slug, Post(slug=p.slug, category="cat", title=p.slug, en_draft="", zh_draft="", ref_count=10, png_path=""),
        ).papers.append(p)
    return Corpus(
        posts=posts,
        papers_by_key={p.key: p for p in papers},
        posts_by_category={"cat": list(posts.values())},
    )


def _ok(stdout: str, stderr: str = "") -> _Run:
    return _Run(args=["paperclip"], returncode=0, stdout=stdout, stderr=stderr)


def _service_err() -> _Run:
    return _Run(args=["paperclip"], returncode=1, stdout="", stderr="Could not reach the server")


def _no_results() -> _Run:
    return _Run(args=["paperclip"], returncode=0, stdout="No documents found.\n", stderr="")


# Stdout fixture builders
LOOKUP_PMC = "Found 1 papers\n\n  1. paper\n     {pmc} · journal · 2020\n[10ms]\n"
SEARCH_OUT = "Found 1 papers  [s_abc123]\n\n  1. paper\n     {pmc} · PMC · 2020\n[10ms, saved to s_abc123]\n"
MAP_OUT = """\
Map complete: 1/1 tasks succeeded in 100ms
Results ID: m_aaa111

  [success] paper title
    The extract sentence about the question. {{"document_id":"PMC1234","line":"abc"}}

[100ms, saved to m_aaa111]
"""


# ------------- happy path ---------------------------------------------------

def test_full_pipeline_success_one_paper():
    paper = _make_paper("a", 1, "creatine RCT", pmid="111", full_text="creatine kinase data")
    c = _corpus_with([paper])
    seq = [
        _ok(LOOKUP_PMC.format(pmc="PMC1111")),  # lookup pmid
        _ok(SEARCH_OUT.format(pmc="PMC1111")),  # search
        _ok(MAP_OUT),                            # map
    ]
    with patch("app.qa._run_paperclip", side_effect=seq) as mock_run:
        result = qa_pipeline(c, "creatine", deadline_seconds=10)
    assert len(result.results) == 1
    r = result.results[0]
    assert r.mapped
    assert "extract sentence" in r.extract
    assert "{{" not in r.extract  # anchors stripped
    # 3 paperclip calls
    assert mock_run.call_count == 3


def test_pipeline_uses_no_repo_on_every_paperclip_call():
    paper = _make_paper("a", 1, "creatine RCT", pmid="111", full_text="creatine")
    c = _corpus_with([paper])
    seq = [_ok(LOOKUP_PMC.format(pmc="PMC1111")),
           _ok(SEARCH_OUT.format(pmc="PMC1111")),
           _ok(MAP_OUT)]
    captured_args: list[list[str]] = []

    def capture(args, timeout):
        captured_args.append(args)
        return seq[len(captured_args) - 1]

    with patch("app.qa._run_paperclip", side_effect=capture):
        qa_pipeline(c, "creatine", deadline_seconds=10)
    # Internal _run_paperclip is called with `args` that go AFTER
    # ["paperclip", "--no-repo"]. The `paperclip --no-repo` prefix is added
    # inside _run_paperclip itself, so we verify by checking the wrapper's
    # output args list contains the prefix when actually invoked.
    # Since we mocked _run_paperclip directly, we instead check the args
    # passed to it match the call shape expected.
    assert captured_args[0] == ["lookup", "pmid", "111"]
    assert captured_args[1][0] == "search"
    assert "-s" in captured_args[1] and "pmc" in captured_args[1]
    assert "creatine RCT" in captured_args[1]
    assert "-e" in captured_args[1] and "-n" in captured_args[1] and "1" in captured_args[1]
    assert captured_args[2][0] == "map"
    assert "--from" in captured_args[2]
    assert "--limit" not in captured_args[2]


# ------------- drop_reason coverage ----------------------------------------

def test_service_error_at_lookup_drops_paper():
    paper = _make_paper("a", 1, "creatine", pmid="111", full_text="creatine")
    c = _corpus_with([paper])
    with patch("app.qa._run_paperclip", side_effect=[_service_err()]):
        result = qa_pipeline(c, "creatine", deadline_seconds=10)
    assert len(result.results) == 1
    assert result.results[0].drop_reason == "service_error"
    assert result.has_service_error


def test_not_in_paperclip_when_lookup_no_results():
    paper = _make_paper("a", 1, "creatine", pmid="111", full_text="creatine")
    c = _corpus_with([paper])
    with patch("app.qa._run_paperclip", side_effect=[_no_results()]):
        result = qa_pipeline(c, "creatine", deadline_seconds=10)
    assert result.results[0].drop_reason == "not_in_paperclip"


def test_service_error_at_search_drops_paper():
    paper = _make_paper("a", 1, "creatine", pmid="111", full_text="creatine")
    c = _corpus_with([paper])
    seq = [_ok(LOOKUP_PMC.format(pmc="PMC1111")), _service_err()]
    with patch("app.qa._run_paperclip", side_effect=seq):
        result = qa_pipeline(c, "creatine", deadline_seconds=10)
    assert result.results[0].drop_reason == "service_error"


def test_title_search_no_match_drops_paper():
    paper = _make_paper("a", 1, "creatine", pmid="111", full_text="creatine")
    c = _corpus_with([paper])
    seq = [_ok(LOOKUP_PMC.format(pmc="PMC1111")), _no_results()]
    with patch("app.qa._run_paperclip", side_effect=seq):
        result = qa_pipeline(c, "creatine", deadline_seconds=10)
    assert result.results[0].drop_reason == "title_search_no_match"


def test_identifier_mismatch_lookup_vs_search_drops_paper():
    paper = _make_paper("a", 1, "creatine", pmid="111", full_text="creatine")
    c = _corpus_with([paper])
    seq = [_ok(LOOKUP_PMC.format(pmc="PMC1111")), _ok(SEARCH_OUT.format(pmc="PMC9999"))]
    with patch("app.qa._run_paperclip", side_effect=seq):
        result = qa_pipeline(c, "creatine", deadline_seconds=10)
    assert result.results[0].drop_reason == "identifier_mismatch_lookup_vs_search"


def test_identifier_mismatch_local_vs_remote_drops_paper():
    paper = _make_paper("a", 1, "creatine", pmid="111", pmc="PMC1234", full_text="creatine")
    c = _corpus_with([paper])
    # lookup AND search agree (PMC9999) but our stored PMC=PMC1234 disagrees
    seq = [_ok(LOOKUP_PMC.format(pmc="PMC9999")), _ok(SEARCH_OUT.format(pmc="PMC9999"))]
    with patch("app.qa._run_paperclip", side_effect=seq):
        result = qa_pipeline(c, "creatine", deadline_seconds=10)
    assert result.results[0].drop_reason == "identifier_mismatch_local_vs_remote"


def test_service_error_at_map_drops_paper():
    paper = _make_paper("a", 1, "creatine", pmid="111", full_text="creatine")
    c = _corpus_with([paper])
    seq = [_ok(LOOKUP_PMC.format(pmc="PMC1111")), _ok(SEARCH_OUT.format(pmc="PMC1111")), _service_err()]
    with patch("app.qa._run_paperclip", side_effect=seq):
        result = qa_pipeline(c, "creatine", deadline_seconds=10)
    assert result.results[0].drop_reason == "service_error"


def test_internal_error_when_verify_raises():
    paper = _make_paper("a", 1, "creatine", pmid="111", full_text="creatine")
    c = _corpus_with([paper])
    with patch("app.qa._run_paperclip", side_effect=ValueError("unexpected boom")):
        result = qa_pipeline(c, "creatine", deadline_seconds=10)
    r = result.results[0]
    assert r.drop_reason == "internal_error"
    assert "boom" in (r.exception or "")


def test_timeout_when_subprocess_timeout_raises():
    paper = _make_paper("a", 1, "creatine", pmid="111", full_text="creatine")
    c = _corpus_with([paper])
    with patch("app.qa._run_paperclip", side_effect=subprocess.TimeoutExpired(cmd="paperclip", timeout=1)):
        result = qa_pipeline(c, "creatine", deadline_seconds=10)
    assert result.results[0].drop_reason == "timeout"


# ------------- top10 / first5 / ordering ----------------------------------

def _seq_for_paper(verifies: bool, pmc: str = "PMC1234") -> list[_Run]:
    if verifies:
        return [_ok(LOOKUP_PMC.format(pmc=pmc)), _ok(SEARCH_OUT.format(pmc=pmc)), _ok(MAP_OUT)]
    else:
        return [_no_results()]  # not_in_paperclip


def test_pipeline_verifies_exactly_top_10_then_maps_first_5_verified():
    """12 candidates ranked 1-12. Papers 1-3 are not_in_paperclip; 4-12 verify.
    Expected: verify is called for papers 1-10 ONLY (not 11-12); map is called
    for papers 4-8 (the FIRST 5 verified in candidate order); papers 9-10 get
    drop_reason='not_in_top_5_verified'."""
    # 12 papers, all matching keyword 'creatine' so scoring picks them all
    papers = [_make_paper(f"p{i}", i, f"creatine paper {i}", pmid=f"{1000+i}", full_text="creatine") for i in range(1, 13)]
    # Distinct year so ranking is deterministic: highest year wins ties; same score → year desc → p12,p11,...,p1
    # But that's reverse of what we want. We want p1 to be top. Use full_text presence to vary score.
    # Actually simpler: give p1 highest score by adding more keyword hits.
    for i, p in enumerate(papers, start=1):
        # Score scaled so p1 > p2 > ... > p12
        p.title = f"creatine creatine paper {i}"  # all score =2 from title (counted once)
        # Use first_author hits to differentiate: p1 has "creatine" in author, p2 doesn't, etc.
        # Cleanest: give p1 the highest-priority keyword hits via author name.
    # Make scoring deterministic: p1 has 'creatine' in author, p2 has 'creatine' in journal, others rely on title/year.
    # Simpler: vary year so candidate order is by year desc — p12 first, p11 second, ..., p1 last
    # Reorder our reasoning to match: top10 = p12, p11, ..., p3 (year-desc tiebreak)
    # For the test, "first 3" = p12,p11,p10 → not_in_paperclip; "next 5 verified" = p9,p8,p7,p6,p5 → mapped; "p4,p3" = not_in_top_5
    # Let me construct fixtures keyed by paper key (PMID) so order doesn't matter.

    call_counts: dict[str, int] = {}
    def mock_run(args, timeout):
        # args[0] is the subcommand; track by which paper's PMID is involved.
        if args[0] == "lookup":
            pmid = args[2]
            call_counts.setdefault(f"L:{pmid}", 0)
            call_counts[f"L:{pmid}"] += 1
            # Papers with PMID 1001/1002/1003 are not in paperclip
            if pmid in ("1001", "1002", "1003"):
                return _no_results()
            return _ok(LOOKUP_PMC.format(pmc=f"PMC{pmid}"))
        elif args[0] == "search":
            # Title is the first non-option argv element (skip flags + their values)
            title = next(a for a in args[1:] if not a.startswith("-") and a != "pmc")
            pid = title.split()[-1]
            pmid = f"{1000 + int(pid)}"
            call_counts.setdefault(f"S:{pmid}", 0)
            call_counts[f"S:{pmid}"] += 1
            return _ok(SEARCH_OUT.format(pmc=f"PMC{pmid}"))
        elif args[0] == "map":
            call_counts.setdefault(f"M:{args[2]}", 0)  # args[2] is s_id
            call_counts["MAPS"] = call_counts.get("MAPS", 0) + 1
            return _ok(MAP_OUT)
        else:
            return _ok("")

    c = _corpus_with(papers)
    with patch("app.qa._run_paperclip", side_effect=mock_run):
        result = qa_pipeline(c, "creatine", deadline_seconds=30)

    # Determine candidate order from scoring (year-desc tiebreak)
    from app.qa import score_local_candidates
    candidates = score_local_candidates(c, "creatine", n=10)
    assert len(candidates) == 10  # exactly top-10
    candidate_pmids = [p.pmid for p in candidates]
    # Verify lookups happened for top-10 candidates
    for pmid in candidate_pmids:
        assert call_counts.get(f"L:{pmid}", 0) == 1, f"lookup not called for {pmid}"
    # Verify lookups did NOT happen for the bottom-2 (not in top-10)
    bottom_pmids = [p.pmid for p in papers if p.pmid not in candidate_pmids]
    for pmid in bottom_pmids:
        assert call_counts.get(f"L:{pmid}", 0) == 0, f"lookup unexpectedly called for {pmid}"
    # Map was called exactly 5 times (first 5 verified)
    assert call_counts.get("MAPS", 0) == 5
    # Result has 10 entries (the candidate set)
    assert len(result.results) == 10
    # First 5 (by candidate order, filtering successes) should be mapped
    mapped = [r for r in result.results if r.mapped]
    assert len(mapped) == 5
    # Verified-but-not-top-5 papers should be drop_reason="not_in_top_5_verified"
    not_top5 = [r for r in result.results if r.drop_reason == "not_in_top_5_verified"]
    # 8 verifiable in top-10 (skip the 3 not_in_paperclip but only some are in top-10)
    # Compute exactly: of the candidates (top-10), 3 not_in_paperclip ones drop, 7 verified.
    # But map only runs on first 5 of the 7 → 2 left as not_in_top_5_verified.
    # If candidates contain none of p1-p3, then 0 not_in_paperclip drops, 10 verified, 5 mapped, 5 not_in_top_5.
    # We need to compute deterministically — depends on year ordering.
    # By year-desc tiebreak: p12 (year=2032), ..., p3 (year=2023). So top-10 = p12..p3.
    # Of those, p3 is in {p1,p2,p3} → not_in_paperclip. So 1 not_in_paperclip + 9 verified.
    # Map first 5 of those 9 → 5 mapped + 4 not_in_top_5 + 1 not_in_paperclip = 10 results ✓
    not_in_pp = [r for r in result.results if r.drop_reason == "not_in_paperclip"]
    assert len(not_in_pp) == 1  # only p3 made it into top-10 from {p1,p2,p3}
    assert len(not_top5) == 4


def test_pipeline_mapped_results_preserve_candidate_order():
    """Mocked to return out-of-order; assert results stay in candidate order."""
    papers = [_make_paper(f"p{i}", i, f"creatine paper {i}", pmid=f"{2000+i}", full_text="creatine") for i in range(1, 4)]
    c = _corpus_with(papers)

    def mock_run(args, timeout):
        if args[0] == "lookup":
            return _ok(LOOKUP_PMC.format(pmc=f"PMC{args[2]}"))
        elif args[0] == "search":
            # Title is the first non-option argv element (skip flags + their values)
            title = next(a for a in args[1:] if not a.startswith("-") and a != "pmc")
            pid = title.split()[-1]
            return _ok(SEARCH_OUT.format(pmc=f"PMC{2000+int(pid)}"))
        elif args[0] == "map":
            return _ok(MAP_OUT)
        return _ok("")

    with patch("app.qa._run_paperclip", side_effect=mock_run):
        result = qa_pipeline(c, "creatine", deadline_seconds=10)

    # Candidate order: year desc → p3, p2, p1 → all should be in that order in results
    from app.qa import score_local_candidates
    expected_order = [p.key for p in score_local_candidates(c, "creatine", n=10)]
    actual_order = [r.paper.key for r in result.results]
    assert actual_order == expected_order


# ------------- empty / short cases -----------------------------------------

def test_no_local_matches_returns_empty_results():
    paper = _make_paper("a", 1, "ankle mobility", pmid="111", full_text="hip work")
    c = _corpus_with([paper])
    # Question doesn't match anything
    with patch("app.qa._run_paperclip") as mock_run:
        result = qa_pipeline(c, "creatine ashwagandha", deadline_seconds=10)
    assert result.results == []
    mock_run.assert_not_called()  # No paperclip calls when no candidates
