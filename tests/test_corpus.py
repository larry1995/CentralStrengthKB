"""Tests for Corpus.search filtering + available_categories/available_paper_types."""
from __future__ import annotations

import pytest

from app.corpus import Corpus, Paper, Post


def _build_fixture(with_full_text: bool = False) -> Corpus:
    """Synthetic 3-post / 6-paper corpus across 2 categories and 3 paper types.

    Layout:
      post A (category=supplements, papers: P1[RCT], P2[meta-analysis])
      post B (category=supplements, papers: P3[RCT])
      post C (category=warmup,      papers: P4[observational], P5[narrative-review], P6[meta-analysis])
    """
    p1 = Paper(slug="post_a", ref_num=1, category="supplements",
               title="Creatine RCT in lifters", first_author="Smith", year=2024,
               journal="J Sports Sci", doi="10.1/p1", pmid="1001",
               type="RCT", status="persisted_unpaywall")
    p2 = Paper(slug="post_a", ref_num=2, category="supplements",
               title="Creatine meta-analysis", first_author="Jones", year=2023,
               journal="Sports Med", doi="10.1/p2", pmid="1002",
               type="meta-analysis", status="persisted_unpaywall")
    p3 = Paper(slug="post_b", ref_num=1, category="supplements",
               title="Beta-alanine RCT", first_author="Lee", year=2022,
               journal="J Sports Sci", doi="10.1/p3", pmid="1003",
               type="RCT", status="unresolved", unresolved_reason="paywall")
    p4 = Paper(slug="post_c", ref_num=1, category="warmup",
               title="Hip mobility observational study", first_author="Chen", year=2021,
               journal="Gait Posture", doi="10.1/p4", pmid="1004",
               type="observational", status="unresolved", unresolved_reason="no_pmc")
    p5 = Paper(slug="post_c", ref_num=2, category="warmup",
               title="Mobility narrative review", first_author="Park", year=2020,
               journal="Sports Health", doi="10.1/p5", pmid="1005",
               type="narrative-review", status="unresolved", unresolved_reason="no_pmc")
    p6 = Paper(slug="post_c", ref_num=3, category="warmup",
               title="Mobility programming meta-analysis", first_author="Adams", year=2024,
               journal="Sports Med", doi="10.1/p6", pmid="1006",
               type="meta-analysis", status="persisted_unpaywall")

    post_a = Post(slug="post_a", category="supplements", title="Creatine deep-dive",
                  en_draft="Creatine boosts strength.", zh_draft="肌酸提升力量",
                  ref_count=2, png_path="Posts/supplements/post_a.png", papers=[p1, p2])
    post_b = Post(slug="post_b", category="supplements", title="Beta-alanine intro",
                  en_draft="Beta-alanine reduces fatigue.", zh_draft="贝塔丙氨酸",
                  ref_count=1, png_path="Posts/supplements/post_b.png", papers=[p3])
    post_c = Post(slug="post_c", category="warmup", title="Hip mobility primer",
                  en_draft="Hip ROM matters for squat depth.", zh_draft="髋关节灵活性",
                  ref_count=3, png_path="Posts/warmup/post_c.png", papers=[p4, p5, p6])

    if with_full_text:
        # Phrase that lives ONLY in the PDF body, not in titles/drafts/journals.
        # Used to verify full_text wiring + post-via-paper-text + paper_type interaction.
        p1.full_text = "creatine kinase decreased significantly post-exercise in the trial group"
        p2.full_text = "meta-analysis pooled effect favors creatine across n=12 studies"
        p3.full_text = "beta-alanine carnosine buffering reduced fatigue at high intensity"
        p4.full_text = "ankle dorsiflexion limited mobility ggle quartile"
        p5.full_text = "narrative summary of mobility programming approaches"
        p6.full_text = "meta-analysis hip mobility ggle quartile across rcts"

    posts = {p.slug: p for p in [post_a, post_b, post_c]}
    papers_by_key = {p.key: p for p in [p1, p2, p3, p4, p5, p6]}
    posts_by_category: dict[str, list[Post]] = {}
    for p in posts.values():
        posts_by_category.setdefault(p.category, []).append(p)
    return Corpus(posts=posts, papers_by_key=papers_by_key, posts_by_category=posts_by_category)


@pytest.fixture
def corpus() -> Corpus:
    return _build_fixture()


# 8 combinations of (q empty/non-empty) × (category unset/set) × (paper_type unset/set)

def test_q_empty_cat_none_type_none_returns_empty(corpus):
    posts, papers = corpus.search("")
    assert posts == [] and papers == []


def test_q_empty_cat_set_type_none(corpus):
    posts, papers = corpus.search("", category="supplements")
    assert {p.slug for p in posts} == {"post_a", "post_b"}
    assert {p.doi for p in papers} == {"10.1/p1", "10.1/p2", "10.1/p3"}


def test_q_empty_cat_none_type_set(corpus):
    posts, papers = corpus.search("", paper_type="RCT")
    # Posts citing >=1 RCT: A and B
    assert {p.slug for p in posts} == {"post_a", "post_b"}
    assert {p.doi for p in papers} == {"10.1/p1", "10.1/p3"}


def test_q_empty_cat_set_type_set(corpus):
    posts, papers = corpus.search("", category="warmup", paper_type="meta-analysis")
    assert {p.slug for p in posts} == {"post_c"}
    assert {p.doi for p in papers} == {"10.1/p6"}


def test_q_set_cat_none_type_none_keyword_only(corpus):
    posts, papers = corpus.search("creatine")
    assert {p.slug for p in posts} == {"post_a"}
    assert {p.doi for p in papers} == {"10.1/p1", "10.1/p2"}


def test_q_set_cat_set_type_none(corpus):
    # Keyword "mobility" hits post_c only; category=supplements should remove it
    posts, papers = corpus.search("mobility", category="supplements")
    assert posts == [] and papers == []


def test_q_set_cat_none_type_set(corpus):
    # Keyword "creatine" matches post_a + p1/p2; restrict to RCT -> p1 + post_a
    posts, papers = corpus.search("creatine", paper_type="RCT")
    assert {p.slug for p in posts} == {"post_a"}
    assert {p.doi for p in papers} == {"10.1/p1"}


def test_q_set_cat_set_type_set_all_three(corpus):
    posts, papers = corpus.search("creatine", category="supplements", paper_type="RCT")
    assert {p.slug for p in posts} == {"post_a"}
    assert {p.doi for p in papers} == {"10.1/p1"}


# Invalid filters

def test_invalid_category_returns_empty(corpus):
    posts, papers = corpus.search("", category="bogus")
    assert posts == [] and papers == []


def test_invalid_paper_type_returns_empty(corpus):
    posts, papers = corpus.search("", paper_type="bogus")
    assert posts == [] and papers == []


# Available enumerations

def test_available_categories_sorted_unique(corpus):
    assert corpus.available_categories == ["supplements", "warmup"]


def test_available_paper_types_sorted_unique(corpus):
    assert corpus.available_paper_types == [
        "RCT", "meta-analysis", "narrative-review", "observational",
    ]


# Whitespace normalization regression — verify q is stripped before the empty check

def test_whitespace_only_q_treated_as_empty(corpus):
    posts, papers = corpus.search("   ", category="supplements")
    # Should behave as empty q + category filter, NOT as keyword "   "
    assert {p.slug for p in posts} == {"post_a", "post_b"}


# Full-text wiring tests (KR2 task 1+2 merged) -----------------------------------

@pytest.fixture
def corpus_ft() -> Corpus:
    return _build_fixture(with_full_text=True)


def test_full_text_substring_match_surfaces_paper(corpus_ft):
    posts, papers = corpus_ft.search("creatine kinase")
    # Phrase exists only in p1.full_text — no draft, no title, no journal hit.
    assert {p.doi for p in papers} == {"10.1/p1"}
    # post_a cites p1 → should surface
    assert {p.slug for p in posts} == {"post_a"}


def test_full_text_match_with_paper_type_filter_requires_matching_paper_type(corpus_ft):
    # "creatine kinase" only in p1.full_text (RCT). Filter to RCT → post_a kept.
    posts, papers = corpus_ft.search("creatine kinase", paper_type="RCT")
    assert {p.slug for p in posts} == {"post_a"}
    assert {p.doi for p in papers} == {"10.1/p1"}


def test_full_text_match_with_wrong_paper_type_drops_post(corpus_ft):
    # "creatine kinase" only in p1 (RCT). Filter to meta-analysis → post_a's
    # MATCHING paper p1 is NOT a meta-analysis, so post_a should be dropped
    # even though it cites p2 which IS a meta-analysis (p2 doesn't match q).
    posts, papers = corpus_ft.search("creatine kinase", paper_type="meta-analysis")
    assert posts == []
    assert papers == []


def test_full_text_post_match_with_paper_type_satisfied_by_other_cited_paper(corpus_ft):
    # When q matches the post's DRAFT (not via paper full_text), the existing
    # "any cited paper of that type" rule still applies for paper_type filter.
    posts, papers = corpus_ft.search("strength", paper_type="meta-analysis")
    # post_a draft has "Creatine boosts strength."; post_a cites p2 (MA) → kept.
    assert "post_a" in {p.slug for p in posts}


def test_metadata_match_still_works_alongside_full_text(corpus_ft):
    # Author search via metadata (Wankhede in our real corpus → Smith in fixture).
    posts, papers = corpus_ft.search("smith")
    assert "10.1/p1" in {p.doi for p in papers}


def test_query_normalization_matches_indexed_pdf_text(corpus_ft):
    """A query with newline / hyphenation should still match normalized PDF text."""
    # Query "creatine\nkinase" should normalize to "creatine kinase" and match p1.
    posts, papers = corpus_ft.search("creatine\nkinase")
    assert "10.1/p1" in {p.doi for p in papers}


def test_query_normalization_with_extra_whitespace(corpus_ft):
    """A query like 'creatine    kinase' should still match 'creatine kinase' indexed text."""
    posts, papers = corpus_ft.search("creatine    kinase")
    assert "10.1/p1" in {p.doi for p in papers}


# papers_by_key collision guard log -------------------------------------------------

def test_papers_by_key_collision_logs_warning(tmp_path, monkeypatch, caplog):
    """If two posts cite the same DOI/PMID, load_corpus should log a warning so
    the silent-overwrite bug surfaces immediately when the corpus grows.

    The 2026-05-04 audit has zero collisions across all 58 papers (verified at
    task #5 triage), so this guard is forward-looking — but a regression in the
    audit pipeline that introduces a duplicate must be caught loudly, not silently.
    """
    import json
    from app import corpus as corpus_mod

    lit = {
        "topics": {
            "1": {
                "topic_title": "Ashwagandha", "papers": [
                    {"rank": 1, "title": "Shared paper", "first_author_surname": "X",
                     "year": 2024, "journal": "J", "doi": "10.x/shared", "pmid": "999",
                     "type": "RCT"},
                ],
            },
            "2": {
                "topic_title": "Electrolytes", "papers": [
                    {"rank": 1, "title": "Shared paper", "first_author_surname": "X",
                     "year": 2024, "journal": "J", "doi": "10.x/shared", "pmid": "999",
                     "type": "RCT"},
                ],
            },
        },
    }
    lit_path = tmp_path / "lit.json"
    lit_path.write_text(json.dumps(lit), encoding="utf-8")

    monkeypatch.setattr(corpus_mod, "CORPUS_ROOT", tmp_path)
    monkeypatch.setattr(corpus_mod, "LIT_PATH", lit_path)
    monkeypatch.setattr(corpus_mod, "MANIFEST_PATH", tmp_path / "missing_manifest.json")
    monkeypatch.setattr(corpus_mod, "PDF_LOG_PATH", tmp_path / "missing_pdflog.json")
    monkeypatch.setattr(corpus_mod, "DRAFTS_PATH", tmp_path / "missing_drafts.md")

    with caplog.at_level("WARNING", logger="app.corpus"):
        c = corpus_mod.load_corpus()

    assert len(c.papers_by_key) == 1, "single unique paper key after collision merge"
    warnings = [r for r in caplog.records if "papers_by_key collision" in r.message]
    assert len(warnings) == 1, f"expected one collision warning, got {len(warnings)}"
    assert "999" in warnings[0].message  # the colliding key (PMID)


def test_papers_by_key_no_collision_no_warning(tmp_path, monkeypatch, caplog):
    """Sanity check: distinct DOIs across posts must not log the collision warning."""
    import json
    from app import corpus as corpus_mod

    lit = {
        "topics": {
            "1": {
                "topic_title": "Ashwagandha", "papers": [
                    {"rank": 1, "title": "Paper A", "first_author_surname": "X",
                     "year": 2024, "journal": "J", "doi": "10.x/a", "pmid": "100",
                     "type": "RCT"},
                ],
            },
            "2": {
                "topic_title": "Electrolytes", "papers": [
                    {"rank": 1, "title": "Paper B", "first_author_surname": "Y",
                     "year": 2024, "journal": "J", "doi": "10.x/b", "pmid": "200",
                     "type": "RCT"},
                ],
            },
        },
    }
    lit_path = tmp_path / "lit.json"
    lit_path.write_text(json.dumps(lit), encoding="utf-8")

    monkeypatch.setattr(corpus_mod, "CORPUS_ROOT", tmp_path)
    monkeypatch.setattr(corpus_mod, "LIT_PATH", lit_path)
    monkeypatch.setattr(corpus_mod, "MANIFEST_PATH", tmp_path / "missing_manifest.json")
    monkeypatch.setattr(corpus_mod, "PDF_LOG_PATH", tmp_path / "missing_pdflog.json")
    monkeypatch.setattr(corpus_mod, "DRAFTS_PATH", tmp_path / "missing_drafts.md")

    with caplog.at_level("WARNING", logger="app.corpus"):
        c = corpus_mod.load_corpus()

    assert len(c.papers_by_key) == 2
    warnings = [r for r in caplog.records if "papers_by_key collision" in r.message]
    assert warnings == []
