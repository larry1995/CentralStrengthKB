"""Tests for app.qa.score_local_candidates — local CSKB candidate scoring."""
from __future__ import annotations

import pytest

from app.corpus import Corpus, Paper, Post
from app.qa import score_local_candidates, score_local_candidates_with_breakdown


def _make_paper(slug, ref, title, author, year, journal, full_text="", category="cat1", paper_type="RCT"):
    return Paper(
        slug=slug, ref_num=ref, category=category, title=title,
        first_author=author, year=year, journal=journal,
        doi=f"10.1/{slug}_{ref}", pmid=f"1{ref:04d}", type=paper_type,
        status="persisted_unpaywall", full_text=full_text,
    )


def _make_corpus(papers: list[Paper]) -> Corpus:
    posts = {}
    for p in papers:
        if p.slug not in posts:
            posts[p.slug] = Post(slug=p.slug, category=p.category, title=p.slug, en_draft="", zh_draft="", ref_count=10, png_path="")
        posts[p.slug].papers.append(p)
    by_key = {p.key: p for p in papers}
    by_cat: dict[str, list[Post]] = {}
    for post in posts.values():
        by_cat.setdefault(post.category, []).append(post)
    return Corpus(posts=posts, papers_by_key=by_key, posts_by_category=by_cat)


def test_empty_corpus_returns_empty():
    c = _make_corpus([])
    assert score_local_candidates(c, "creatine") == []


def test_question_with_only_stopwords_returns_empty():
    c = _make_corpus([_make_paper("a", 1, "creatine RCT", "smith", 2024, "j")])
    # All stopwords + short tokens (<=1 char)
    assert score_local_candidates(c, "the of a is") == []


def test_no_keyword_match_returns_empty():
    c = _make_corpus([_make_paper("a", 1, "ankle mobility", "smith", 2024, "j")])
    assert score_local_candidates(c, "creatine ashwagandha") == []


def test_title_match_scores_higher_than_body_only():
    p_title = _make_paper("a", 1, "creatine in resistance training", "smith", 2024, "j")
    p_body = _make_paper("b", 2, "ankle mobility study", "jones", 2023, "j", full_text="creatine was mentioned briefly")
    c = _make_corpus([p_body, p_title])
    out = score_local_candidates(c, "creatine")
    # title-match scores 2; body-match scores 1 → title first
    assert out[0].slug == "a"
    assert out[1].slug == "b"


def test_first_author_match_scores():
    p_author = _make_paper("a", 1, "ankle study", "wankhede", 2024, "j")
    c = _make_corpus([p_author])
    out = score_local_candidates(c, "wankhede")
    assert len(out) == 1


def test_journal_match_scores_lower_than_title():
    p_j = _make_paper("a", 1, "ankle study", "smith", 2024, "creatine journal of fitness")
    p_t = _make_paper("b", 2, "creatine resistance", "jones", 2023, "x")
    c = _make_corpus([p_j, p_t])
    out = score_local_candidates(c, "creatine")
    # title=2 > journal=1
    assert out[0].slug == "b"


def test_ties_broken_by_year_desc():
    p_old = _make_paper("a", 1, "creatine", "smith", 2020, "j")
    p_new = _make_paper("b", 2, "creatine", "jones", 2024, "j")
    c = _make_corpus([p_old, p_new])
    out = score_local_candidates(c, "creatine")
    # Both score 2 (title); newer first
    assert out[0].slug == "b"
    assert out[1].slug == "a"


def test_top_n_respects_limit():
    papers = [_make_paper(f"p{i}", i, "creatine", f"author{i}", 2020 + i, "j") for i in range(15)]
    c = _make_corpus(papers)
    out = score_local_candidates(c, "creatine", n=5)
    assert len(out) == 5


def test_default_n_is_10():
    papers = [_make_paper(f"p{i}", i, "creatine", f"author{i}", 2020 + i, "j") for i in range(15)]
    c = _make_corpus(papers)
    out = score_local_candidates(c, "creatine")
    assert len(out) == 10


def test_score_full_text_match_is_case_insensitive():
    """Regression: externally-populated corpora may have mixed-case full_text;
    matching must be case-insensitive."""
    p = _make_paper("a", 1, "ankle study", "smith", 2024, "j", full_text="CREATINE was studied")
    c = _make_corpus([p])
    out = score_local_candidates(c, "creatine")
    assert len(out) == 1
    assert out[0].slug == "a"


def test_score_year_tie_with_same_score_does_not_raise():
    """Regression for Codex P1 (round 1, KR3 task 1): two papers with identical
    score AND year would fall through to comparing Paper objects → TypeError."""
    p1 = _make_paper("a", 1, "creatine", "smith", 2024, "j")
    p2 = _make_paper("b", 2, "creatine", "smith", 2024, "j")  # same year + score
    c = _make_corpus([p1, p2])
    out = score_local_candidates(c, "creatine")  # must not raise
    assert len(out) == 2
    # Deterministic order via paper.key tertiary tiebreaker
    assert {p.slug for p in out} == {"a", "b"}


def test_each_keyword_counted_at_most_once_per_field():
    p = _make_paper("a", 1, "creatine creatine creatine", "smith", 2024, "j")
    c = _make_corpus([p])
    out = score_local_candidates(c, "creatine")
    # Score should be 2 (title once), not 6 (3x in title text)
    # Validated indirectly: a paper with creatine in title once + author should
    # tie or beat a paper with creatine 3x in title only.
    p2 = _make_paper("b", 2, "creatine study", "creatine_mcname", 2024, "j")
    c2 = _make_corpus([p, p2])
    out2 = score_local_candidates(c2, "creatine")
    # p2: title=2, author=2 → 4
    # p:  title=2 → 2
    assert out2[0].slug == "b"


# --- score_local_candidates_with_breakdown ---------------------------------

def test_breakdown_shape_per_keyword_per_field():
    p = _make_paper(
        "a", 1, "creatine in resistance training", "smith", 2024,
        "creatine sports medicine", full_text="creatine kinase rose",
    )
    c = _make_corpus([p])
    out = score_local_candidates_with_breakdown(c, "creatine kinase")
    assert len(out) == 1
    paper, breakdown = out[0]
    assert paper.slug == "a"
    # creatine: title=2, author=0, journal=1, fulltext=1 → 4
    creatine = breakdown["creatine"]
    assert creatine == {"title": 2, "author": 0, "journal": 1, "fulltext": 1, "score": 4}
    # kinase: title=0, author=0, journal=0, fulltext=1 → 1
    kinase = breakdown["kinase"]
    assert kinase == {"title": 0, "author": 0, "journal": 0, "fulltext": 1, "score": 1}
    # _total = 4 + 1 = 5
    assert breakdown["_total"] == 5


def test_breakdown_total_matches_score_used_for_ranking():
    """The breakdown's _total must equal the score that score_local_candidates
    used for ranking — otherwise the debug view lies about what Stage A did."""
    papers = [
        _make_paper("p1", 1, "creatine", "smith", 2024, "j"),
        _make_paper("p2", 2, "ankle mobility", "wankhede", 2023, "j", full_text="creatine"),
        _make_paper("p3", 3, "ashwagandha trial", "smith", 2022, "creatine journal"),
    ]
    c = _make_corpus(papers)
    out_papers = score_local_candidates(c, "creatine")
    out_breakdowns = score_local_candidates_with_breakdown(c, "creatine")
    # Same order, same papers
    assert [p.key for p in out_papers] == [p.key for p, _ in out_breakdowns]
    # Per-paper totals reconcile with the docstring formula
    for paper, b in out_breakdowns:
        kw = "creatine"
        expected = (
            (2 if kw in paper.title.lower() else 0)
            + (2 if kw in paper.first_author.lower() else 0)
            + (1 if kw in paper.journal.lower() else 0)
            + (1 if (paper.full_text and kw in paper.full_text.lower()) else 0)
        )
        assert b["_total"] == expected
        assert b[kw]["score"] == expected


def test_breakdown_empty_for_stopword_only_query():
    c = _make_corpus([_make_paper("a", 1, "creatine RCT", "smith", 2024, "j")])
    assert score_local_candidates_with_breakdown(c, "the of a is") == []


def test_breakdown_top_n_respects_limit():
    papers = [_make_paper(f"p{i}", i, "creatine", f"author{i}", 2020 + i, "j") for i in range(15)]
    c = _make_corpus(papers)
    out = score_local_candidates_with_breakdown(c, "creatine", n=3)
    assert len(out) == 3
