"""Tests for Corpus.search filtering + available_categories/available_paper_types."""
from __future__ import annotations

import pytest

from app.corpus import Corpus, Paper, Post


def _build_fixture() -> Corpus:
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
