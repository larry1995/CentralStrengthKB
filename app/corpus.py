"""Load + index the ContentPrinter corpus from audit JSONs at startup."""
from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from app.pdf_text import _normalize as _normalize_text, extract_pdf_text

logger = logging.getLogger(__name__)


CORPUS_ROOT = Path(os.environ.get("CSKB_CORPUS_ROOT", "../ContentPrinter")).resolve()

LIT_PATH = CORPUS_ROOT / "audits" / "literature_candidates_2026-05-04.json"
DRAFTS_PATH = CORPUS_ROOT / "audits" / "post_drafts_2026-05-04.md"
MANIFEST_PATH = CORPUS_ROOT / "audits" / "post_artifact_manifest_2026-05-04.json"
PDF_LOG_PATH = CORPUS_ROOT / "audits" / "post_pdf_resolution_log_2026-05-04.json"

TOPIC_TO_SLUG = {
    "1": "ashwagandha_strength_recovery",
    "2": "electrolytes_cramps_lifters",
    "3": "knee_pain_squat_patellar_tendinopathy",
    "4": "hip_mobility_squat_depth",
    "6": "intermittent_fasting_lifters",
    "7": "evening_carbs_myth",
    "8": "vbt_basics",
    "9": "female_cycle_programming",
    "10": "citrulline_pump_preworkout",
    "11": "tart_cherry_recovery_sleep",
    "12": "plant_protein_strength",
    "13": "ankle_mobility_squat",
}


@dataclass
class Paper:
    slug: str
    ref_num: int
    category: str
    title: str
    first_author: str
    year: int
    journal: str
    doi: str
    pmid: str | None
    type: str
    status: str
    unresolved_reason: str | None = None
    pmc: str | None = None
    persisted_path: str | None = None
    europepmc_url: str | None = None
    full_text: str = ""

    @property
    def key(self) -> str:
        return self.pmid or self.doi.replace("/", "_")


# Compact display labels for the home-page paper-type badge. Anything not in
# this map falls back to its raw type string. Order chosen so that the most
# evidence-grade-relevant types (meta-analysis > systematic-review > RCT)
# sort first when ties happen at equal counts; the dict insertion order below
# IS the tiebreaker order used by Post.type_summary.
PAPER_TYPE_BADGE_LABELS: dict[str, str] = {
    "meta-analysis": "MA",
    "systematic-review": "SR",
    "RCT": "RCT",
    "observational": "obs",
    "review": "review",
    "narrative-review": "narr",
    "mechanistic": "mech",
    "position-stand": "pos",
}


@dataclass
class Post:
    slug: str
    category: str
    title: str
    en_draft: str
    zh_draft: str
    ref_count: int
    png_path: str
    papers: list[Paper] = field(default_factory=list)

    @property
    def type_summary(self) -> list[tuple[str, int]]:
        """Cited-paper type counts in display order: count desc, then by the
        evidence-grade order in PAPER_TYPE_BADGE_LABELS (MA > SR > RCT > …),
        then alphabetical for any unknown type. Used by the home-page badge."""
        counts: dict[str, int] = {}
        for paper in self.papers:
            counts[paper.type] = counts.get(paper.type, 0) + 1
        order = list(PAPER_TYPE_BADGE_LABELS.keys())

        def _rank(t: str) -> int:
            return order.index(t) if t in order else len(order)

        return sorted(counts.items(), key=lambda kv: (-kv[1], _rank(kv[0]), kv[0]))

    @property
    def has_pdf(self) -> bool:
        """True if any cited paper has indexed full-text. Used by the PDF badge."""
        return any(paper.full_text for paper in self.papers)


@dataclass
class Corpus:
    posts: dict[str, Post]
    papers_by_key: dict[str, Paper]
    posts_by_category: dict[str, list[Post]]

    @property
    def available_categories(self) -> list[str]:
        return sorted(self.posts_by_category.keys())

    @property
    def available_paper_types(self) -> list[str]:
        return sorted({p.type for p in self.papers_by_key.values()})

    def search(
        self,
        q: str = "",
        category: str | None = None,
        paper_type: str | None = None,
    ) -> tuple[list[Post], list[Paper]]:
        q = (q or "").strip()
        if not q and category is None and paper_type is None:
            return [], []

        candidate_posts = list(self.posts.values())
        candidate_papers = list(self.papers_by_key.values())

        if q:
            ql = q.lower()
            # Apply the same normalization to the query that PDF extraction
            # applies to the indexed text — otherwise a query like
            # "creatine\nkinase" would not match the stored "creatine kinase".
            ql_norm = _normalize_text(q)

            def _paper_matches_q(paper: Paper) -> bool:
                meta = f"{paper.title} {paper.first_author} {paper.journal} {paper.year} {paper.doi}".lower()
                return ql in meta or (bool(paper.full_text) and ql_norm in paper.full_text)

            def _post_matching_paper(post: Post) -> Paper | None:
                """Return the cited paper that surfaced the post via full_text, else None."""
                for paper in post.papers:
                    if paper.full_text and ql_norm in paper.full_text:
                        return paper
                return None

            def _post_matches_q(post: Post) -> bool:
                draft_hay = " ".join([post.title, post.slug, post.en_draft, post.zh_draft]).lower()
                if ql in draft_hay:
                    return True
                return _post_matching_paper(post) is not None

            candidate_posts = [p for p in candidate_posts if _post_matches_q(p)]
            candidate_papers = [p for p in candidate_papers if _paper_matches_q(p)]

        if category is not None:
            candidate_posts = [p for p in candidate_posts if p.category == category]
            candidate_papers = [p for p in candidate_papers if p.category == category]

        if paper_type is not None:
            if q:
                # When the user supplied q AND paper_type, a post that was
                # surfaced ONLY because q matched a cited paper's full_text
                # must have THAT matching paper be of the selected type.
                # Otherwise the result is misleading: the post's connection
                # to the query is via a paper that doesn't satisfy the
                # type filter.
                ql = q.lower()
                ql_norm = _normalize_text(q)
                kept: list[Post] = []
                for post in candidate_posts:
                    draft_hay = " ".join([post.title, post.slug, post.en_draft, post.zh_draft]).lower()
                    if ql in draft_hay:
                        # Post matched q on its own draft — type filter applies
                        # via the existing "any cited paper of that type" rule.
                        if any(paper.type == paper_type for paper in post.papers):
                            kept.append(post)
                    else:
                        # Post matched q only via cited-paper full_text — the
                        # matching paper itself must be of the selected type.
                        if any(
                            paper.type == paper_type
                            and paper.full_text
                            and ql_norm in paper.full_text
                            for paper in post.papers
                        ):
                            kept.append(post)
                candidate_posts = kept
            else:
                candidate_posts = [
                    p for p in candidate_posts
                    if any(paper.type == paper_type for paper in p.papers)
                ]
            candidate_papers = [p for p in candidate_papers if p.type == paper_type]

        return candidate_posts, candidate_papers


_DRAFT_HEADER_RE = re.compile(r"^##\s+(\d+)\s*[\.\-—–]\s*(.+?)(?:\s*\(([\w_]+)\))?\s*$")


def _split_drafts_md(text: str) -> dict[str, str]:
    """Extract per-slug full-text EN draft sections from the inlined audit doc.

    The audit uses level-2 headers like '## 1. Ashwagandha (slug: foo) ...'
    and includes a fenced or indented draft block. We capture from one ## to
    the next, then look for a known slug marker inside the section.
    """
    out: dict[str, str] = {}
    sections = re.split(r"^##\s", text, flags=re.MULTILINE)
    for sec in sections:
        for slug in TOPIC_TO_SLUG.values():
            if slug in sec:
                out.setdefault(slug, sec.strip())
                break
    return out


def _read_optional(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return ""


def load_corpus() -> Corpus:
    if not LIT_PATH.exists():
        raise FileNotFoundError(
            f"Corpus root missing literature candidates at {LIT_PATH}. "
            f"Set CSKB_CORPUS_ROOT to the ContentPrinter checkout."
        )

    lit = json.loads(LIT_PATH.read_text(encoding="utf-8"))
    pdf_log = json.loads(PDF_LOG_PATH.read_text(encoding="utf-8")) if PDF_LOG_PATH.exists() else {"references": []}
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else {"topics": []}
    drafts_md = _read_optional(DRAFTS_PATH)
    drafts_by_slug = _split_drafts_md(drafts_md)

    manifest_by_slug = {t["slug"]: t for t in manifest.get("topics", [])}
    pdf_by_slug_ref: dict[tuple[str, int], dict] = {
        (r["slug"], r["ref_num"]): r for r in pdf_log.get("references", [])
    }

    posts: dict[str, Post] = {}
    papers_by_key: dict[str, Paper] = {}

    for tid, slug in TOPIC_TO_SLUG.items():
        topic = lit["topics"].get(tid)
        if not topic:
            continue
        m = manifest_by_slug.get(slug, {})
        category = m.get("category", "uncategorized")
        ref_count = m.get("ref_count", len(topic.get("papers", [])))
        png_path = m.get("png_path", f"Posts/{category}/{slug}.png")
        zh_md_rel = m.get("zh_md_path", f"Posts/{category}/{slug}.zh.md")
        zh_text = _read_optional(CORPUS_ROOT / zh_md_rel)

        post = Post(
            slug=slug,
            category=category,
            title=topic.get("topic_title", slug),
            en_draft=drafts_by_slug.get(slug, ""),
            zh_draft=zh_text,
            ref_count=ref_count,
            png_path=png_path,
        )

        for paper_dict in topic.get("papers", []):
            rank = paper_dict["rank"]
            if rank > ref_count:
                continue
            log_entry = pdf_by_slug_ref.get((slug, rank), {})
            paper = Paper(
                slug=slug,
                ref_num=rank,
                category=category,
                title=paper_dict["title"],
                first_author=paper_dict["first_author_surname"],
                year=paper_dict["year"],
                journal=paper_dict["journal"],
                doi=paper_dict["doi"],
                pmid=paper_dict.get("pmid"),
                type=paper_dict["type"],
                status=log_entry.get("status", "unknown"),
                unresolved_reason=log_entry.get("unresolved_reason"),
                pmc=log_entry.get("pmc"),
                persisted_path=log_entry.get("persisted_path"),
                europepmc_url=log_entry.get("resolution_url") if log_entry.get("status", "").startswith("persisted_europepmc") else None,
            )
            if paper.persisted_path:
                paper.full_text = extract_pdf_text(CORPUS_ROOT / paper.persisted_path)
                logger.info("indexed %s ref%02d: %d chars", slug, rank, len(paper.full_text))
            post.papers.append(paper)
            existing = papers_by_key.get(paper.key)
            if existing is not None and existing.slug != paper.slug:
                logger.warning(
                    "papers_by_key collision on %s: %s ref%02d overwriting %s ref%02d "
                    "— /papers/%s will only show the latter as parent post",
                    paper.key, paper.slug, paper.ref_num,
                    existing.slug, existing.ref_num, paper.key,
                )
            papers_by_key[paper.key] = paper

        posts[slug] = post

    posts_by_category: dict[str, list[Post]] = {}
    for p in posts.values():
        posts_by_category.setdefault(p.category, []).append(p)
    for cat in posts_by_category:
        posts_by_category[cat].sort(key=lambda p: p.title)

    return Corpus(
        posts=posts,
        papers_by_key=papers_by_key,
        posts_by_category=posts_by_category,
    )
