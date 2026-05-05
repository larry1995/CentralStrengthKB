"""Load + index the ContentPrinter corpus from audit JSONs at startup."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path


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

    @property
    def key(self) -> str:
        return self.pmid or self.doi.replace("/", "_")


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
            candidate_posts = [
                p for p in candidate_posts
                if ql in " ".join([p.title, p.slug, p.en_draft, p.zh_draft]).lower()
            ]
            candidate_papers = [
                p for p in candidate_papers
                if ql in f"{p.title} {p.first_author} {p.journal} {p.year} {p.doi}".lower()
            ]

        if category is not None:
            candidate_posts = [p for p in candidate_posts if p.category == category]
            candidate_papers = [p for p in candidate_papers if p.category == category]

        if paper_type is not None:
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
            post.papers.append(paper)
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
