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

    def search(self, q: str) -> tuple[list[Post], list[Paper]]:
        if not q:
            return [], []
        ql = q.lower()
        matched_posts = []
        for post in self.posts.values():
            hay = " ".join([post.title, post.slug, post.en_draft, post.zh_draft]).lower()
            if ql in hay:
                matched_posts.append(post)
        matched_papers = []
        for paper in self.papers_by_key.values():
            hay = f"{paper.title} {paper.first_author} {paper.journal} {paper.year} {paper.doi}".lower()
            if ql in hay:
                matched_papers.append(paper)
        return matched_posts, matched_papers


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
