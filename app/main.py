"""CSKB query interface — FastAPI + Jinja2 server-rendered HTML."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .corpus import CORPUS_ROOT, PAPER_TYPE_BADGE_LABELS, load_corpus
from .qa import qa_pipeline, score_local_candidates_with_breakdown

BASE_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

app = FastAPI(title="CentralStrengthKB", version="0.1.0")
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

CORPUS = load_corpus()

QA_DEADLINE_SECONDS = float(os.environ.get("CSKB_QA_DEADLINE_SECONDS", "60.0"))

# Inject corpus stats into every template so the base footer can render them
# without each handler having to pass them. The PDF-indexed count can change as
# soon as corpus files do, but reload picks up new module state, so this matches
# the rest of the app's "compute once at import" model.
templates.env.globals["site_post_count"] = len(CORPUS.posts)
templates.env.globals["site_paper_count"] = len(CORPUS.papers_by_key)
templates.env.globals["site_pdf_indexed_count"] = sum(
    1 for p in CORPUS.papers_by_key.values() if p.full_text
)


def _paperclip_available() -> bool:
    return shutil.which("paperclip") is not None


def _pdf_indexed_count() -> int:
    return sum(1 for p in CORPUS.papers_by_key.values() if p.full_text)


def _pdf_persisted_count() -> int:
    return sum(1 for p in CORPUS.papers_by_key.values() if p.persisted_path)


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        "home.html",
        {
            "request": request,
            "posts_by_category": CORPUS.posts_by_category,
            "post_count": len(CORPUS.posts),
            "paper_count": len(CORPUS.papers_by_key),
            "paperclip_available": _paperclip_available(),
            "pdf_indexed_count": _pdf_indexed_count(),
            "paper_type_badge_labels": PAPER_TYPE_BADGE_LABELS,
        },
    )


@app.get("/search", response_class=HTMLResponse)
def search(
    request: Request,
    q: str = "",
    category: str = "",
    paper_type: str = "",
):
    cat = category or None
    typ = paper_type or None
    posts, papers = CORPUS.search(q, category=cat, paper_type=typ)
    return templates.TemplateResponse(
        "search.html",
        {
            "request": request,
            "q": q,
            "category": cat,
            "paper_type": typ,
            "posts": posts,
            "papers": papers,
            "available_categories": CORPUS.available_categories,
            "available_paper_types": CORPUS.available_paper_types,
        },
    )


@app.get("/posts/{slug}", response_class=HTMLResponse)
def post_detail(request: Request, slug: str):
    post = CORPUS.posts.get(slug)
    if not post:
        raise HTTPException(status_code=404, detail="post not found")
    return templates.TemplateResponse(
        "post.html", {"request": request, "post": post}
    )


@app.get("/posts/{slug}/png")
def post_png(slug: str):
    post = CORPUS.posts.get(slug)
    if not post:
        raise HTTPException(status_code=404, detail="post not found")
    png = CORPUS_ROOT / post.png_path
    if not png.exists():
        raise HTTPException(status_code=404, detail="png missing on disk")
    return FileResponse(png, media_type="image/png")


@app.get("/papers/{key}", response_class=HTMLResponse)
def paper_detail(request: Request, key: str):
    paper = CORPUS.papers_by_key.get(key)
    if not paper:
        raise HTTPException(status_code=404, detail="paper not found")
    parent_post = CORPUS.posts.get(paper.slug)
    return templates.TemplateResponse(
        "paper.html",
        {"request": request, "paper": paper, "parent_post": parent_post},
    )


@app.get("/papers/{key}/pdf")
def paper_pdf(key: str):
    paper = CORPUS.papers_by_key.get(key)
    if not paper or not paper.persisted_path:
        raise HTTPException(status_code=404, detail="OA PDF not persisted locally")
    pdf = CORPUS_ROOT / paper.persisted_path
    if not pdf.exists():
        raise HTTPException(status_code=404, detail="PDF missing on disk")
    return FileResponse(pdf, media_type="application/pdf", filename=pdf.name)


def _debug_breakdown_for(question: str) -> list[tuple] | None:
    """Same top-N as the live pipeline (n=10) so what operators see lines up
    with what verification will actually receive."""
    return score_local_candidates_with_breakdown(CORPUS, question, n=10)


@app.get("/ask", response_class=HTMLResponse)
def ask_get(request: Request, q: str = "", debug: int = 0):
    """Render the question form, and run the pipeline when `?q=…` is provided.

    Bookmarkable/shareable: a GET with `?q=…` runs the same pipeline as POST and
    renders the answer, so the URL itself captures the question. `?debug=1`
    additionally exposes the local-scoring breakdown for query tuning.
    """
    question = q.strip()
    if not question:
        # Show the "please enter a question" hint when the form was submitted
        # with empty/whitespace q, but stay quiet when the user simply landed on /ask.
        submitted_empty = "q" in request.query_params
        return templates.TemplateResponse(
            "ask.html",
            {
                "request": request, "q": "", "qa_result": None,
                "empty_question_hint": submitted_empty,
                "debug_breakdown": None,
            },
        )
    qa_result = qa_pipeline(CORPUS, question, deadline_seconds=QA_DEADLINE_SECONDS)
    return templates.TemplateResponse(
        "ask.html",
        {
            "request": request, "q": question, "qa_result": qa_result,
            "debug_breakdown": _debug_breakdown_for(question) if debug else None,
        },
    )


@app.post("/ask", response_class=HTMLResponse)
def ask_post(
    request: Request,
    q: str = Form(default=""),
    q_query: str = Query(default="", alias="q"),
    debug: int = Query(default=0),
):
    """Run the paperclip Q&A pipeline and render results.

    Accepts the question from form-data (preferred — home page submits this way)
    and falls back to the query-string `?q=` if form-data is absent (curl-friendly).
    """
    question = (q or q_query).strip()
    if not question:
        return templates.TemplateResponse(
            "ask.html",
            {
                "request": request,
                "q": "",
                "qa_result": None,
                "empty_question_hint": True,
                "debug_breakdown": None,
            },
        )
    qa_result = qa_pipeline(CORPUS, question, deadline_seconds=QA_DEADLINE_SECONDS)
    return templates.TemplateResponse(
        "ask.html",
        {
            "request": request,
            "q": question,
            "qa_result": qa_result,
            "debug_breakdown": _debug_breakdown_for(question) if debug else None,
        },
    )


@app.get("/healthz")
def healthz():
    return {
        "status": "ok",
        "post_count": len(CORPUS.posts),
        "paper_count": len(CORPUS.papers_by_key),
        "corpus_root": str(CORPUS_ROOT),
        "paperclip_available": _paperclip_available(),
        "pdf_indexed_count": _pdf_indexed_count(),
        "pdf_persisted_count": _pdf_persisted_count(),
    }
