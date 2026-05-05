# CentralStrengthKB

Query interface over the ContentPrinter literature corpus — type a topic, get the relevant evidence-based posts + the verified primary papers behind them.

## Architecture (v1)

- FastAPI + Jinja2 templates (server-rendered HTML, no separate frontend build)
- Reads ContentPrinter's audit JSONs at startup (`../ContentPrinter/audits/`)
- Reads post PNGs from `../ContentPrinter/Posts/<category>/<slug>.png`
- No database; no auth. Localhost dev only.

Deliberately *not* the on-demand post generator from the older CSKB plan — the
queryable corpus is what gym staff actually need first.

## Run

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Then open http://localhost:8000 in a browser.

### External CLI dependency: `paperclip`

The `/ask` endpoint shells out to the `paperclip` CLI for LLM-backed Q&A. Install
via `pip install paperclip-gxl` (or follow the project's install docs). If the
binary is absent, `/ask` will still respond — every candidate gets
`drop_reason="service_error"` and the UI shows a "paperclip is unavailable"
banner with a link back to local search.

## Routes

- `GET /` — search box + topic list
- `GET /search?q=...` — keyword search across post titles, taglines, draft text, paper titles
- `GET /posts/<slug>` — full post detail (PNG + EN draft + ZH draft + per-ref status)
- `GET /papers/<doi-or-pmid>` — paper detail with verification + Europe PMC link
- `GET /posts/<slug>/png` — serve the post PNG
- `GET /papers/<doi-or-pmid>/pdf` — serve the local OA PDF if persisted

## Configuration

Environment variables (all optional):

- `CSKB_CORPUS_ROOT` (default: `../ContentPrinter`) — root of the ContentPrinter checkout. See "Data dependency" below.
- `CSKB_QA_DEADLINE_SECONDS` (default: `60.0`) — wall-clock cap on each `/ask` request's `qa_pipeline` run. Increase when paperclip is rate-limited or the network is slow; decrease for benchmark/load runs that want a tighter SLO. Read once at module import; set it in your shell or process supervisor before starting uvicorn.

## Data dependency

`CSKB_CORPUS_ROOT` env var (default: `../ContentPrinter`). Reads:
- `audits/literature_candidates_2026-05-04.json`
- `audits/post_drafts_2026-05-04.md`
- `audits/post_artifact_manifest_2026-05-04.json`
- `audits/post_pdf_resolution_log_2026-05-04.json`
- `Posts/<category>/<slug>.png`
- `Posts/<category>/<slug>.zh.md`
- `Posts/<category>/pdfs/<slug>_refNN.pdf`
