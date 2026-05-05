"""PDF text extraction for the local OA corpus.

Lightweight wrapper around pypdf with normalization that makes substring
search robust to PDF artifacts (hyphenation across line breaks, double
spaces, mixed whitespace).

Includes a file-based cache keyed on (absolute path, mtime, size) so the
~38s cold cost of indexing 34 PDFs is paid once per checkout, not on every
process restart. Cache lives at `.cache/pdf_text_cache.json` (gitignored).
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)

_HYPHEN_NEWLINE = re.compile(r"-\s*\n\s*")
_WHITESPACE_RUN = re.compile(r"\s+")

CACHE_PATH = Path(__file__).resolve().parent.parent / ".cache" / "pdf_text_cache.json"


def _normalize(text: str) -> str:
    text = _HYPHEN_NEWLINE.sub("", text)
    text = _WHITESPACE_RUN.sub(" ", text)
    return text.strip().lower()


def _load_cache() -> dict[str, dict]:
    if not CACHE_PATH.exists():
        return {}
    try:
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        logger.warning("pdf cache unreadable, starting fresh: %s", e)
        return {}


def _save_cache(cache: dict[str, dict]) -> None:
    try:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")
    except OSError as e:
        logger.warning("pdf cache write failed: %s", e)


def _extract_uncached(path: Path) -> str:
    """The actual pypdf extraction path. Always returns "" on any failure."""
    try:
        from pypdf import PdfReader  # imported lazily so test files don't pull pypdf at import
    except ImportError as e:
        logger.warning("pypdf not installed: %s", e)
        return ""

    if not path.exists():
        logger.warning("pdf not found: %s", path)
        return ""

    try:
        reader = PdfReader(str(path))
        chunks: list[str] = []
        for page in reader.pages:
            try:
                chunks.append(page.extract_text() or "")
            except Exception as e:  # noqa: BLE001 — per-page extraction can crash on weird PDFs
                logger.warning("page extract failed in %s: %s", path.name, e)
        return _normalize("\n".join(chunks))
    except Exception as e:  # noqa: BLE001 — pypdf raises a heterogeneous set; we never crash startup
        logger.warning("pdf extract failed for %s: %s", path, e)
        return ""


def extract_pdf_text(path: Path) -> str:
    """Return normalized lowercase text for the PDF, or "" on failure.

    Uses a file-based cache keyed on (abs path, mtime, size). Cache is
    silently ignored on read errors and silently skipped on write errors —
    extraction is correct without it, just slower.
    """
    if not path.exists():
        return _extract_uncached(path)  # logs warning, returns ""

    cache = _load_cache()
    abs_key = str(path.resolve())
    stat = path.stat()
    fingerprint = {"mtime": stat.st_mtime, "size": stat.st_size}
    entry = cache.get(abs_key)
    if entry and entry.get("mtime") == fingerprint["mtime"] and entry.get("size") == fingerprint["size"]:
        return entry["text"]

    text = _extract_uncached(path)
    if text:
        # Only persist successful extractions. Empty results may be transient
        # (missing pypdf, malformed page that pypdf later learns to handle),
        # and caching "" would silently disable full-text search for that paper
        # forever until the user manually clears `.cache/`.
        cache[abs_key] = {**fingerprint, "text": text}
        _save_cache(cache)
    return text
