"""Tests for the file-based PDF text cache."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from app import pdf_text


def test_failed_extraction_is_not_cached(tmp_path: Path, monkeypatch):
    """If extraction returns "" (e.g. transient pypdf failure), don't poison the cache."""
    cache_file = tmp_path / "cache.json"
    monkeypatch.setattr(pdf_text, "CACHE_PATH", cache_file)

    pdf = tmp_path / "broken.pdf"
    pdf.write_bytes(b"not a pdf")  # extraction will fail

    result = pdf_text.extract_pdf_text(pdf)
    assert result == ""

    # No cache entry for this file
    if cache_file.exists():
        cache = json.loads(cache_file.read_text())
        assert str(pdf.resolve()) not in cache


def test_successful_extraction_is_cached(tmp_path: Path, monkeypatch):
    cache_file = tmp_path / "cache.json"
    monkeypatch.setattr(pdf_text, "CACHE_PATH", cache_file)

    # Build a valid one-page PDF (re-uses the helper from test_pdf_text)
    from tests.test_pdf_text import _build_pdf
    pdf = tmp_path / "good.pdf"
    pdf.write_bytes(_build_pdf(["creatine kinase recovery"]))

    result1 = pdf_text.extract_pdf_text(pdf)
    assert "creatine kinase recovery" in result1
    assert cache_file.exists()

    cache = json.loads(cache_file.read_text())
    assert str(pdf.resolve()) in cache
    entry = cache[str(pdf.resolve())]
    assert "creatine kinase recovery" in entry["text"]


def test_cache_hit_skips_re_extraction(tmp_path: Path, monkeypatch):
    cache_file = tmp_path / "cache.json"
    monkeypatch.setattr(pdf_text, "CACHE_PATH", cache_file)

    from tests.test_pdf_text import _build_pdf
    pdf = tmp_path / "good.pdf"
    pdf.write_bytes(_build_pdf(["foo bar baz"]))

    # First call: cold
    result1 = pdf_text.extract_pdf_text(pdf)
    assert "foo bar baz" in result1

    # Second call: should hit cache, not call _extract_uncached
    with patch.object(pdf_text, "_extract_uncached") as mock_extract:
        mock_extract.return_value = "WRONG"
        result2 = pdf_text.extract_pdf_text(pdf)
        assert "foo bar baz" in result2  # cache hit, not the mocked "WRONG"
        mock_extract.assert_not_called()


def test_cache_invalidates_on_mtime_change(tmp_path: Path, monkeypatch):
    cache_file = tmp_path / "cache.json"
    monkeypatch.setattr(pdf_text, "CACHE_PATH", cache_file)

    from tests.test_pdf_text import _build_pdf
    pdf = tmp_path / "good.pdf"
    pdf.write_bytes(_build_pdf(["original text"]))
    pdf_text.extract_pdf_text(pdf)

    # Overwrite with new content + force a different mtime
    import os
    pdf.write_bytes(_build_pdf(["replacement text"]))
    new_mtime = pdf.stat().st_mtime + 100
    os.utime(pdf, (new_mtime, new_mtime))

    result = pdf_text.extract_pdf_text(pdf)
    assert "replacement text" in result
    assert "original text" not in result
