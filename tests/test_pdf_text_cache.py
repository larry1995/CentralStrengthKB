"""Tests for the file-based PDF text cache."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from app import pdf_text


@pytest.fixture(autouse=True)
def _reset_pdf_cache_singleton():
    """The on-disk cache is now read into a module-level singleton on first use.
    Every test in this file monkeypatches CACHE_PATH to a tmp_path, so the
    singleton must be invalidated before AND after each test or one test's
    in-memory cache (with a stale path) leaks into the next."""
    pdf_text._reset_cache_for_tests()
    yield
    pdf_text._reset_cache_for_tests()


def test_failed_extraction_is_not_cached(tmp_path: Path, monkeypatch):
    """If extraction returns "" (e.g. transient pypdf failure), don't poison the cache."""
    cache_file = tmp_path / "cache.json"
    monkeypatch.setattr(pdf_text, "CACHE_PATH", cache_file)
    pdf_text._reset_cache_for_tests()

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
    pdf_text._reset_cache_for_tests()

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
    pdf_text._reset_cache_for_tests()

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
    pdf_text._reset_cache_for_tests()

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


def test_cache_file_read_only_once_across_many_extracts(tmp_path: Path, monkeypatch):
    """Regression for the perf bug at #12: extract_pdf_text used to call
    _load_cache() — a fresh disk read + json.loads — on EVERY paper. With 58
    papers and a multi-MB cache file, that's 58 sequential reads on cold start.
    Now the on-disk cache is loaded into a module-level singleton on first use
    and reused by all subsequent calls, so the disk should be hit at most once."""
    cache_file = tmp_path / "cache.json"
    # Pre-populate the cache file so _read_cache_from_disk has something to read.
    cache_file.write_text(json.dumps({"placeholder": {"mtime": 0, "size": 0, "text": "x"}}), encoding="utf-8")
    monkeypatch.setattr(pdf_text, "CACHE_PATH", cache_file)
    pdf_text._reset_cache_for_tests()

    from tests.test_pdf_text import _build_pdf
    pdfs = [tmp_path / f"p{i}.pdf" for i in range(5)]
    for i, pdf in enumerate(pdfs):
        pdf.write_bytes(_build_pdf([f"unique payload {i}"]))

    # Spy on the read_text call site that loads the cache. We patch
    # _read_cache_from_disk directly because it's the single bottleneck the
    # singleton is meant to short-circuit.
    with patch.object(pdf_text, "_read_cache_from_disk", wraps=pdf_text._read_cache_from_disk) as spy:
        for pdf in pdfs:
            pdf_text.extract_pdf_text(pdf)
        assert spy.call_count == 1, f"expected 1 disk read across {len(pdfs)} extracts, got {spy.call_count}"
