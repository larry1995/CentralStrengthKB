"""Tests for app.pdf_text — PDF text extraction + normalization."""
from __future__ import annotations

from pathlib import Path

import pytest

from app.pdf_text import _normalize, extract_pdf_text


def _build_pdf(text_lines: list[str]) -> bytes:
    """Build a minimal single-page PDF whose Contents stream renders text_lines.

    Each line becomes a (Tj) operator at descending y-positions. The result
    is a syntactically valid PDF that pypdf can extract text from.
    """
    # Build the BT...ET content stream
    ops = ["BT /F1 12 Tf"]
    y = 750
    for line in text_lines:
        # Escape parens + backslashes in PDF string literal
        esc = line.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
        ops.append(f"100 {y} Td ({esc}) Tj")
        y -= 20  # advance to next line
    ops.append("ET")
    content = "\n".join(ops).encode("latin1")

    # Build object dictionaries
    obj1 = b"<< /Type /Catalog /Pages 2 0 R >>"
    obj2 = b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>"
    obj3 = (
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>"
    )
    obj4 = b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream"
    obj5 = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"

    objects = [obj1, obj2, obj3, obj4, obj5]
    pdf = b"%PDF-1.4\n"
    offsets: list[int] = []
    for i, obj in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref_offset = len(pdf)
    pdf += b"xref\n0 " + str(len(objects) + 1).encode() + b"\n"
    pdf += b"0000000000 65535 f \n"
    for off in offsets:
        pdf += f"{off:010d} 00000 n \n".encode()
    pdf += b"trailer\n<< /Size " + str(len(objects) + 1).encode() + b" /Root 1 0 R >>\n"
    pdf += b"startxref\n" + str(xref_offset).encode() + b"\n%%EOF"
    return pdf


def test_extract_simple_phrase(tmp_path: Path):
    pdf = tmp_path / "simple.pdf"
    pdf.write_bytes(_build_pdf(["creatine kinase recovery"]))
    text = extract_pdf_text(pdf)
    assert "creatine kinase recovery" in text


def test_normalize_collapses_internal_whitespace():
    raw = "creatine\nkinase"
    assert "creatine kinase" in _normalize(raw)


def test_normalize_repairs_hyphenation_across_newline():
    raw = "creat-\nine kinase"
    assert "creatine kinase" in _normalize(raw)


def test_normalize_repairs_hyphenation_with_extra_whitespace():
    raw = "creat-  \n  ine kinase"
    assert "creatine kinase" in _normalize(raw)


def test_normalize_collapses_multiple_spaces():
    raw = "creatine     kinase     recovery"
    assert _normalize(raw) == "creatine kinase recovery"


def test_normalize_lowercases():
    raw = "CREATINE Kinase"
    assert _normalize(raw) == "creatine kinase"


def test_extract_two_line_pdf_is_substring_searchable(tmp_path: Path):
    pdf = tmp_path / "twoline.pdf"
    pdf.write_bytes(_build_pdf(["creatine", "kinase recovery"]))
    text = extract_pdf_text(pdf)
    assert "creatine kinase recovery" in text


def test_missing_file_returns_empty(tmp_path: Path):
    text = extract_pdf_text(tmp_path / "nonexistent.pdf")
    assert text == ""


def test_corrupt_pdf_returns_empty_without_raising(tmp_path: Path):
    pdf = tmp_path / "corrupt.pdf"
    pdf.write_bytes(b"this is definitely not a pdf")
    text = extract_pdf_text(pdf)
    assert text == ""


def test_truncated_pdf_returns_empty_without_raising(tmp_path: Path):
    full = _build_pdf(["creatine kinase recovery"])
    pdf = tmp_path / "truncated.pdf"
    pdf.write_bytes(full[: len(full) // 3])  # cut off the xref + trailer
    text = extract_pdf_text(pdf)
    assert text == ""


def test_real_corpus_pdf_extracts_meaningful_text():
    """Sanity-check against one real corpus PDF; skip if not present."""
    candidate = Path("../ContentPrinter/Posts/supplements/pdfs/ashwagandha_strength_recovery_ref01.pdf").resolve()
    if not candidate.exists():
        pytest.skip("real corpus PDF not present")
    text = extract_pdf_text(candidate)
    assert len(text) > 1000
    assert "ashwagandha" in text or "withania" in text
