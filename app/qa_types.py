"""Structured result types for the Q&A pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field

from app.corpus import Paper


# Drop reasons (PaperResult.drop_reason values).
DROP_REASONS = {
    "service_error",
    "not_in_paperclip",
    "title_search_no_match",
    "identifier_mismatch_lookup_vs_search",
    "identifier_mismatch_local_vs_remote",
    "timeout",
    "internal_error",
    "not_in_top_5_verified",
}


@dataclass
class PaperResult:
    paper: Paper
    extract: str = ""
    drop_reason: str | None = None
    s_id: str | None = None
    pmc: str | None = None
    exception: str | None = None  # only populated when drop_reason == "internal_error"

    @property
    def mapped(self) -> bool:
        return bool(self.extract) and self.drop_reason is None


@dataclass
class QAResult:
    question: str
    results: list[PaperResult] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    deadline_exceeded: bool = False

    @property
    def mapped_results(self) -> list[PaperResult]:
        return [r for r in self.results if r.mapped]

    @property
    def dropped_results(self) -> list[PaperResult]:
        return [r for r in self.results if r.drop_reason is not None]

    @property
    def has_service_error(self) -> bool:
        return any(r.drop_reason == "service_error" for r in self.results)
