"""Corpus-scoped LLM Q&A pipeline using the paperclip CLI.

Pipeline:
  Stage A: score local CSKB candidates (no paperclip calls)
  Stage B: verify top-10 in parallel via paperclip lookup + search
  Stage C: map first-5-verified sequentially via paperclip map
  Stage D: caller renders QAResult

All paperclip calls use --no-repo. PMC equality is the only identifier rule.
The pipeline NEVER raises — every failure becomes a PaperResult.drop_reason.
"""
from __future__ import annotations

import logging
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, wait as futures_wait
from dataclasses import dataclass

from app.corpus import Corpus, Paper
from app.qa_types import PaperResult, QAResult

logger = logging.getLogger(__name__)

# 70-ish English stopwords. Inline so we don't pull NLTK.
STOPWORDS = frozenset("""
a an the and or but if then so of for to from by with at in on as is are was were be been being
do does did has have had can could will would should may might must shall it its this that these
those i you he she we they me him her us them my your his their our what which who whom whose how
why where when does about into over under between among against above below up down out off through
""".split())

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_ANCHOR_RE = re.compile(r"\{\{[^}]*\}\}")
_PMC_RE = re.compile(r"\b(PMC\d+)\b")
_S_ID_RE = re.compile(r"\b(s_[a-f0-9]+)\b")
_NO_RESULTS_RE = re.compile(r"^\s*No documents found\.?\s*$", re.MULTILINE)
# Explicit service-error patterns. We match on contextual phrases (not bare
# digits) so normal output like "500 mg" or "[500ms]" doesn't false-positive.
_SERVICE_ERROR_PATTERNS = (
    re.compile(r"Could not reach the server", re.IGNORECASE),
    re.compile(r"\bauth(?:entication)? required\b", re.IGNORECASE),
    re.compile(r"\bConnection refused\b", re.IGNORECASE),
    re.compile(r"\bHTTP[/\s]+(?:401|403|429|5\d{2})\b"),
    re.compile(r"\b(?:401|403|429|5\d{2})\s+(?:Unauthorized|Forbidden|Too Many Requests|Internal Server Error|Bad Gateway|Service Unavailable|Gateway Timeout)\b", re.IGNORECASE),
    re.compile(r"\bRequest failed\b", re.IGNORECASE),
    re.compile(r"\bAPI error\b", re.IGNORECASE),
    re.compile(r"\bnot signed in\b", re.IGNORECASE),
)


# ---------- subprocess wrapper ---------------------------------------------

@dataclass
class _Run:
    args: list[str]
    returncode: int
    stdout: str
    stderr: str

    @property
    def has_service_error(self) -> bool:
        if self.returncode != 0:
            return True
        combined = self.stdout + self.stderr
        return any(p.search(combined) for p in _SERVICE_ERROR_PATTERNS)


def _run_paperclip(args: list[str], timeout: float) -> _Run:
    """Run a paperclip subprocess. Returns a _Run; raises subprocess.TimeoutExpired on timeout.

    A missing `paperclip` binary returns a synthetic service-error _Run (rather
    than raising FileNotFoundError) so the caller's drop_reason is `service_error`
    rather than `internal_error` — the UI's "paperclip unavailable" banner is
    appropriate for both "binary missing" and "binary unreachable".

    The caller decides how to handle timeout (typically converting to drop_reason='timeout').
    """
    cmd = ["paperclip", "--no-repo"] + args
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError:
        return _Run(args=cmd, returncode=127, stdout="", stderr="Could not reach the server: paperclip binary not found")
    return _Run(args=cmd, returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)


# ---------- parsers --------------------------------------------------------

def _parse_lookup_pmc(stdout: str) -> str | None:
    """Extract the PMC ID from paperclip lookup pmid stdout. Returns None if no result."""
    if _NO_RESULTS_RE.search(stdout):
        return None
    m = _PMC_RE.search(stdout)
    return m.group(1) if m else None


def _parse_search(stdout: str) -> tuple[str | None, str | None]:
    """Extract (s_id, top-result PMC) from paperclip search stdout."""
    if _NO_RESULTS_RE.search(stdout):
        return (None, None)
    s_match = _S_ID_RE.search(stdout)
    pmc_match = _PMC_RE.search(stdout)
    return (s_match.group(1) if s_match else None, pmc_match.group(1) if pmc_match else None)


def _parse_map(stdout: str) -> str:
    """Extract the FIRST [success] block's body from paperclip map stdout.

    Map output structure (verified empirically):
      [progress bar lines, sometimes]
      Map complete: N/N tasks succeeded ...
      Results ID: m_xxx
      Full results: /.gxl/...

      [success] <truncated paper title>
        <extract text>  (one or more INDENTED lines)
                                  <-- blank line ends the block
      [success] next paper       <-- OR next [success]/[failure] starts
      Use: paperclip cat ...     <-- OR a footer marker

    Stop conditions: blank line, next [success]/[failure], or any line
    starting with `Use:`, `Map`, `Results`, `Full`, or `[`.
    """
    # Body lines in paperclip's [success] block are indented ≥4 spaces.
    # Wrapped title continuations (e.g. " Withania somnifera ) ...") are
    # only 1-space indented and must NOT be captured as extract.
    BODY_MIN_INDENT = 4
    lines = stdout.splitlines()
    in_block = False
    body_lines: list[str] = []
    for line in lines:
        if not in_block:
            if re.match(r"^\s*\[success\]", line):
                in_block = True
            continue
        # Inside the [success] block.
        stripped = line.strip()
        if not stripped:
            # Blank line: ends the block IF we've already started collecting body.
            # If we haven't started collecting yet, blank lines just pass through
            # (some paperclip outputs have a blank between the [success] header
            # row and the body).
            if body_lines:
                break
            continue
        leading = len(line) - len(line.lstrip(" \t"))
        # Body-indented lines are extract content regardless of what they
        # start with (so an extract starting "Results showed..." or
        # "[Not reported]" is correctly captured). Footer/sentinel checks
        # apply ONLY to non-body-indented lines.
        if leading >= BODY_MIN_INDENT:
            body_lines.append(stripped)
            continue
        # Non-body-indented line — apply footer/sentinel checks.
        if line.lstrip().startswith(("[success]", "[failure]", "Use:", "Map ", "Results ", "Full results", "[")):
            break
        # Wrapped-title continuation (1-space indent) or other unindented
        # noise. If we've already started collecting body, this signals end-
        # of-block; otherwise skip it (some outputs have noise between the
        # [success] header and the body).
        if body_lines:
            break
    if not body_lines:
        return ""
    return _strip_anchors(" ".join(body_lines))


def _strip_anchors(text: str) -> str:
    return _ANCHOR_RE.sub("", text).strip()


# ---------- local scoring (Stage A) ----------------------------------------

def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


def score_local_candidates(corpus: Corpus, q: str, n: int = 10) -> list[Paper]:
    """Top-N CSKB papers most relevant to the question by keyword scoring.

    Score per paper = sum over distinct keywords of:
      2 if keyword in lower(title)         (semantic — paper is *about* this)
    + 2 if keyword in lower(first_author)
    + 1 if keyword in lower(journal)
    + 1 if keyword in full_text            (already lowercased by KR2 normalize)

    Each keyword counted at most once per field.
    Ties broken by paper.year descending.
    """
    return [paper for paper, _ in score_local_candidates_with_breakdown(corpus, q, n=n)]


def score_local_candidates_with_breakdown(
    corpus: Corpus, q: str, n: int = 10,
) -> list[tuple[Paper, dict]]:
    """Same scoring + ranking as `score_local_candidates`, but additionally
    returns the per-keyword × per-field hit breakdown for each candidate.

    Each breakdown is a dict of shape:
        {keyword: {"title": 0|2, "author": 0|2, "journal": 0|1, "fulltext": 0|1, "score": int}, ...,
         "_total": int}
    where each per-keyword inner dict's "score" sums that keyword's contributions
    and "_total" is the paper's overall score (matches what `score_local_candidates`
    used to rank).
    """
    keywords = set(_tokenize(q))
    if not keywords:
        return []

    scored: list[tuple[int, int, str, Paper, dict]] = []
    for paper in corpus.papers_by_key.values():
        title = paper.title.lower()
        author = paper.first_author.lower()
        journal = paper.journal.lower()
        # KR2's load_corpus normalization already lowercases full_text, but
        # defensive .lower() handles externally-populated corpora (tests,
        # alternate ingestion paths) where full_text might be mixed-case.
        body_l = paper.full_text.lower() if paper.full_text else ""
        breakdown: dict = {}
        total = 0
        for kw in keywords:
            t_hit = 2 if kw in title else 0
            a_hit = 2 if kw in author else 0
            j_hit = 1 if kw in journal else 0
            f_hit = 1 if (body_l and kw in body_l) else 0
            kw_score = t_hit + a_hit + j_hit + f_hit
            breakdown[kw] = {
                "title": t_hit, "author": a_hit, "journal": j_hit,
                "fulltext": f_hit, "score": kw_score,
            }
            total += kw_score
        if total > 0:
            breakdown["_total"] = total
            # 5-tuple sort key: negative score, negative year, paper.key (string),
            # paper, breakdown. The string `paper.key` makes ties deterministic
            # without falling through to comparing Paper or dict instances
            # (which aren't orderable and would raise TypeError).
            scored.append((-total, -paper.year, paper.key, paper, breakdown))
    scored.sort(key=lambda t: (t[0], t[1], t[2]))
    return [(p, b) for _, _, _, p, b in scored[:n]]


# ---------- per-paper verification (Stage B) -------------------------------

def _verify_paper_safe(paper: Paper, deadline: float) -> PaperResult:
    """Verify a single paper. Returns PaperResult; never raises."""
    def remaining() -> float:
        return max(0.0, deadline - time.monotonic())

    try:
        if not paper.pmid:
            # Architecture decision: PMID is the only viable lookup key.
            # All 58 corpus papers have PMID; this branch is defensive.
            return PaperResult(paper=paper, drop_reason="not_in_paperclip")

        # Stage B.1: PMID lookup
        if remaining() <= 0:
            return PaperResult(paper=paper, drop_reason="timeout")
        try:
            r = _run_paperclip(["lookup", "pmid", paper.pmid], timeout=min(30, remaining()))
        except subprocess.TimeoutExpired:
            return PaperResult(paper=paper, drop_reason="timeout")
        if r.has_service_error:
            return PaperResult(paper=paper, drop_reason="service_error")
        pmc_lookup = _parse_lookup_pmc(r.stdout)
        if pmc_lookup is None:
            return PaperResult(paper=paper, drop_reason="not_in_paperclip")

        # Stage B.2: title search (exact, n=1)
        if remaining() <= 0:
            return PaperResult(paper=paper, drop_reason="timeout")
        try:
            # `-s pmc` scopes the title search to PubMed Central. Without it,
            # paperclip's default multi-source search can return a bioRxiv or
            # medRxiv hit with the same title, whose `bio_xxx` doc id won't
            # have a matching PMC and would falsely fail identifier verification.
            r2 = _run_paperclip(
                ["search", "-s", "pmc", paper.title, "-e", "-n", "1"],
                timeout=min(30, remaining()),
            )
        except subprocess.TimeoutExpired:
            return PaperResult(paper=paper, drop_reason="timeout")
        if r2.has_service_error:
            return PaperResult(paper=paper, drop_reason="service_error")
        s_id, pmc_search = _parse_search(r2.stdout)
        if s_id is None or pmc_search is None:
            return PaperResult(paper=paper, drop_reason="title_search_no_match")

        # Hard rule: same paperclip document
        if pmc_lookup != pmc_search:
            return PaperResult(paper=paper, drop_reason="identifier_mismatch_lookup_vs_search")
        # Optional cross-check against locally-stored PMC
        if paper.pmc and paper.pmc != pmc_lookup:
            return PaperResult(paper=paper, drop_reason="identifier_mismatch_local_vs_remote")

        return PaperResult(paper=paper, s_id=s_id, pmc=pmc_lookup)
    except Exception as e:  # noqa: BLE001 — pipeline must never raise
        logger.exception("verify_paper_safe internal error for %s", paper.key)
        return PaperResult(paper=paper, drop_reason="internal_error", exception=str(e))


# ---------- per-paper map (Stage C) ----------------------------------------

def _map_paper_safe(verified: PaperResult, q: str, deadline: float) -> PaperResult:
    """Map a verified paper. Returns the same PaperResult populated with `extract`,
    or with drop_reason set on failure. Never raises."""
    def remaining() -> float:
        return max(0.0, deadline - time.monotonic())

    try:
        if remaining() <= 0:
            verified.drop_reason = "timeout"
            return verified
        try:
            r = _run_paperclip(["map", "--from", verified.s_id, q], timeout=min(30, remaining()))
        except subprocess.TimeoutExpired:
            verified.drop_reason = "timeout"
            return verified
        if r.has_service_error:
            verified.drop_reason = "service_error"
            return verified
        extract = _parse_map(r.stdout)
        if not extract:
            # Map "succeeded" per exit code but parser found no content
            verified.drop_reason = "service_error"
            return verified
        verified.extract = extract
        return verified
    except Exception as e:  # noqa: BLE001
        logger.exception("map_paper_safe internal error for %s", verified.paper.key)
        verified.drop_reason = "internal_error"
        verified.exception = str(e)
        return verified


# ---------- public pipeline -------------------------------------------------

def qa_pipeline(corpus: Corpus, q: str, deadline_seconds: float = 60.0) -> QAResult:
    """Run the full search → map pipeline. Never raises."""
    start = time.monotonic()
    deadline = start + deadline_seconds
    qresult = QAResult(question=q)

    # Stage A: local scoring
    candidates = score_local_candidates(corpus, q, n=10)
    if not candidates:
        qresult.elapsed_seconds = time.monotonic() - start
        return qresult

    # Stage B: verify in parallel, in candidate order
    ex = ThreadPoolExecutor(max_workers=5)
    try:
        # Submit ALL candidates so verification is exhaustive over top-10
        future_to_paper = {ex.submit(_verify_paper_safe, p, deadline): p for p in candidates}
        done, pending = futures_wait(
            list(future_to_paper.keys()),
            timeout=max(0.0, deadline - time.monotonic()),
        )
        for f in pending:
            f.cancel()
        # Reorder to candidate order
        verify_results: list[PaperResult] = []
        for p in candidates:
            f = next(fut for fut, paper in future_to_paper.items() if paper is p)
            if f in done:
                try:
                    verify_results.append(f.result())
                except Exception as e:  # noqa: BLE001 — shouldn't happen since _verify_paper_safe never raises
                    verify_results.append(
                        PaperResult(paper=p, drop_reason="internal_error", exception=str(e))
                    )
            else:
                verify_results.append(PaperResult(paper=p, drop_reason="timeout"))
                qresult.deadline_exceeded = True
    finally:
        ex.shutdown(wait=False, cancel_futures=True)

    # Stage C: map first-5-verified, in candidate order. Mark remaining verified as not_in_top_5.
    mapped: list[PaperResult] = []
    not_top_5: list[PaperResult] = []
    other_drops: list[PaperResult] = []
    map_count = 0
    for r in verify_results:
        if r.s_id and r.drop_reason is None:
            if map_count < 5:
                mapped_result = _map_paper_safe(r, q, deadline)
                if mapped_result.extract:
                    mapped.append(mapped_result)
                else:
                    other_drops.append(mapped_result)
                map_count += 1
            else:
                r.drop_reason = "not_in_top_5_verified"
                not_top_5.append(r)
        else:
            other_drops.append(r)

    # Build partition-major, candidate-order-within-partition results.
    # mapped first, then dropped (other_drops + not_top_5 merged in candidate order).
    candidate_order = {p.key: i for i, p in enumerate(candidates)}
    mapped.sort(key=lambda r: candidate_order[r.paper.key])
    dropped = other_drops + not_top_5
    dropped.sort(key=lambda r: candidate_order[r.paper.key])
    qresult.results = mapped + dropped
    qresult.elapsed_seconds = time.monotonic() - start
    if not qresult.deadline_exceeded and any(r.drop_reason == "timeout" for r in qresult.results):
        qresult.deadline_exceeded = True
    return qresult
