"""Deterministic corpus loader and token-overlap retriever for guardrail evaluation."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from .chunking import compute_chunk_hash
from .schemas import ChunkRecord

_TOKEN_RE = re.compile(r"[a-z0-9_]+")

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "with",
    }
)


def tokenize(text: str) -> list[str]:
    """Extract normalized lowercase tokens excluding basic stopwords."""
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS]


@dataclass(frozen=True)
class RetrievalResult:
    scored_chunks: list[tuple[ChunkRecord, float]]
    max_score: float
    has_conflict: bool


def load_corpus_manifest(
    manifest_path: str | Path = "corpus/manifest.jsonl",
    *,
    verify_hashes: bool = True,
) -> list[ChunkRecord]:
    """Load JSONL chunks and optionally verify stored SHA-256 content hashes."""
    path = Path(manifest_path)
    records: list[ChunkRecord] = []

    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw_line.strip():
            continue
        payload = json.loads(raw_line)
        record = ChunkRecord(
            chunk_id=payload["chunk_id"],
            doc_id=payload["doc_id"],
            section=payload["section"],
            effective_date=payload["effective_date"],
            source_type=payload["source_type"],
            chunk_hash=payload["chunk_hash"],
            text=payload["text"],
        )
        if verify_hashes:
            expected_hash = compute_chunk_hash(record.doc_id, record.section, record.text)
            if record.chunk_hash != expected_hash:
                raise ValueError(
                    f"Hash mismatch at line {line_no} ({record.chunk_id}): "
                    f"expected {expected_hash}, got {record.chunk_hash}"
                )
        records.append(record)

    return records


def _cosine_tf_score(query_tokens: list[str], doc_tokens: list[str]) -> float:
    if not query_tokens or not doc_tokens:
        return 0.0

    q_counts: dict[str, int] = {}
    for tok in query_tokens:
        q_counts[tok] = q_counts.get(tok, 0) + 1

    d_counts: dict[str, int] = {}
    for tok in doc_tokens:
        d_counts[tok] = d_counts.get(tok, 0) + 1

    dot = sum(q_counts[tok] * d_counts[tok] for tok in q_counts if tok in d_counts)
    q_norm = math.sqrt(sum(v * v for v in q_counts.values()))
    d_norm = math.sqrt(sum(v * v for v in d_counts.values()))
    if q_norm == 0.0 or d_norm == 0.0:
        return 0.0
    return round(dot / (q_norm * d_norm), 6)


def retrieve_chunks(
    query: str,
    chunks: list[ChunkRecord],
    *,
    top_k: int = 3,
    min_score: float = 0.25,
) -> RetrievalResult:
    """Rank chunks deterministically and flag source/date conflicts among top hits."""
    q_tokens = tokenize(query)
    scored: list[tuple[ChunkRecord, float]] = []

    for chunk in chunks:
        doc_tokens = tokenize(f"{chunk.doc_id} {chunk.section} {chunk.text}")
        score = _cosine_tf_score(q_tokens, doc_tokens)
        if score >= min_score:
            scored.append((chunk, score))

    scored.sort(key=lambda item: (-item[1], item[0].chunk_id))
    top_hits = scored[:top_k]
    max_score = top_hits[0][1] if top_hits else 0.0

    # Flag conflicting evidence if top hits span multiple source types or effective dates
    # with nearly tied scores (within 0.05 of the top score).
    near_ties = [chunk for chunk, score in top_hits if (max_score - score) <= 0.05]
    distinct_sources = {c.source_type for c in near_ties}
    distinct_dates = {c.effective_date for c in near_ties}
    has_conflict = len(near_ties) >= 2 and (len(distinct_sources) > 1 or len(distinct_dates) > 1)

    return RetrievalResult(
        scored_chunks=top_hits,
        max_score=max_score,
        has_conflict=has_conflict,
    )
