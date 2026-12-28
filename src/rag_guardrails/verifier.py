"""Deterministic post-generation grounding and citation verification."""

from __future__ import annotations

from .schemas import ChunkRecord, GuardedResponse


def verify_and_guard(
    query_chunks: list[tuple[ChunkRecord, float]],
    draft_answer: str,
    claimed_chunk_ids: list[str],
    min_score: float = 0.25,
    *,
    has_conflict: bool = False,
) -> GuardedResponse:
    """Fail closed if retrieval is weak/empty, conflicting, or citations are unverified."""
    if not query_chunks:
        return GuardedResponse(
            status="abstained",
            answer="Insufficient grounded evidence in the current synthetic corpus.",
            cited_chunk_ids=[],
            max_score=0.0,
            reason="no_retrieved_chunks",
        )

    max_score = max(score for _, score in query_chunks)
    retrieved_ids = {chunk.chunk_id for chunk, _ in query_chunks}

    if max_score < min_score:
        return GuardedResponse(
            status="abstained",
            answer="Retrieval confidence is below the deterministic threshold; refusing to answer.",
            cited_chunk_ids=[],
            max_score=max_score,
            reason="below_similarity_threshold",
        )

    if has_conflict:
        return GuardedResponse(
            status="abstained",
            answer=(
                "Retrieved reference chunks contain conflicting sources or effective dates; "
                "refusing to synthesize without manual review."
            ),
            cited_chunk_ids=[],
            max_score=max_score,
            reason="conflicting_evidence",
        )

    # Preserve order while deduplicating and filtering to retrieved chunk IDs.
    verified_ids = list(
        dict.fromkeys(cid for cid in claimed_chunk_ids if cid in retrieved_ids)
    )
    if not verified_ids:
        return GuardedResponse(
            status="abstained",
            answer="Model output lacked verified citations from retrieved corpus chunks.",
            cited_chunk_ids=[],
            max_score=max_score,
            reason="unverified_citations",
        )

    return GuardedResponse(
        status="answered",
        answer=draft_answer,
        cited_chunk_ids=verified_ids,
        max_score=max_score,
    )
