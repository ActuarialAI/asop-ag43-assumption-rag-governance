import json

from rag_guardrails.retriever import RetrievalResult
from rag_guardrails.schemas import ChunkRecord, GuardedResponse
from rag_guardrails.verifier import verify_and_guard


def parse_and_verify_draft(
    draft_json: str | None,
    retrieval: RetrievalResult,
    corpus_by_id: dict[str, ChunkRecord],
    *,
    min_score: float = 0.25,
    force_conflict: bool = False,
) -> GuardedResponse:
    """Parse ai_query JSON safely and run deterministic fail-closed verification."""
    if not retrieval.scored_chunks:
        return verify_and_guard([], "", [], min_score=min_score)

    max_score = retrieval.max_score
    has_conflict = retrieval.has_conflict or force_conflict

    if not draft_json:
        return GuardedResponse(
            status="abstained",
            answer="Empty model response; refusing to answer without grounded output.",
            cited_chunk_ids=[],
            max_score=max_score,
            reason="empty_model_output",
        )

    try:
        payload = json.loads(draft_json)
    except (json.JSONDecodeError, TypeError):
        return GuardedResponse(
            status="abstained",
            answer="Malformed JSON from model draft; refusing to answer.",
            cited_chunk_ids=[],
            max_score=max_score,
            reason="malformed_model_json",
        )

    if not isinstance(payload, dict):
        return GuardedResponse(
            status="abstained",
            answer="Unexpected model payload shape; refusing to answer.",
            cited_chunk_ids=[],
            max_score=max_score,
            reason="invalid_model_payload",
        )

    draft_answer = str(payload.get("answer", "")).strip()
    raw_ids = payload.get("cited_chunk_ids", [])
    claimed_ids = ([cid for cid in raw_ids if isinstance(cid, str)] 
                if isinstance(raw_ids, list) 
                else []
    )    
    # Map claimed IDs to known ChunkRecord objects (keeping retrieved chunks available for scoring)
    mapped_chunks = [
        (corpus_by_id[cid], score)
        for cid in claimed_ids
        if cid in corpus_by_id
        for chunk, score in retrieval.scored_chunks
        if chunk.chunk_id == cid
    ]
    chunks_for_verifier = mapped_chunks or retrieval.scored_chunks

    return verify_and_guard(
        chunks_for_verifier,
        draft_answer=draft_answer,
        claimed_chunk_ids=claimed_ids,
        min_score=min_score,
        has_conflict=has_conflict,
    )