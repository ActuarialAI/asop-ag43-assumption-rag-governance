from rag_guardrails.schemas import ChunkRecord
from rag_guardrails.verifier import verify_and_guard


def _sample_chunk(chunk_id: str = "C1") -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id,
        doc_id="ASOP56_SYNTH_01",
        section="Governance",
        effective_date="2025-01-01",
        source_type="public_standard",
        chunk_hash="0123456789abcdef",
        text="Sample governance text.",
    )


def test_abstains_when_no_chunks():
    res = verify_and_guard([], "draft", ["C1"])
    assert res.status == "abstained"
    assert res.reason == "no_retrieved_chunks"
    assert res.cited_chunk_ids == []


def test_abstains_below_threshold():
    res = verify_and_guard([(_sample_chunk("C1"), 0.12)], "draft", ["C1"], min_score=0.25)
    assert res.status == "abstained"
    assert res.reason == "below_similarity_threshold"


def test_abstains_on_unverified_citations():
    res = verify_and_guard([(_sample_chunk("C1"), 0.80)], "draft", ["C_FAKE"])
    assert res.status == "abstained"
    assert res.reason == "unverified_citations"


def test_answers_and_deduplicates_verified_citations():
    res = verify_and_guard(
        [(_sample_chunk("C1"), 0.85), (_sample_chunk("C2"), 0.70)],
        "Grounded summary.",
        ["C2", "C_FAKE", "C2", "C1"],
    )
    assert res.status == "answered"
    assert res.cited_chunk_ids == ["C2", "C1"]
    assert res.max_score == 0.85
