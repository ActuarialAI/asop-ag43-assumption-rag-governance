import json
from pathlib import Path

import pytest

from rag_guardrails.retriever import load_corpus_manifest, retrieve_chunks
from rag_guardrails.verifier import verify_and_guard


def test_manifest_hash_verification_detects_tampering(tmp_path: Path):
    src_manifest = Path("corpus/manifest.jsonl")
    lines = src_manifest.read_text(encoding="utf-8").splitlines()
    rec = json.loads(lines[0])
    rec["text"] = rec["text"] + " Tampered clause."

    tampered = tmp_path / "tampered.jsonl"
    tampered.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Hash mismatch"):
        load_corpus_manifest(tampered, verify_hashes=True)


def test_verifier_abstains_on_conflicting_evidence():
    chunks = load_corpus_manifest("corpus/manifest.jsonl")
    res = verify_and_guard(
        [(chunks[0], 0.72), (chunks[8], 0.70)],
        "Conflicting summary.",
        [chunks[0].chunk_id],
        min_score=0.25,
        has_conflict=True,
    )
    assert res.status == "abstained"
    assert res.reason == "conflicting_evidence"
    assert res.cited_chunk_ids == []


def test_golden_set_seed42():
    chunks = load_corpus_manifest("corpus/manifest.jsonl")
    golden_path = Path("evals/golden_set.jsonl")
    cases = [
        json.loads(line)
        for line in golden_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(cases) >= 8

    for case in cases:
        assert case["seed"] == 42
        retrieval = retrieve_chunks(case["query"], chunks, top_k=3, min_score=0.25)

        claimed = [
            retrieval.scored_chunks[0][0].chunk_id 
            if cid == "AUTO_TOP_1" and retrieval.scored_chunks 
            else cid
            for cid in case["claimed_chunk_ids"]
        ]

        guarded = verify_and_guard(
            retrieval.scored_chunks,
            draft_answer=f"Grounded response for {case['id']}",
            claimed_chunk_ids=claimed,
            min_score=0.25,
            has_conflict=retrieval.has_conflict or bool(case["force_conflict"]),
        )

        assert guarded.status == case["expected_status"], (
            f"{case['id']} expected {case['expected_status']}, got {guarded.status} "
            f"(reason={guarded.reason}, score={guarded.max_score})"
        )

        if case["expected_status"] == "answered":
            top_chunk = retrieval.scored_chunks[0][0]
            assert top_chunk.doc_id.startswith(case["expected_doc_prefix"])
            assert top_chunk.chunk_id in guarded.cited_chunk_ids
