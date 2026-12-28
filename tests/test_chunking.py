import json
from pathlib import Path

from rag_guardrails.chunking import build_chunk_id, compute_chunk_hash, normalize_text


def test_normalize_and_hash_deterministic():
    h1 = compute_chunk_hash("DOC_1", "Sec A", "Hello   world\n\ntest")
    h2 = compute_chunk_hash("DOC_1", "Sec A", "Hello world test")
    assert h1 == h2
    assert len(h1) == 16
    assert normalize_text("  a\tb  ") == "a b"


def test_build_chunk_id_format():
    cid = build_chunk_id("ASOP56_SYNTH_01", 3, "abcdef1234567890")
    assert cid == "ASOP56_SYNTH_01_c03_abcdef12"


def test_manifest_jsonl_integrity():
    path = Path("corpus/manifest.jsonl")
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) >= 12

    seen_ids = set()
    for line in lines:
        rec = json.loads(line)
        expected_hash = compute_chunk_hash(rec["doc_id"], rec["section"], rec["text"])
        assert rec["chunk_hash"] == expected_hash
        assert rec["chunk_id"] not in seen_ids
        seen_ids.add(rec["chunk_id"])
