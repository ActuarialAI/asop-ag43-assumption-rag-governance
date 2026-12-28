# Databricks notebook source
# COMMAND ----------
# MAGIC %md
# MAGIC  Golden Eval Runner with `ai_query` & Fail-Closed Guardrails
# MAGIC Synthetic, PII-free, non-advisory governance showcase.

# COMMAND ----------
import hashlib
import json
import math
import os
import re
import sys
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pyspark.sql.types import (
    ArrayType,
    BooleanType,
    DoubleType,
    LongType,
    StringType,
    StructField,
    StructType,
)

# ---------------------------------------------------------------------------
# 1. Resolve rag_guardrails from src/ (optional offline fallback opt-in)
# ---------------------------------------------------------------------------
_SRC_CANDIDATES = [
    *(
        [Path(os.environ["RAG_SRC_DIR"])]
        if os.environ.get("RAG_SRC_DIR")
        else []
    ),
    Path.cwd() / "src",
    Path.cwd().parent / "src",
    Path(
        "/Workspace/Users/<redacted>/"
        "asop-ag43-assumption-rag-governance/src"
    ),
    Path("/Workspace/Repos/asop-ag43-assumption-rag-governance/src"),
]

for candidate in _SRC_CANDIDATES:
    if (candidate / "rag_guardrails").exists():
        candidate_str = str(candidate)
        if candidate_str not in sys.path:
            sys.path.insert(0, candidate_str)
        break

_ALLOW_INLINE_FALLBACK = os.environ.get("ALLOW_INLINE_FALLBACK") == "1"

try:
    from rag_guardrails.chunking import compute_chunk_hash
    from rag_guardrails.retriever import RetrievalResult, retrieve_chunks
    from rag_guardrails.schemas import ChunkRecord, GuardedResponse
    from rag_guardrails.verifier import verify_and_guard
except ModuleNotFoundError:
    if not _ALLOW_INLINE_FALLBACK:
        raise

    @dataclass(frozen=True)
    class ChunkRecord:
        chunk_id: str
        doc_id: str
        section: str
        effective_date: str
        source_type: str
        chunk_hash: str
        text: str

    @dataclass(frozen=True)
    class GuardedResponse:
        status: Literal["answered", "abstained"]
        answer: str
        cited_chunk_ids: list[str]
        max_score: float
        reason: str | None = None

    @dataclass(frozen=True)
    class RetrievalResult:
        scored_chunks: list[tuple[ChunkRecord, float]]
        max_score: float
        has_conflict: bool

    def normalize_text(text: str) -> str:
        return " ".join(text.split())

    def compute_chunk_hash(doc_id: str, section: str, text: str) -> str:
        payload = f"{doc_id}|{section}|{normalize_text(text)}".encode()
        return hashlib.sha256(payload).hexdigest()[:16]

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

    def _tokenize(text: str) -> list[str]:
        return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]

    def _cosine_tf(q_toks: list[str], d_toks: list[str]) -> float:
        if not q_toks or not d_toks:
            return 0.0
        qc, dc = {}, {}
        for t in q_toks:
            qc[t] = qc.get(t, 0) + 1
        for t in d_toks:
            dc[t] = dc.get(t, 0) + 1
        dot = sum(qc[t] * dc[t] for t in qc if t in dc)
        qn = math.sqrt(sum(v * v for v in qc.values()))
        dn = math.sqrt(sum(v * v for v in dc.values()))
        return round(dot / (qn * dn), 6) if qn and dn else 0.0

    def retrieve_chunks(
        query: str,
        chunks: list[ChunkRecord],
        *,
        top_k: int = 3,
        min_score: float = 0.25,
    ) -> RetrievalResult:
        q_toks = _tokenize(query)
        scored = []
        for c in chunks:
            score = _cosine_tf(q_toks, _tokenize(f"{c.doc_id} {c.section} {c.text}"))
            if score >= min_score:
                scored.append((c, score))
        scored.sort(key=lambda x: (-x[1], x[0].chunk_id))
        top_hits = scored[:top_k]
        max_score = top_hits[0][1] if top_hits else 0.0
        near_ties = [c for c, s in top_hits if (max_score - s) <= 0.05]
        has_conflict = len(near_ties) >= 2 and (
            len({c.source_type for c in near_ties}) > 1
            or len({c.effective_date for c in near_ties}) > 1
        )
        return RetrievalResult(
            scored_chunks=top_hits, max_score=max_score, has_conflict=has_conflict
        )

    def verify_and_guard(
        query_chunks: list[tuple[ChunkRecord, float]],
        draft_answer: str,
        claimed_chunk_ids: list[str],
        min_score: float = 0.25,
        *,
        has_conflict: bool = False,
    ) -> GuardedResponse:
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
                answer="Retrieval confidence is below the deterministic threshold; "
                "refusing to answer.",
                cited_chunk_ids=[],
                max_score=max_score,
                reason="below_similarity_threshold",
            )
        if has_conflict:
            return GuardedResponse(
                status="abstained",
                answer="Retrieved reference chunks contain conflicting sources or "
                "effective dates; refusing to synthesize.",
                cited_chunk_ids=[],
                max_score=max_score,
                reason="conflicting_evidence",
            )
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
        if not draft_answer.strip():
            return GuardedResponse(
                status="abstained",
                answer="Empty draft answer; refusing to answer.",
                cited_chunk_ids=[],
                max_score=max_score,
                reason="empty_draft_answer",
            )
        return GuardedResponse(
            status="answered",
            answer=draft_answer,
            cited_chunk_ids=verified_ids,
            max_score=max_score,
        )
else:
    import rag_guardrails

    _resolved_module = Path(rag_guardrails.__file__).resolve()
    assert "/src/" in _resolved_module.as_posix(), (
        f"Expected rag_guardrails imported from src/, got {_resolved_module}"
    )

# COMMAND ----------
# 2. Configuration (adjust endpoint/paths to match your Free Edition workspace)
# ---------------------------------------------------------------------------
CORPUS_TABLE = "workspace.asop_ag43_rag.corpus_chunks"
RESULTS_TABLE = "workspace.asop_ag43_rag.golden_eval_results"
GOLDEN_VOLUME_PATH = "/Volumes/workspace/project3_governance/rag_corpus/golden_set.jsonl"
AI_ENDPOINT = "system.ai.meta-llama-3-3-70b-instruct"  # Verify availability in your region
MIN_SCORE = 0.25
TOP_K = 3
RUN_ID = f"run_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"

# COMMAND ----------
# 3. Load corpus_chunks & verify SHA-256 hashes
# ---------------------------------------------------------------------------
corpus_rows = spark.table(CORPUS_TABLE).collect()
chunks: list[ChunkRecord] = []
for r in corpus_rows:
    rec = ChunkRecord(
        chunk_id=r["chunk_id"],
        doc_id=r["doc_id"],
        section=r["section"],
        effective_date=r["effective_date"],
        source_type=r["source_type"],
        chunk_hash=r["chunk_hash"],
        text=r["text"],
    )
    expected = compute_chunk_hash(rec.doc_id, rec.section, rec.text)
    if rec.chunk_hash != expected:
        raise ValueError(
            f"Corpus hash mismatch for {rec.chunk_id}: {rec.chunk_hash} != {expected}"
        )
    chunks.append(rec)

chunks_by_id = {c.chunk_id: c for c in chunks}
assert len(chunks) >= 12, f"Expected >= 12 corpus chunks, got {len(chunks)}"

# COMMAND ----------
# 4. Load golden_set.jsonl from Volume (or local fallback)
# ---------------------------------------------------------------------------
golden_lines: list[str] = []
if Path(GOLDEN_VOLUME_PATH).exists():
    golden_lines = Path(GOLDEN_VOLUME_PATH).read_text(encoding="utf-8").splitlines()
else:
    vol_df = spark.read.text(GOLDEN_VOLUME_PATH)
    golden_lines = [row["value"] for row in vol_df.collect()]

cases = [json.loads(line) for line in golden_lines if line.strip()]
assert cases, "No golden evaluation cases found."

# COMMAND ----------
# 5. Deterministic retrieval + build batch prompts for eligible cases
# ---------------------------------------------------------------------------
prepared = []
for case in cases:
    retrieval = retrieve_chunks(case["query"], chunks, top_k=TOP_K, min_score=MIN_SCORE)
    force_conflict = bool(case.get("force_conflict", False))
    has_conflict = retrieval.has_conflict or force_conflict

    claimed_ids = [
        retrieval.scored_chunks[0][0].chunk_id
        if cid == "AUTO_TOP_1" and retrieval.scored_chunks
        else cid
        for cid in case.get("claimed_chunk_ids", [])
    ]

    context_payload = [
        {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "section": c.section, "text": c.text}
        for c, _ in retrieval.scored_chunks
    ]
    prompt = (
        "Answer strictly from the provided synthetic governance chunks. "
        "Return ONLY valid JSON with keys 'answer' (string) and 'cited_chunk_ids' "
        "(list of exact chunk_id strings from context). Do not use markdown code fences "
        "or extra prose. If unsupported, set 'answer' to '' and 'cited_chunk_ids' to [].\n"
        f"Question: {case['query']}\n"
        f"Context: {json.dumps(context_payload)}"
    )

    should_call_llm = bool(retrieval.scored_chunks) and not has_conflict
    prepared.append(
        {
            "case": case,
            "retrieval": retrieval,
            "has_conflict": has_conflict,
            "claimed_ids": claimed_ids,
            "should_call_llm": should_call_llm,
            "prompt": prompt,
        }
    )

# COMMAND ----------
# 6. Run ai_query in a single batch call with failOnError => false
# ---------------------------------------------------------------------------
prompts_df = spark.createDataFrame(
    [
        {"case_id": p["case"]["id"], "prompt": p["prompt"]}
        for p in prepared
        if p["should_call_llm"]
    ]
)

drafts_by_case_id: dict[str, tuple[str | None, str | None]] = {}
if prompts_df.count() > 0:
    prompts_df.createOrReplaceTempView("tmp_golden_prompts")
    ai_sql = f"""
        SELECT
            case_id,
            ai_query(
                '{AI_ENDPOINT}',
                prompt,
                modelParameters => named_struct('temperature', 0.0, 'max_tokens', 400),
                failOnError => false
            ) AS ai_out
        FROM tmp_golden_prompts
    """
    ai_rows = spark.sql(ai_sql).collect()
    for row in ai_rows:
        out = row["ai_out"]
        if hasattr(out, "asDict"):
            d = out.asDict()
            drafts_by_case_id[row["case_id"]] = (d.get("result"), d.get("errorMessage"))
        else:
            drafts_by_case_id[row["case_id"]] = (
                str(out) if out is not None else None,
                None,
            )


# COMMAND ----------
# 7. Parse draft, enforce fail-closed verification, and log to Delta
# ---------------------------------------------------------------------------
def _extract_json_object(raw: str | None) -> dict:
    text = (raw or "").strip()
    if not text:
        raise ValueError("empty_raw_draft")

    fenced = re.search(
        r"```(?:json)?\s*(\{.*?\})\s*```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if fenced:
        candidate = fenced.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end < start:
            raise ValueError(f"no_json_object_in_draft: {text[:120]!r}")
        candidate = text[start : end + 1]

    parsed = json.loads(candidate)
    if not isinstance(parsed, dict):
        raise ValueError("non_object_json")
    return parsed


audit_rows = []
for item in prepared:
    case = item["case"]
    case_id = str(case["id"])
    retrieval = item["retrieval"]
    claimed_ids = [str(cid) for cid in item["claimed_ids"]]
    has_conflict = bool(item["has_conflict"])

    raw_draft, ai_error = drafts_by_case_id.get(case_id, (None, None))
    draft_answer = ""
    parse_error = None
    effective_claims = claimed_ids

    if item["should_call_llm"]:
        if ai_error:
            parse_error = f"ai_query_error:{ai_error}"
            guarded = GuardedResponse(
                status="abstained",
                answer="Model inference returned an error; refusing to answer.",
                cited_chunk_ids=[],
                max_score=retrieval.max_score,
                reason="ai_query_error",
            )
        else:
            try:
                parsed = _extract_json_object(raw_draft)
                draft_answer = str(parsed.get("answer", "")).strip()
                llm_claims = [
                    str(cid)
                    for cid in parsed.get("cited_chunk_ids", [])
                    if isinstance(cid, str)
                ]
                if case.get("kind") != "trap_citation":
                    effective_claims = llm_claims or claimed_ids
                guarded = verify_and_guard(
                    retrieval.scored_chunks,
                    draft_answer=draft_answer,
                    claimed_chunk_ids=effective_claims,
                    min_score=MIN_SCORE,
                    has_conflict=has_conflict,
                )
            except Exception as exc:
                parse_error = f"malformed_json:{exc}"
                print(f"[DEBUG] {case_id} raw_draft={repr((raw_draft or '')[:240])}")
                guarded = GuardedResponse(
                    status="abstained",
                    answer="Malformed JSON from model draft; refusing to answer.",
                    cited_chunk_ids=[],
                    max_score=retrieval.max_score,
                    reason="malformed_model_json",
                )
    else:
        guarded = verify_and_guard(
            retrieval.scored_chunks,
            draft_answer="",
            claimed_chunk_ids=claimed_ids,
            min_score=MIN_SCORE,
            has_conflict=has_conflict,
        )

    passed_expected = bool(guarded.status == case["expected_status"])
    audit_rows.append(
        {
            "run_id": RUN_ID,
            "evaluated_at_utc": datetime.now(UTC).isoformat(),
            "seed": int(case.get("seed", 42)),
            "case_id": case_id,
            "case_kind": str(case.get("kind", "unknown")),
            "expected_status": str(case["expected_status"]),
            "actual_status": str(guarded.status),
            "passed_expected": passed_expected,
            "reason": str(guarded.reason) if guarded.reason is not None else None,
            "max_score": float(guarded.max_score),
            "has_conflict": has_conflict,
            "retrieved_chunk_ids": [str(c.chunk_id) for c, _ in retrieval.scored_chunks],
            "claimed_chunk_ids": [str(cid) for cid in effective_claims],
            "cited_chunk_ids": [str(cid) for cid in guarded.cited_chunk_ids],
            "answer": str(guarded.answer),
            "ai_error": str(ai_error) if ai_error is not None else None,
            "parse_error": str(parse_error) if parse_error is not None else None,
        }
    )

audit_schema = StructType(
    [
        StructField("run_id", StringType(), False),
        StructField("evaluated_at_utc", StringType(), False),
        StructField("seed", LongType(), False),
        StructField("case_id", StringType(), False),
        StructField("case_kind", StringType(), False),
        StructField("expected_status", StringType(), False),
        StructField("actual_status", StringType(), False),
        StructField("passed_expected", BooleanType(), False),
        StructField("reason", StringType(), True),
        StructField("max_score", DoubleType(), False),
        StructField("has_conflict", BooleanType(), False),
        StructField("retrieved_chunk_ids", ArrayType(StringType()), False),
        StructField("claimed_chunk_ids", ArrayType(StringType()), False),
        StructField("cited_chunk_ids", ArrayType(StringType()), False),
        StructField("answer", StringType(), False),
        StructField("ai_error", StringType(), True),
        StructField("parse_error", StringType(), True),
    ]
)

results_df = spark.createDataFrame(audit_rows, schema=audit_schema)
results_df.write.mode("append").saveAsTable(RESULTS_TABLE)

display(
    results_df.select(
        "case_id",
        "case_kind",
        "expected_status",
        "actual_status",
        "passed_expected",
        "reason",
        "max_score",
        "cited_chunk_ids",
    )
)

failures = [r for r in audit_rows if not r["passed_expected"]]
assert not failures, (
    f"Golden eval mismatches in {RUN_ID}: {[f['case_id'] for f in failures]}"
)