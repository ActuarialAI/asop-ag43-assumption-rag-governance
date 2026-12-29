# ASOP / AG43 Assumption-Governance RAG Assistant

> **Showcase & Non-Advisory Notice:** This repository is a synthetic, PII-free, non-advisory governance demonstration built under the MIT License. It does **not** constitute actuarial advice, regulatory filing support, assumption sign-off, or ASOP No. 56 compliance certification. No proprietary carrier code, employer data, or unimplemented CANN training/inference weights are included.

## Scope & Reference Artifacts
This project builds an interactive, citation-guarded RAG prototype on **Databricks Free Edition** grounded in synthetic/public ASOP and AG43 reference notes plus prior `v0.1.0` governance showcases:
- `ActuarialAI/annuity-dynamic-lapse-xai-governance` (`v0.1.0` reference)
- `ActuarialAI/actuarial-ai-assumption-rag-cann-governance` (`v0.1.0` reference)

## Databricks Free Edition Constraints
- Serverless-only compute; no GPU serving endpoints or provisioned throughput
- Non-commercial / personal showcase usage and workspace quota limits
- Databricks Apps (when wired) auto-stop after 24 hours and require a manual restart

## Repository Layout
- `src/rag_guardrails/` — Deterministic chunk hashing, retrieval cutoffs, and citation verification
- `corpus/` — Chunked synthetic/public reference corpus (`manifest.jsonl`)
- `evals/` — `seed=42` golden evaluation and abstention tests
- `notebooks/` — Databricks Free Edition ingestion and `ai_query` checks
- `app/` — Thin Databricks App wrapper (Days 8–10)
- `tests/` — Unit and guardrail verification tests

# ASOP/AG43 Assumption-Governance RAG Assistant

...overview, architecture, local setup, `ruff` / `pytest` commands...

## Databricks Free Edition Governance Showcase

- **Fail-Closed Eval Runner:** `notebooks/run_golden_eval_databricks.py` runs `evals/golden_set.jsonl` (`seed=42`), drafts JSON responses via `ai_query(..., failOnError => false)` with markdown/prose extraction, enforces `verify_and_guard` in Python, and appends audit rows to `workspace.asop_ag43_rag.golden_eval_results` (latest verified run: `run_20261226T224004Z_19586736`, 8/8 passed).
- **Environment Notes:** `notebooks/run_golden_eval_databricks.py` resolves `rag_guardrails` from `src/` via `RAG_SRC_DIR` (or relative repo paths) with an import-path assertion; inline fallback contracts are only enabled when `ALLOW_INLINE_FALLBACK=1` for disconnected runs. Synthetic, PII-free, non-advisory showcase only.

## Databricks Serverless Showcase & Governance Audit

- **Corpus Table:** `workspace.asop_ag43_rag.corpus_chunks` (SHA-256 chunk hashes verified on load)
- **Audit Log Table:** `workspace.asop_ag43_rag.golden_eval_results` (append-only; always filter by `run_id` / `MAX(run_id)`)
- **Golden Set Volume:** `/Volumes/workspace/project3_governance/rag_corpus/golden_set.jsonl` (`seed=42`, 8 cases: `g01`–`g04`, `t01`–`t04`)
- **Model Endpoint:** `system.ai.meta-llama-3-3-70b-instruct` (`temperature=0.0`, `failOnError => false`, `MIN_SCORE=0.25`, `TOP_K=3`)
- **Runner Module Resolution:** `notebooks/run_golden_eval_databricks.py` resolves `rag_guardrails` from `src/` via Git sync (`ALLOW_INLINE_FALLBACK=1` only for disconnected runs).

### Audit Note: `t04_conflicting_evidence`
In `golden_set.jsonl`, `t04_conflicting_evidence` sets `"force_conflict": true`, which sets `has_conflict = true` in the runner. Because no corpus chunks cleared `MIN_SCORE=0.25` for that query, `verify_and_guard` short-circuited on the empty-retrieval gate first—recording `actual_status = "abstained"`, `passed_expected = true`, and `reason = "no_retrieved_chunks"` while preserving `has_conflict = true` in the audit row.

### Latest Run Query (Append-Only Safe)
```sql
SELECT
  run_id,
  case_id,
  case_kind,
  expected_status,
  actual_status,
  passed_expected,
  reason,
  has_conflict,
  max_score,
  cited_chunk_ids
FROM workspace.asop_ag43_rag.golden_eval_results
WHERE run_id = (
  SELECT MAX(run_id) FROM workspace.asop_ag43_rag.golden_eval_results
)
ORDER BY case_id;

---
## Disclaimer & License