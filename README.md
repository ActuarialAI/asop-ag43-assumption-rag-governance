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
