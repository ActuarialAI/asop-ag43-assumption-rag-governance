"""Typed contracts for chunked governance documents and guarded responses."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class ChunkRecord:
    chunk_id: str
    doc_id: str
    section: str
    effective_date: str
    source_type: Literal["public_standard", "synthetic_memo", "showcase_ref"]
    chunk_hash: str
    text: str


@dataclass(frozen=True)
class GuardedResponse:
    status: Literal["answered", "abstained"]
    answer: str
    cited_chunk_ids: list[str]
    max_score: float
    reason: str | None = None
