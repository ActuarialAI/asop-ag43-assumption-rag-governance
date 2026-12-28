"""Deterministic chunk ID and content-hash helpers."""

import hashlib
import re


def normalize_text(text: str) -> str:
    """Collapse internal whitespace for stable hashing across environments."""
    return re.sub(r"\s+", " ", text).strip()


def compute_chunk_hash(doc_id: str, section: str, text: str) -> str:
    """Compute a short deterministic SHA-256 digest for a chunk."""
    normalized = normalize_text(text)
    payload = f"{doc_id}|{section}|{normalized}".encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def build_chunk_id(doc_id: str, chunk_index: int, chunk_hash: str) -> str:
    """Build a readable, unique chunk identifier."""
    return f"{doc_id}_c{chunk_index:02d}_{chunk_hash[:8]}"
