from __future__ import annotations

import ast
import json
from collections.abc import Callable
from pathlib import Path

import pytest


def _load_extract_json_object() -> Callable[[str | None], dict]:
    """Load `_extract_json_object` from the notebook without executing Spark cells."""
    notebook_path = (
        Path(__file__).resolve().parents[1]
        / "notebooks"
        / "run_golden_eval_databricks.py"
    )
    source = notebook_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(notebook_path))

    func_nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_extract_json_object"
    ]
    assert len(func_nodes) == 1, "Expected exactly one _extract_json_object definition"

    module_ns: dict[str, object] = {"re": __import__("re"), "json": json}
    isolated_tree = ast.Module(body=func_nodes, type_ignores=[])
    ast.fix_missing_locations(isolated_tree)
    exec(compile(isolated_tree, filename=str(notebook_path), mode="exec"), module_ns)
    fn = module_ns["_extract_json_object"]
    assert callable(fn)
    return fn  # type: ignore[return-value]


extract_json_object = _load_extract_json_object()


def test_fenced_json_block() -> None:
    raw = """```json
{
  "answer": "ASOP 56 requires documented assumption rationale.",
  "cited_chunk_ids": ["ASOP56_SYNTH_01_c00_9ec8a574"]
}
```"""
    parsed = extract_json_object(raw)
    assert parsed["answer"] == "ASOP 56 requires documented assumption rationale."
    assert parsed["cited_chunk_ids"] == ["ASOP56_SYNTH_01_c00_9ec8a574"]


def test_fenced_block_without_json_language_tag() -> None:
    raw = '```\n{"answer": "Grounded summary.", "cited_chunk_ids": []}\n```'
    assert extract_json_object(raw) == {
        "answer": "Grounded summary.",
        "cited_chunk_ids": [],
    }


def test_leading_and_trailing_prose_wrapped_json() -> None:
    raw = (
        "Here is the requested JSON payload:\n"
        '{"answer": "Use sensitivity checks.", '
        '"cited_chunk_ids": ["ASOP56_SYNTH_02_c01_34d7c271"]}\n'
        "Let me know if you need anything else."
    )
    parsed = extract_json_object(raw)
    assert parsed["cited_chunk_ids"] == ["ASOP56_SYNTH_02_c01_34d7c271"]


def test_prose_wrapped_fenced_json() -> None:
    raw = (
        "Draft response:\n"
        "```json\n"
        '{"answer": "", "cited_chunk_ids": []}\n'
        "```\n"
        "End of output."
    )
    assert extract_json_object(raw) == {"answer": "", "cited_chunk_ids": []}


@pytest.mark.parametrize("raw", [None, "", "   \n\t  "])
def test_empty_or_whitespace_draft_raises(raw: str | None) -> None:
    with pytest.raises(ValueError, match="empty_raw_draft"):
        extract_json_object(raw)


@pytest.mark.parametrize(
    "raw",
    [
        "No JSON object here at all.",
        "} backwards braces {",
        "{not valid json}",
    ],
)
def test_missing_or_malformed_json_raises(raw: str) -> None:
    with pytest.raises(ValueError):
        extract_json_object(raw)


@pytest.mark.parametrize(
    "raw",
    [
        '["ASOP56_SYNTH_01_c00_9ec8a574"]',
        '"just a string"',
        "42",
        "true",
        '```json\n["ASOP56_SYNTH_01_c00_9ec8a574"]\n```',
        '```json\n"just a string"\n```',
        "```json\n42\n```",
        "```json\ntrue\n```",
    ],
)
def test_non_object_json_raises_no_object(raw: str) -> None:
    with pytest.raises(ValueError, match="no_json_object_in_draft"):
        extract_json_object(raw)