from __future__ import annotations

from pathlib import Path

import pytest

from slimx_rag.answer import (
    answer,
    build_grounded_prompt,
    default_max_context_chars_for_model,
    default_max_tokens_for_model,
    default_timeout_for_model,
)
from slimx_rag.embed import EmbeddedChunk
from slimx_rag.index import make_index_backend
from slimx_rag.retrieve import retrieve
from slimx_rag.settings import EmbedSettings, IndexSettings


def test_retrieve_returns_citation_metadata(tmp_path: Path):
    index_path = tmp_path / "index.jsonl"
    idx = make_index_backend(index_path, settings=IndexSettings(backend="local"))
    idx.load()
    idx.set_embed_config(EmbedSettings(provider="hash", dim=8))
    idx.upsert([
        EmbeddedChunk(
            chunk_id="c1",
            vector=[1.0] * 8,
            text="SlimX is explicit and inspectable.",
            metadata={"kb_relpath": "docs/slimx.md", "chunk_index": 0},
        )
    ])
    idx.save()

    result = retrieve(
        "SlimX",
        index_path=index_path,
        embed_settings=EmbedSettings(provider="hash", dim=8),
        index_settings=IndexSettings(backend="local"),
    )

    assert result.query == "SlimX"
    assert result.chunks[0].citation == "[docs/slimx.md:0]"
    assert result.elapsed_ms >= 0


def test_retrieve_rejects_ambiguous_scope_and_cuts_only_after_filtering(tmp_path: Path):
    path = tmp_path / "index.jsonl"
    settings = IndexSettings(backend="local")
    idx = make_index_backend(path, settings=settings)
    idx.upsert([
        EmbeddedChunk(cid, [1.0, 0.0], cid, {"workspace_id": ws, "document_id": doc})
        for cid, ws, doc in [("a", "other", "d"), ("b", "mine", "e"), ("z", "mine", "d"), ("c", "mine", "d")]
    ])

    def search(ws, docs):
        return retrieve(
            "quota", index_path=path, backend=idx, workspace_id=ws, document_ids=docs, top_k=1,
            embed_settings=EmbedSettings(provider="hash", dim=2), index_settings=settings,
        ).chunks

    for ws, docs in [(None, ["d"]), ("", None), ("mine", []), ("mine", [""])]:
        with pytest.raises(ValueError):
            search(ws, docs)
    assert search("mine", ["absent"]) == []
    assert [r.chunk_id for r in search("mine", ["d"])] == ["c"]


def test_answer_fake_model_warns_when_missing_citation(tmp_path: Path):
    index_path = tmp_path / "index.jsonl"
    idx = make_index_backend(index_path, settings=IndexSettings(backend="local"))
    idx.load()
    idx.set_embed_config(EmbedSettings(provider="hash", dim=4))
    idx.upsert([
        EmbeddedChunk(
            chunk_id="c1",
            vector=[1.0, 0.0, 0.0, 0.0],
            text="Research assistants need citations.",
            metadata={"kb_relpath": "research.md", "chunk_index": 1},
        )
    ])
    idx.save()
    retrieval = retrieve(
        "citations",
        index_path=index_path,
        embed_settings=EmbedSettings(provider="hash", dim=4),
        index_settings=IndexSettings(backend="local"),
    )

    result = answer("citations", retrieval, model="fake:grounded")

    assert "[research.md:1]" in result.answer
    assert result.citations == ["[research.md:1]"]
    assert result.retrieval["query"] == "citations"


def test_grounded_prompt_contains_context_and_instruction():
    retrieval = type("R", (), {
        "chunks": [
            type("C", (), {"citation": "[a.md:0]", "score": 0.9, "text": "Alpha"})()
        ]
    })()

    prompt = build_grounded_prompt("What?", retrieval)  # type: ignore[arg-type]

    assert "Answer only from the retrieved context" in prompt
    assert "[a.md:0]" in prompt
    assert "Alpha" in prompt


def test_ollama_uses_longer_default_timeout():
    assert default_timeout_for_model("ollama:llama3.1") == 180.0
    assert default_timeout_for_model("openai:gpt-4.1-mini") is None


def test_ollama_uses_smaller_local_generation_defaults():
    assert default_max_tokens_for_model("ollama:llama3.2:3b") == 256
    assert default_max_context_chars_for_model("ollama:llama3.2:3b") == 3000
    assert default_max_tokens_for_model("openai:gpt-4.1-mini") == 700


def test_grounded_prompt_can_limit_context_chars():
    retrieval = type("R", (), {
        "chunks": [
            type("C", (), {"citation": "[a.md:0]", "score": 0.9, "text": "A" * 10})(),
            type("C", (), {"citation": "[b.md:0]", "score": 0.8, "text": "B" * 10})(),
        ]
    })()

    prompt = build_grounded_prompt("What?", retrieval, max_context_chars=12)  # type: ignore[arg-type]

    assert "A" * 10 in prompt
    assert "BB" in prompt
    assert "B" * 3 not in prompt
