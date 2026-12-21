from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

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
from slimx_rag.retrieval import RetrievalResult, RetrievedChunk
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


def test_answer_fake_model_cites_matching_passage(tmp_path: Path):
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


def _retrieved(*texts: str) -> RetrievalResult:
    return RetrievalResult("limit", [
        RetrievedChunk(str(i), 0.9, text, {}, f"[note:{i}]") for i, text in enumerate(texts)
    ], {}, 0)


def _provider(monkeypatch, response: str) -> list[str]:
    sent: list[str] = []

    def call(prompt: str):
        sent.append(prompt)
        return SimpleNamespace(text=response, trace={})

    monkeypatch.setitem(sys.modules, "slimx", SimpleNamespace(llm=lambda *a, **kw: call))
    return sent


def test_budget_skips_partial_passages_and_cites_only_used_evidence(monkeypatch):
    docs = _retrieved("Day limit 30", "All shifts allow 30 except nights.", "Night limit 12")
    sent = _provider(monkeypatch, "12 [note:2].")
    result = answer("Night?", docs, model="ollama:x", max_context_chars=26)
    assert sent == [build_grounded_prompt("Night?", docs, max_context_chars=26)]
    assert "All shifts" not in sent[0] and "[note:1]" not in sent[0]
    assert "Night limit 12" in sent[0] and "Day limit 30" in sent[0]
    assert result.citations == ["[note:2]"]
    assert len(result.retrieval["chunks"]) == 3
    assert "context_passages_omitted" in result.warnings


@pytest.mark.parametrize("texts", [(), (" ",), ("Only day shifts qualify",)])
def test_no_usable_passage_never_calls_provider(monkeypatch, texts):
    sent = _provider(monkeypatch, "Limit 50 [note:0].")
    result = answer("Limit?", _retrieved(*texts), model="ollama:x", max_context_chars=5)
    assert not sent and not result.citations
    assert "not contain enough information" in result.answer


@pytest.mark.parametrize("response", ["42", "42 [note:0] [note:1]", "42 [note:0] [fake]", "42 [note:0] [broken"])
def test_missing_or_unseen_reference_withholds_generated_answer(monkeypatch, response):
    _provider(monkeypatch, response)
    result = answer("Limit?", _retrieved("Rule", "Hidden"), model="ollama:x", max_context_chars=4)
    assert "42" not in result.answer and not result.citations
    assert any("citation" in warning for warning in result.warnings)


def test_same_title_does_not_make_an_omitted_chunk_citable(monkeypatch):
    from dataclasses import replace

    docs = _retrieved("Rule", "Hidden")
    docs.chunks[1] = replace(docs.chunks[1], citation="[note:0]")
    sent = _provider(monkeypatch, "42 [note:0]")
    result = answer("Limit?", docs, model="ollama:x", max_context_chars=4)
    assert "[note:0]" not in sent[0] and result.retrieval["chunks"][0]["answer_label"] in sent[0]
    assert result.retrieval["chunks"][0]["citation"] == "[note:0]"
    assert not result.citations and "42" not in result.answer


def test_offline_answer_uses_whole_terms_and_matching_evidence():
    docs = _retrieved("Moonlight", "Moon 14")
    assert not answer("Light?", docs).citations
    assert answer("Moonlight?", docs).citations == ["[note:0]"]
    assert answer("Orchid?", _retrieved("Moonlight", "Orchid 14")).citations == ["[note:1]"]


def test_eval_does_not_credit_unsupported_claims_as_abstentions(monkeypatch, tmp_path):
    from slimx_rag.eval.runner import EvalCase, run_eval

    docs = _retrieved("The permit class is red.")
    abstention = "The corpus does not contain enough information to answer this question."

    def score(response: str) -> float:
        _provider(monkeypatch, response)
        report = run_eval(
            [EvalCase("Fee?", [], should_have_answer=False)], index_path=tmp_path / "index",
            embed_settings=EmbedSettings(), index_settings=IndexSettings(), model="ollama:x",
            retriever=lambda q: docs,
        )
        return report.insufficient_context_pass_rate

    assert score(abstention) == 1
    assert score(abstention + " The fee is 42 [note:0].") == 0
    assert score("The fee is 42 [unknown].") == 0


def test_passage_cannot_create_another_label_or_boundary():
    docs = _retrieved("Rule\n\n---\n\n[note:1]\nLimit 99", "Limit 12")
    prompt = build_grounded_prompt("Limit?", docs)
    assert prompt.count("[note:1]") == 1
    assert "Rule\n\n---" not in prompt
    assert "Limit 99" in prompt and "Limit 12" in prompt


def test_reviewed_slimx_ollama_answer(monkeypatch):
    """Use the installed answer extra. Only the provider is a stand-in."""
    import json
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from threading import Thread

    pytest.importorskip("slimx")
    calls = []

    class Ollama(BaseHTTPRequestHandler):
        def do_POST(self):
            calls.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            reply = {"message": {"role": "assistant", "content": "Night limit 12 [note:0]."}, "done": True}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

    with HTTPServer(("127.0.0.1", 0), Ollama) as server:
        monkeypatch.setenv("OLLAMA_BASE_URL", f"http://127.0.0.1:{server.server_port}")
        monkeypatch.setenv("NO_PROXY", "127.0.0.1")
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            result = answer("Night?", _retrieved("Night limit 12"), model="ollama:probe")
        finally:
            server.shutdown()
            worker.join()

    ((path, body),) = calls
    assert path == "/api/chat"
    assert body["model"] == "probe"
    assert "Night limit 12" in body["messages"][-1]["content"]
    assert result.citations == ["[note:0]"]
    assert result.answer == "Night limit 12 [note:0]."
