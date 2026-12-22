"""Service-boundary corrections from the ControlRoom qualification audit (2026-09-25).

Covers: authoritative per-document deletion and replacement after a lost state commit
(RAG-AUD-003), workspace/document identifier validation (RAG-AUD-004), fail-closed scope
validation and the RAG_REQUIRE_WORKSPACE_SCOPE mode (RAG-AUD-005), binary/HTML rejection by
the catch-all parsers (RAG-AUD-009), structured failure codes instead of bare 500s
(RAG-AUD-010), demo-endpoint restrictions (RAG-AUD-012), reserved caller metadata
(RAG-AUD-015) and request bounds (RAG-AUD-017).
"""

from __future__ import annotations

import errno
import importlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from slimx_rag.document import DocumentSource, parse_document
from slimx_rag.document.parser import UnsupportedDocumentError
from slimx_rag.document.structure import detect_source_type, looks_binary
from slimx_rag.index import local, make_index_backend
from slimx_rag.settings import IndexSettings

server = importlib.import_module("slimx_rag.server.app")


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setenv("RAG_INDEX_PATH", str(out / "index.jsonl"))
    monkeypatch.setenv("RAG_STATE_PATH", str(out / "index_state.json"))
    monkeypatch.setenv("RAG_EMBED_DIM", "16")
    for name in (
        "DEMO_AUTH_TOKEN",
        "RAG_AUTH_TOKEN",
        "RAG_BACKEND_CONFIG",
        "RAG_INDEX_BACKEND",
        "RAG_REQUIRE_WORKSPACE_SCOPE",
        "RAG_ALLOW_MODEL_OVERRIDE",
        "RAG_EVAL_DATASET_DIR",
        "SLIMX_LLM_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)
    server._reset_index_cache()
    return TestClient(server.app, raise_server_exceptions=False)


def _index(client: TestClient, ws: str, doc: str, text: str, metadata: dict | None = None):
    return client.post(
        "/api/index", json={"workspace_id": ws, "document_id": doc, "text": text, "metadata": metadata or {}}
    )


def _retrieve(client: TestClient, question: str, **scope: object) -> list[tuple[str, str]]:
    res = client.post("/api/retrieve", json={"question": question, "top_k": 10, **scope})
    assert res.status_code == 200, res.text
    return [(c["metadata"]["workspace_id"], c["metadata"]["document_id"]) for c in res.json()["chunks"]]


# --- RAG-AUD-003: authoritative delete / replace ------------------------------------------


_SCOPE = {"workspace_id": "w", "document_ids": ["a"]}
_QUERY = {**_SCOPE, "question": "quokka"}


def _fail_write(*args, **kwargs):
    raise OSError("injected write failure")


def _texts(client: TestClient) -> list[str]:
    result = client.post("/api/retrieve", json=_QUERY)
    assert result.status_code == 200, result.text
    return [chunk["text"] for chunk in result.json()["chunks"]]


@pytest.mark.parametrize("stage", ["first", "upsert", "text", "file", "state", "commit", "receipt", "forget"])
def test_failed_publication_preserves_committed_files(client: TestClient, monkeypatch, tmp_path, stage):
    if stage != "first":
        assert _index(client, "w", "a", "Original pelican").status_code == 200
    paths = [tmp_path / "out" / name for name in ("index.jsonl", "index_state.json", "index_build_receipt.json")]
    before = [p.read_bytes() if p.exists() else None for p in paths]
    expected = [] if stage == "first" else ["Original pelican"]

    def publish():
        if stage == "forget":
            return client.delete("/api/documents/a?workspace_id=w")
        if stage in {"file", "receipt"}:
            return client.post(
                "/api/index/file",
                data={"workspace_id": "w", "document_id": "a", "filename": "a.txt"},
                files={"file": ("a.txt", b"New quokka", "text/plain")},
            )
        return _index(client, "w", "a", "New quokka")

    with monkeypatch.context() as fault:
        backend = local.LocalJsonlIndexBackend
        if stage == "state":
            fault.setattr(server.IndexState, "save", _fail_write)
        elif stage in {"upsert", "commit", "forget"}:
            fault.setattr(backend, stage if stage == "upsert" else f"{stage}_doc_state", _fail_write)
        elif stage == "receipt":
            write = server.write_index_build_receipt

            def fail_after_receipt(*args, **kwargs):
                write(*args, **kwargs)
                _fail_write()

            fault.setattr(server, "write_index_build_receipt", fail_after_receipt)
        else:
            fault.setattr(local, "_atomic_write_lines", _fail_write)
        assert publish().status_code == 503
    assert _texts(client) == expected
    assert [p.read_bytes() if p.exists() else None for p in paths] == before
    assert _index(client, "w", "b", "Unrelated quokka").status_code == 200
    server._reset_index_cache()
    assert _texts(client) == expected
    assert publish().status_code == 200
    server._reset_index_cache()
    assert _texts(client) == ([] if stage == "forget" else ["New quokka"])
    assert _retrieve(client, "quokka", workspace_id="w", document_ids=["b"]) == [("w", "b")]
    assert client.get("/ready").status_code == 200


@pytest.mark.parametrize("stage", ["lock", "file"])
def test_storage_full_preserves_index(client, monkeypatch, stage):
    def full(*args, **kwargs):
        raise OSError(errno.ENOSPC, "private path")

    assert _index(client, "w", "a", "Original pelican").status_code == 200
    with monkeypatch.context() as fault:
        if stage == "lock":
            fault.setattr(server, "locked_index_instance", full)
        else:
            fault.setattr(local, "_atomic_write_lines", full)
        result = _index(client, "w", "a", "New quokka")
        assert result.status_code == 503
        detail = result.json()["detail"]
        assert detail["code"] == "index_storage_full"
        assert "space" in detail["owner_action"] and "private path" not in result.text
        if stage == "lock":
            assert client.get("/ready").json()["reason"] == detail["code"]
    assert _texts(client) == ["Original pelican"]


@pytest.mark.skipif(os.name != "posix", reason="POSIX publication barriers")
def test_failed_flush_rolls_back_delete(client, monkeypatch):
    assert _index(client, "w", "a", "Original pelican").status_code == 200
    root = server._index_path().parent
    original = os.fsync

    def flush(fd):
        records = list((root / ".slimx-deleted").glob("*"))
        if records and os.path.samestat(records[0].stat(), os.fstat(fd)):
            raise OSError(errno.EIO, "retirement not durable")
        original(fd)

    with monkeypatch.context() as fault:
        fault.setattr(os, "fsync", flush)
        assert client.delete("/api/documents/a?workspace_id=w").status_code == 503
    server._reset_index_cache()
    assert _texts(client) == ["Original pelican"]
    assert _index(client, "w", "a", "Replacement").status_code == 200


@pytest.mark.parametrize("redirect", ["symlink", "replacement"])
def test_recovery_rejects_replaced_state_parent(tmp_path, redirect):
    from slimx_rag.index.publication import LocalPublication

    directory = tmp_path / "state"
    directory.mkdir()
    state = directory / "state.json"
    state.write_text("original")
    index = tmp_path / "index.jsonl"
    pub = LocalPublication(index, state)
    pub.prepare(None)
    index.write_text("pending")
    old = directory.rename(tmp_path / "old")
    if redirect == "symlink":
        target = tmp_path / "unrelated"
        target.mkdir()
        try:
            directory.symlink_to(target, target_is_directory=True)
        except OSError:
            pytest.skip("fixture requires symbolic links")
    else:
        directory.mkdir()
    state.write_text("unrelated")
    with pytest.raises(ValueError):
        LocalPublication(index, state).recover(None)
    assert pub.has_pending() and index.read_text() == "pending" and state.read_text() == "unrelated"
    directory.rename(tmp_path / "other")
    old.rename(directory)
    assert pub.recover(None) and not index.exists() and state.read_text() == "original"


def test_recovery_rejects_redirected_backup(client):
    from slimx_rag.index.publication import LocalPublication

    result = _index(client, "w", "a", "Original pelican")
    pub = LocalPublication(server._index_path(), server._state_path())
    pub.prepare(result.json()["index_signature"]["index_instance_id"])
    backup = pub.directory / "0.undo"
    original = backup.rename(backup.with_suffix(".original"))
    try:
        backup.symlink_to(original)
    except OSError:
        pytest.skip("fixture requires symbolic links")
    assert client.get("/ready").status_code == 503
    assert pub.pending.is_file() and original.is_file()
    backup.unlink()
    original.rename(backup)
    assert client.get("/ready").status_code == 200
    assert _texts(client) == ["Original pelican"]

    assert client.delete("/api/documents/a?workspace_id=w").status_code == 200
    ledger = server._index_path().parent / ".slimx-deleted"
    saved = ledger.rename(ledger.with_suffix(".saved"))
    ledger.symlink_to(saved, target_is_directory=True)
    assert client.get("/ready").status_code == 503
    ledger.unlink()
    saved.rename(ledger)
    assert _index(client, "w", "a", "Retired").status_code == 409


def test_cleanup_failure_blocks_only_writes(client: TestClient, monkeypatch, caplog):
    from slimx_rag.index.publication import LocalPublication

    assert _index(client, "w", "a", "Original pelican").status_code == 200
    pub = LocalPublication(server._index_path(), server._state_path())
    with monkeypatch.context() as fault:
        fault.setattr(LocalPublication, "cleanup", _fail_write)
        assert _index(client, "w", "a", "New quokka").status_code == 200
        assert not pub.pending.exists()
        backups = {p: p.read_bytes() for p in pub.directory.iterdir()}
        assert len(backups) == 3
        server._reset_index_cache()
        assert client.get("/ready").status_code == 200
        assert _texts(client) == ["New quokka"]
        blocked = _index(client, "w", "b", "Unrelated")
        assert blocked.status_code == 503 and blocked.json()["detail"]["retryable"]
        assert {p: p.read_bytes() for p in pub.directory.iterdir()} == backups
        assert _texts(client) == ["New quokka"]
        assert "cleanup deferred" in caplog.text and "injected write failure" not in caplog.text
    assert _index(client, "w", "b", "Unrelated").status_code == 200
    assert not pub.directory.exists()
    assert _texts(client) == ["New quokka"]


def test_recovery_reuses_owned_links_and_preserves_unrelated_files(client: TestClient, monkeypatch):
    from slimx_rag.index import publication

    result = _index(client, "w", "a", "Original pelican")
    instance = result.json()["index_signature"]["index_instance_id"]
    index, state = server._index_path(), server._state_path()
    pub = publication.LocalPublication(index, state)
    pub.prepare(instance)
    old = pub.directory / "0.undo"
    staged = index.with_name(f".{index.name}.restore")
    try:
        staged.hardlink_to(old)
    except OSError:
        pytest.skip("fixture requires hard links")
    index.unlink()
    with monkeypatch.context() as fault:
        fault.setattr(publication, "_atomic_write_lines", _fail_write)
        # One interrupted relink, then a second restore with both names already linked.
        fault.setattr(publication.LocalPublication, "finish", _fail_write)
        with pytest.raises(OSError):
            pub.recover(instance)
        assert index.samefile(old) and not staged.exists()
        staged.hardlink_to(old)
        with pytest.raises(OSError):
            pub.recover(instance)
        assert index.samefile(old) and not staged.exists()
    staged.write_text("unrelated")
    index.unlink()
    pub.recover(instance)
    assert staged.read_text() == "unrelated" and not pub.pending.exists()
    server._reset_index_cache()
    assert _texts(client) == ["Original pelican"]


def test_interrupted_recovery_blocks_access_until_restored(client: TestClient, monkeypatch):
    from slimx_rag.index import publication

    assert _index(client, "w", "a", "Original pelican").status_code == 200
    with monkeypatch.context() as fault:
        fault.setattr(local.LocalJsonlIndexBackend, "commit_doc_state", _fail_write)
        fault.setattr(publication, "_restore", _fail_write)
        failed = _index(client, "w", "a", "New quokka")
        assert failed.status_code == 503 and failed.json()["detail"]["retryable"]
        server._reset_index_cache()
        assert client.get("/ready").json()["reason"] == "index_publication_incomplete"
        assert client.get("/api/config").status_code == 503
        assert client.get("/api/documents/a/chunks?workspace_id=w").status_code == 503
        assert client.post("/api/retrieve", json=_QUERY).status_code == 503
        assert client.delete("/api/documents/a?workspace_id=w").status_code == 503
        assert _index(client, "w", "b", "Unrelated").status_code == 503
    assert client.get("/ready").status_code == 200
    assert _texts(client) == ["Original pelican"]
    assert _index(client, "w", "a", "New quokka").status_code == 200
    assert _texts(client) == ["New quokka"]


def test_delete_retry_survives_reload(client: TestClient, monkeypatch, tmp_path):
    a = _index(client, "w", "a", "Original pelican").json()["doc_id"]
    assert _index(client, "w", "b", "Keep this").status_code == 200
    url = "/api/documents/a?workspace_id=w"
    with monkeypatch.context() as fault:
        fault.setattr(local, "_atomic_write_lines", _fail_write)
        assert client.delete(url).status_code == 503
    assert client.delete(url).json()["deleted_chunks"] == 1
    assert client.delete(url).json()["deleted_chunks"] == 0
    server._reset_index_cache()
    out = tmp_path / "out"
    assert a not in server.IndexState.load(out / "index_state.json").docs
    assert "pelican" not in (out / "index.jsonl").read_text()
    assert client.get("/api/documents/a/chunks?workspace_id=w").json()["chunks"] == []
    assert _texts(client) == []
    assert _retrieve(client, "pelican", workspace_id="w") == [("w", "b")]
    assert server._lexical.search("pelican", top_k=5) == []


@pytest.mark.parametrize("route,change", [("retrieve", "fail"), ("ask", "fail"), ("retrieve", "ok"), ("ask", "reset")])
def test_paused_reader_uses_authoritative_generation(client: TestClient, monkeypatch, route, change):
    assert _index(client, "w", "a", "Original pelican").status_code == 200
    assert _index(client, "other", "a", "Out of scope").status_code == 200
    paused, resume = threading.Event(), threading.Event()
    # Let the writer embed by pausing just after the query releases the model lock.
    # An admin reset needs no document embedding, so exercise it inside embed_query.
    target, method = server, "_retrieval_settings"
    if change == "reset":
        target, method = type(server.get_cached_embedder(server._embed_settings())), "embed_query"
    original = getattr(target, method)

    def pause(*args):
        result = original(*args)
        paused.set()
        assert resume.wait(10)
        return result

    monkeypatch.setattr(target, method, pause)
    with ThreadPoolExecutor(max_workers=1) as pool:
        reader = pool.submit(client.post, f"/api/{route}", json=_QUERY)
        try:
            assert paused.wait(10)
            if change == "fail":
                with monkeypatch.context() as fault:
                    fault.setattr(local, "_atomic_write_lines", _fail_write)
                    assert _index(client, "w", "a", "New quokka").status_code == 503
                # Even explicit eviction cannot revoke the reader's old reference.
                server._reset_index_cache()
            elif change == "reset":
                assert client.post("/api/admin/embedding", json={"dim": 24}).status_code == 200
            else:
                assert _index(client, "w", "a", "New quokka").status_code == 200
        finally:
            resume.set()
        res = reader.result(timeout=10)
    if change == "reset":
        assert res.status_code == 409 and res.json()["detail"]["retryable"]
        return
    assert res.status_code == 200, res.text
    chunks = (res.json() if route == "retrieve" else res.json()["retrieval"])["chunks"]
    expected = ["Original pelican" if change == "fail" else "New quokka"]
    fresh = _texts(client)
    hits = server._lexical.search("quokka", top_k=5)
    assert ([c["text"] for c in chunks], fresh, len(hits)) == (expected, expected, int(change == "ok"))
    if change == "fail":
        assert {cid for cid, _ in server._lexical.search("pelican", top_k=5)} == {chunks[0]["chunk_id"]}
        assert len(server._lexical) == 2


def _lose_state_commit(state_path: Path) -> None:
    """Simulate a crash between index save and state commit: the index keeps the chunks,
    the state forgets the document. Then force the service to reload from disk."""
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["docs"] = {}
    state_path.write_text(json.dumps(state), encoding="utf-8")
    server._reset_index_cache()


def test_delete_sweeps_chunks_after_a_lost_state_commit(client: TestClient, tmp_path: Path) -> None:
    assert _index(client, "w", "doomed", "The zebrafish enclosure is in building nine.").status_code == 200
    _lose_state_commit(tmp_path / "out" / "index_state.json")
    assert _retrieve(client, "zebrafish enclosure", workspace_id="w") == [("w", "doomed")]

    res = client.delete("/api/documents/doomed", params={"workspace_id": "w"})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["deleted_chunks"] == 1 and body["swept_chunks"] == 1 and body["total"] == 0
    assert _retrieve(client, "zebrafish enclosure", workspace_id="w") == []
    # Survives a restart: the sweep was persisted, not just applied to the hot backend.
    server._reset_index_cache()
    assert _retrieve(client, "zebrafish enclosure", workspace_id="w") == []


def test_reindex_after_a_lost_state_commit_leaves_no_stale_version(client: TestClient, tmp_path: Path) -> None:
    assert _index(client, "w", "live", "Version one mentions the axolotl tank.").status_code == 200
    _lose_state_commit(tmp_path / "out" / "index_state.json")
    res = _index(client, "w", "live", "Version two mentions the newt pond.")
    assert res.status_code == 200, res.text
    assert res.json()["total"] == 1
    assert _retrieve(client, "axolotl tank", workspace_id="w") == [("w", "live")]  # only the new chunk exists
    texts = [
        c["text"]
        for c in client.post("/api/retrieve", json={"question": "axolotl", "workspace_id": "w"}).json()["chunks"]
    ]
    assert texts == ["Version two mentions the newt pond."]


def test_delete_detailed_sweeps_on_faiss_backend_too(tmp_path: Path) -> None:
    pytest.importorskip("faiss")
    from slimx_rag.embed import EmbeddedChunk

    backend = make_index_backend(tmp_path / "index.faiss", settings=IndexSettings(backend="faiss"))
    backend.load()
    backend.upsert(
        [
            EmbeddedChunk(chunk_id="c1", text="a", vector=[1.0, 0.0], metadata={"doc_id": "d"}),
            EmbeddedChunk(chunk_id="c2", text="b", vector=[0.0, 1.0], metadata={"doc_id": "d"}),
            EmbeddedChunk(chunk_id="c3", text="c", vector=[0.5, 0.5], metadata={"doc_id": "other"}),
        ],
        skip_existing=False,
    )
    backend.commit_doc_state("d", "hash", ["c1"])  # bookkeeping knows only c1
    assert backend.delete_doc_detailed("d") == (1, 1)
    assert len(backend) == 1 and [cid for cid, _t, _m in backend.iter_chunks()] == ["c3"]


# --- RAG-AUD-004 / 005 / 017: identifiers, scope, bounds ------------------------------------


@pytest.mark.parametrize(
    "workspace_id,document_id", [("a/b", "c"), ("a", "b/c"), ("", "c"), ("  ", "c"), ("a", ""), ("a\x00", "c")]
)
def test_index_rejects_ambiguous_or_empty_identifiers(client: TestClient, workspace_id: str, document_id: str) -> None:
    res = _index(client, workspace_id, document_id, "text")
    assert res.status_code == 422, res.text
    file_res = client.post(
        "/api/index/file",
        data={"workspace_id": workspace_id, "document_id": document_id, "filename": "n.md"},
        files={"file": ("n.md", b"# hi", "text/markdown")},
    )
    assert file_res.status_code == 422, file_res.text
    detail = file_res.json()["detail"]
    # An empty multipart field is rejected by FastAPI's own validation (list-shaped detail);
    # every other bad identifier reaches the service's structured code.
    assert isinstance(detail, list) or detail["code"] == "invalid_identifier"


def test_chunks_and_delete_reject_invalid_identifiers(client: TestClient) -> None:
    assert client.get("/api/documents/x/chunks", params={"workspace_id": ""}).status_code == 422
    assert client.delete("/api/documents/x", params={"workspace_id": " "}).status_code == 422


def test_retrieve_rejects_empty_scope_values_instead_of_widening(client: TestClient) -> None:
    _index(client, "tenantA", "secret", "Tenant A secret vault code 4411.")
    _index(client, "tenantB", "public", "Tenant B public notes.")
    assert client.post("/api/retrieve", json={"question": "vault", "workspace_id": ""}).status_code == 422
    assert (
        client.post(
            "/api/retrieve", json={"question": "vault", "workspace_id": "tenantB", "document_ids": []}
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/retrieve", json={"question": "vault", "workspace_id": "tenantB", "document_ids": [""]}
        ).status_code
        == 422
    )
    assert client.post("/api/retrieve", json={"question": "   ", "workspace_id": "tenantB"}).status_code == 422
    assert (
        client.post("/api/retrieve", json={"question": "vault", "workspace_id": "tenantB", "top_k": 10**9}).status_code
        == 422
    )
    assert (
        client.post(
            "/api/retrieve", json={"question": "x" * (server.MAX_QUESTION_CHARS + 1), "workspace_id": "tenantB"}
        ).status_code
        == 422
    )
    # A valid scope still works and never crosses the workspace; document_ids alone is rejected
    # in every mode because the same document_id may exist in several workspaces.
    assert _retrieve(client, "vault code", workspace_id="tenantB") == [("tenantB", "public")]
    assert _retrieve(client, "vault code", workspace_id="tenantB", document_ids=["secret"]) == []
    assert client.post("/api/retrieve", json={"question": "vault", "document_ids": ["secret"]}).status_code == 422


def _named_pair(client, monkeypatch):
    # Make the full query favor the hall, with the garden visible only to the coffee subquery.
    def vectors(self, texts):
        return [
            ([0.0, 1.0] if "coffee" in text.lower() and "spring festival" not in text else [1.0, 0.0]) + [0.0] * 14
            for text in texts
        ]

    monkeypatch.setenv("RAG_ENABLE_LEXICAL", "0")
    monkeypatch.setattr(type(server.get_cached_embedder(server._embed_settings())), "embed_texts", vectors)
    for doc, title, sections in (
        ("hall", "North Hall", [f"Opening times and schedule for the spring festival on day {i}." for i in range(10)]),
        ("garden", "Elm Gardens", ["Coffee costs two pounds."]),
    ):
        text = f"# {title}\n\n" + "\n\n".join(f"## Item {i}\n\n{body}" for i, body in enumerate(sections))
        assert client.post(
            "/api/index/file", data={"workspace_id": "w", "document_id": doc, "title": doc + ".md"},
            files={"file": (doc + ".md", text.encode(), "text/markdown")},
        ).status_code == 200
    return {
        "question": "What is the spring festival opening schedule for North Hall? How much is coffee at Elm Gardens?",
        "workspace_id": "w", "document_ids": ["hall", "garden"], "top_k": 8,
    }


def test_named_comparison_requires_explicit_scope_and_protects_the_leading_passages(client, monkeypatch):
    payload = _named_pair(client, monkeypatch)
    initial = client.post("/api/retrieve", json=payload).json()
    assert "comparison" not in initial["trace"]
    assert all(c["metadata"]["document_id"] == "hall" for c in initial["chunks"])
    payload["compare_named_documents"] = True
    compared = client.post("/api/retrieve", json=payload).json()
    assert compared["trace"]["comparison"]["extra_searches"] == 2
    assert compared["trace"]["comparison"]["added"] == 1
    assert compared["trace"]["comparison"]["document_ids"] == ["garden", "hall"]
    assert compared["chunks"][:4] == initial["chunks"][:4]
    assert len({c["chunk_id"] for c in compared["chunks"]}) == 8
    extra = compared["chunks"][-1]
    assert "Coffee costs" in extra["text"]
    assert extra["metadata"]["score_origin"] == "comparison" and extra["metadata"]["subquery_index"] == 0
    single = client.post("/api/retrieve", json={**payload, "document_ids": ["hall"]}).json()
    assert single["trace"]["comparison"]["extra_searches"] == 0 and single["chunks"] == initial["chunks"]
    assert client.post("/api/retrieve", json={**payload, "document_ids": None}).status_code == 400
    assert client.post("/api/retrieve", json={**payload, "top_k": 5}).status_code == 400


def test_named_comparison_discards_results_when_a_source_is_deleted(client, monkeypatch):
    payload = dict(_named_pair(client, monkeypatch), compare_named_documents=True)
    ws, doc = payload["workspace_id"], payload["document_ids"][0]
    model = server.get_cached_embedder(server._embed_settings())
    encode = model.embed_query
    paused, resume = threading.Event(), threading.Event()

    def pause_subquery(text):
        if text != payload["question"]:
            paused.set()
            assert resume.wait(10)
        return encode(text)

    monkeypatch.setattr(model, "embed_query", pause_subquery)
    with ThreadPoolExecutor(max_workers=1) as pool:
        reader = pool.submit(client.post, "/api/retrieve", json=payload)
        try:
            assert paused.wait(10)
            deleted = client.delete(f"/api/documents/{doc}", params={"workspace_id": ws})
            assert deleted.status_code == 200 and deleted.json()["deleted_chunks"] > 0
        finally:
            resume.set()
        response = reader.result(timeout=10)
    assert response.status_code == 409 and "chunks" not in response.json()
    detail = response.json()["detail"]
    assert detail["code"] == "index_generation_changed_retry" and detail["retryable"] is True
    assert _retrieve(client, payload["question"], workspace_id=ws, document_ids=[doc]) == []


def test_unscoped_v6_chunk_ids_require_a_rebuild(client, monkeypatch):
    with monkeypatch.context() as legacy:
        legacy.setattr("slimx_rag.index.signature.INDEX_SHAPING_VERSION", "index-shaping-v6")
        assert _index(client, "w", "a", "quokka").status_code == 200
    server._reset_index_cache()
    ready = client.get("/ready")
    assert ready.status_code == 503 and ready.json()["reason"] == "index_signature_mismatch"
    assert client.post("/api/retrieve", json=_QUERY).status_code == 409
    assert _index(client, "w", "a", "new").status_code == 409


@pytest.mark.parametrize("upload", [False, True])
def test_identical_document_names_and_content_are_independent_across_workspaces(client, upload):
    def write(ws, text):
        if upload:
            return client.post(
                "/api/index/file", data={"workspace_id": ws, "document_id": "guide"},
                files={"file": ("guide.md", text.encode(), "text/markdown")},
            )
        return _index(client, ws, "guide", text)

    def listing(ws):
        res = client.get("/api/documents/guide/chunks", params={"workspace_id": ws})
        assert res.status_code == 200
        return res.json()["chunks"]

    for ws in ("alpha", "beta"):
        assert write(ws, "The desk opens at ten.").status_code == 200
    server._reset_index_cache()
    a, b = listing("alpha"), listing("beta")
    assert len(a) == len(b) == 1
    assert a[0]["chunk_id"] != b[0]["chunk_id"] and a[0]["parent_id"] != b[0]["parent_id"]
    for ws in ("alpha", "beta"):
        assert _retrieve(client, "desk", workspace_id=ws, document_ids=["guide"]) == [(ws, "guide")]
    assert write("alpha", "The desk opens at eleven.").status_code == 200
    assert listing("beta") == b
    assert client.delete("/api/documents/guide", params={"workspace_id": "beta"}).status_code == 200
    assert write("beta", "Late retry").status_code == 409
    server._reset_index_cache()
    assert not listing("beta") and "eleven" in listing("alpha")[0]["text"]


def test_publish_refuses_an_existing_foreign_chunk_id(client, tmp_path):
    assert _index(client, "alpha", "guide", "desk hours").status_code == 200
    index = tmp_path / "out" / "index.jsonl"
    row = json.loads(index.read_text())
    row["metadata"].update(workspace_id="beta", doc_id=server.path_id("beta/guide"))
    index.write_text(json.dumps(row) + "\n")
    server._reset_index_cache()
    retry = _index(client, "alpha", "guide", "desk hours")
    assert retry.status_code == 409 and retry.json()["detail"] == "chunk_owner_mismatch_reindex_required"
    server._reset_index_cache()
    assert _retrieve(client, "hours", workspace_id="beta") == [("beta", "guide")]


def test_stale_chunk_reference_cannot_list_or_delete_another_owners_passage(client, tmp_path):
    for ws in ("alpha", "beta"):
        assert _index(client, ws, "guide", ws + " private notes").status_code == 200
    state = tmp_path / "out" / "index_state.json"
    data = json.loads(state.read_text())
    docs = data["docs"]
    docs[server.path_id("alpha/guide")]["chunk_ids"] = docs[server.path_id("beta/guide")]["chunk_ids"]
    state.write_text(json.dumps(data))
    server._reset_index_cache()
    res = client.get("/api/documents/guide/chunks", params={"workspace_id": "alpha"})
    assert [t["text"] for t in res.json()["chunks"]] == ["alpha private notes"]
    res = client.delete("/api/documents/guide", params={"workspace_id": "alpha"})
    assert res.json()["deleted_chunks"] == 1 and res.json()["swept_chunks"] == 1
    server._reset_index_cache()
    assert _retrieve(client, "notes", workspace_id="beta") == [("beta", "guide")]


def test_require_workspace_scope_mode_fails_closed(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    _index(client, "tenantA", "secret", "Tenant A secret vault code 4411.")
    monkeypatch.setenv("RAG_REQUIRE_WORKSPACE_SCOPE", "1")
    for path in ("/api/retrieve", "/api/ask"):
        res = client.post(path, json={"question": "vault code"})
        assert res.status_code == 400, res.text
        assert res.json()["detail"]["code"] == "workspace_scope_required"
        # document_ids never replaces the workspace: rejected by validation in every mode.
        res = client.post(path, json={"question": "vault code", "document_ids": ["secret"]})
        assert res.status_code == 422
    res = client.post("/api/eval/run", json={"dataset": "examples/research_demo/eval/questions.jsonl"})
    assert res.status_code == 400 and res.json()["detail"]["code"] == "workspace_scope_required"
    assert _retrieve(client, "vault code", workspace_id="tenantA") == [("tenantA", "secret")]
    monkeypatch.delenv("RAG_REQUIRE_WORKSPACE_SCOPE")
    assert client.post("/api/retrieve", json={"question": "vault code"}).status_code == 200  # default stays permissive


# --- RAG-AUD-015: reserved metadata -----------------------------------------------------------


def test_caller_metadata_cannot_forge_identity_or_locator_fields(client: TestClient) -> None:
    res = _index(
        client,
        "wsX",
        "d1",
        "Falcon facts.",
        {
            "workspace_id": "wsY",
            "document_id": "other",
            "page": 9,
            "section": "Forged",
            "parent_id": "p#1",
            "source_title": "Forged Title",
            "chunk_id": "forged",
            "title": "Falcon Notes",
            "author": "ok",
        },
    )
    assert res.status_code == 200, res.text
    assert _retrieve(client, "falcon facts", workspace_id="wsY") == []
    chunk = client.post("/api/retrieve", json={"question": "falcon facts", "workspace_id": "wsX"}).json()["chunks"][0]
    assert chunk["chunk_id"] != "forged"
    assert chunk["metadata"]["page"] is None and chunk["metadata"]["parent_id"] != "p#1"
    assert chunk["metadata"]["section"] != "Forged"
    assert chunk["metadata"]["source_title"] == "Falcon Notes"
    assert chunk["citation"] == "[Falcon Notes]"


# --- RAG-AUD-009: binary and HTML originals --------------------------------------------------


def test_text_catch_all_rejects_binary_and_html() -> None:
    assert looks_binary(b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 4)
    assert looks_binary(b"PK\x03\x04\x00\x00zipzip")
    assert not looks_binary(b"plain text")
    assert not looks_binary("café — unicode is fine".encode())
    assert detect_source_type("page.html", None) == "html"
    assert detect_source_type("page", "text/html; charset=utf-8") == "html"
    with pytest.raises(UnsupportedDocumentError):
        parse_document(
            DocumentSource(document_id="x", filename="photo.png", content=b"\x89PNG\x00\x00" + bytes(range(256)))
        )
    with pytest.raises(UnsupportedDocumentError):
        parse_document(DocumentSource(document_id="x", filename="page.html", content=b"<html><body>hi</body></html>"))
    with pytest.raises(UnsupportedDocumentError):
        parse_document(DocumentSource(document_id="x", filename="notes.md", content=b"\x00\x01\x02binary"))
    parsed = parse_document(DocumentSource(document_id="x", filename="notes.txt", content=b"Plain notes"))
    assert parsed.parser_name == "native-text"


def test_index_file_rejects_binary_with_parse_failed_so_hosts_fall_back(client: TestClient) -> None:
    res = client.post(
        "/api/index/file",
        data={"workspace_id": "w", "document_id": "sheet", "filename": "budget.xlsx"},
        files={"file": ("budget.xlsx", b"PK\x03\x04\x00\x00" + bytes(range(256)), "application/octet-stream")},
    )
    assert res.status_code == 422, res.text
    assert res.json()["detail"].startswith("parse_failed: UnsupportedDocumentError")
    res = client.post(
        "/api/index/file",
        data={"workspace_id": "w", "document_id": "page", "filename": "page.html", "mime_type": "text/html"},
        files={"file": ("page.html", b"<html><body><script>x()</script>hello</body></html>", "text/html")},
    )
    assert res.status_code == 422 and "parse_failed" in res.text


# --- RAG-AUD-010: structured failures ------------------------------------------------------------


def test_invalid_persisted_state_yields_structured_reasons_not_500(client: TestClient, tmp_path: Path) -> None:
    assert _index(client, "w", "ok", "A healthy document about pelicans.").status_code == 200
    out = tmp_path / "out"
    state = (out / "index_state.json").read_text(encoding="utf-8")
    (out / "index_state.json").write_text("{not json", encoding="utf-8")
    server._reset_index_cache()
    res = client.post("/api/retrieve", json={"question": "pelicans", "workspace_id": "w"})
    assert res.status_code == 503 and res.json()["detail"]["code"] == "index_state_invalid"
    assert client.get("/api/documents/ok/chunks", params={"workspace_id": "w"}).status_code == 503
    assert client.delete("/api/documents/ok", params={"workspace_id": "w"}).status_code == 503
    (out / "index_state.json").write_text(state, encoding="utf-8")

    receipt = out / "index_build_receipt.json"
    good = receipt.read_text(encoding="utf-8")
    receipt.write_text("{}", encoding="utf-8")
    server._reset_index_cache()
    res = _index(client, "w", "ok2", "x")
    assert res.status_code == 409 and res.json()["detail"]["code"] == "index_build_receipt_invalid"
    receipt.write_text(good, encoding="utf-8")

    index_file = out / "index.jsonl"
    good_index = index_file.read_text(encoding="utf-8")
    index_file.write_text(good_index + "{truncated", encoding="utf-8")
    server._reset_index_cache()
    res = client.post("/api/retrieve", json={"question": "pelicans", "workspace_id": "w"})
    assert res.status_code == 503 and res.json()["detail"]["code"] == "backend_load_failed"
    index_file.write_text(good_index, encoding="utf-8")
    server._reset_index_cache()
    assert client.get("/ready").status_code == 200


def test_embedder_init_failure_is_a_structured_503(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_EMBED_PROVIDER", "hf")
    monkeypatch.setenv("RAG_HF_MODEL", "sentence-transformers/does-not-exist-anywhere")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    from slimx_rag.embed import reset_embedder_cache

    reset_embedder_cache()
    for res in (
        _index(client, "w", "d", "text"),
        client.post("/api/retrieve", json={"question": "q", "workspace_id": "w"}),
        client.post(
            "/api/index/file",
            data={"workspace_id": "w", "document_id": "f", "filename": "n.md"},
            files={"file": ("n.md", b"# hi", "text/markdown")},
        ),
    ):
        assert res.status_code == 503, res.text
        assert res.json()["detail"]["code"] == "embedder_init_failed"
    reset_embedder_cache()


# --- RAG-AUD-012: demo endpoints ----------------------------------------------------------------


def test_eval_dataset_is_confined_and_model_override_is_opt_in(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _index(client, "w", "d", "SlimX builds explicit inspectable research AI systems.")
    outside = tmp_path / "outside.jsonl"
    outside.write_text('{"question": "what?"}\n', encoding="utf-8")
    allowed = tmp_path / "datasets"
    allowed.mkdir()
    inside = allowed / "q.jsonl"
    inside.write_text('{"question": "What does SlimX build?", "expected_sources": []}\n', encoding="utf-8")
    monkeypatch.setenv("RAG_EVAL_DATASET_DIR", str(allowed))
    res = client.post("/api/eval/run", json={"dataset": str(outside)})
    assert res.status_code == 400 and res.json()["detail"]["code"] == "eval_dataset_outside_allowed_dir"
    res = client.post("/api/eval/run", json={"dataset": str(allowed / "missing.jsonl")})
    assert res.status_code == 404
    res = client.post("/api/eval/run", json={"dataset": str(inside), "model": "openai:gpt-4.1"})
    assert res.status_code == 200, res.text  # the caller's model is ignored: fake:grounded ran offline
    res = client.post(
        "/api/ask", json={"question": "What does SlimX build?", "workspace_id": "w", "model": "openai:gpt-4.1"}
    )
    assert res.status_code == 200 and res.json()["model_trace"]["provider"] == "fake"
    monkeypatch.setenv("RAG_ALLOW_MODEL_OVERRIDE", "1")
    res = client.post(
        "/api/ask", json={"question": "What does SlimX build?", "workspace_id": "w", "model": "fake:override"}
    )
    assert res.status_code == 200 and res.json()["model_trace"]["model"] == "fake:override"


# --- author-review corrections (2026-09-25) ---------------------------------------------------


def test_paragraph_boundaries_survive_in_plain_text() -> None:
    from slimx_rag.document.model import ElementType

    text = "\n\n".join(f"Paragraph {i}: the pelican colony on island {i} counted nests." for i in range(4))
    parsed = parse_document(DocumentSource(document_id="x", filename="notes.txt", content=text.encode()))
    paragraphs = [el for el in parsed.elements if el.element_type == ElementType.PARAGRAPH]
    assert len(paragraphs) == 4  # previously one block, force-split at arbitrary word positions
    assert paragraphs[0].text.startswith("Paragraph 0") and paragraphs[3].text.startswith("Paragraph 3")


def test_cp1252_and_utf8_bom_text_are_text_not_binary() -> None:
    from slimx_rag.document.structure import decode_text

    french = "Le r\u00e9glage de l'\u00e9cart de la t\u00eate laser est fix\u00e9 \u00e0 0,42 mm. " * 20
    cp1252 = french.encode("cp1252")
    assert not looks_binary(cp1252)
    assert decode_text(cp1252) == french
    bom = "\ufeffPlain notes".encode()
    assert not looks_binary(bom) and decode_text(bom) == "Plain notes"
    parsed = parse_document(DocumentSource(document_id="x", filename="notes.txt", content=cp1252))
    assert "t\u00eate laser" in parsed.pages[0].text


def test_eval_run_reports_hits_by_source_and_honours_scope(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _index(client, "w", "d", "SlimX builds explicit inspectable research AI systems.")
    _index(client, "other", "d", "Unrelated other-workspace text about pelicans.")
    allowed = tmp_path / "datasets"
    allowed.mkdir()
    dataset = allowed / "q.jsonl"
    dataset.write_text('{"question": "What does SlimX build?", "expected_sources": ["w/d"]}\n', encoding="utf-8")
    monkeypatch.setenv("RAG_EVAL_DATASET_DIR", str(allowed))
    res = client.post("/api/eval/run", json={"dataset": str(dataset), "workspace_id": "w"})
    assert res.status_code == 200, res.text
    case = res.json()["cases"][0]
    assert case["hit"] is True and case["retrieved_sources"][0] == "w/d"  # kb_relpath travels on the hybrid path
    res = client.post("/api/eval/run", json={"dataset": str(dataset), "workspace_id": "other"})
    assert res.json()["cases"][0]["retrieved_sources"] == ["other/d"]
    assert client.post("/api/eval/run", json={"dataset": str(allowed)}).status_code == 422  # a directory
    (allowed / "blank.jsonl").write_text('{"question": "   "}\n', encoding="utf-8")
    res = client.post("/api/eval/run", json={"dataset": str(allowed / "blank.jsonl")})
    assert res.status_code == 422 and res.json()["detail"]["code"] == "eval_dataset_malformed"


def test_embedding_failure_is_a_structured_retryable_503(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from slimx_rag.embed.embedder import HashEmbedder

    def boom(self, texts):  # noqa: ANN001, ANN202
        raise RuntimeError("provider timed out")

    monkeypatch.setattr(HashEmbedder, "embed_documents", boom)
    monkeypatch.setattr(HashEmbedder, "embed_texts", boom)
    res = _index(client, "w", "d", "text")
    assert res.status_code == 503, res.text
    assert res.json()["detail"]["code"] == "embedding_failed" and res.json()["detail"]["retryable"] is True
    res = client.post(
        "/api/index/file",
        data={"workspace_id": "w", "document_id": "f", "filename": "n.md"},
        files={"file": ("n.md", b"# hi\n\nbody", "text/markdown")},
    )
    assert res.status_code == 503 and res.json()["detail"]["code"] == "embedding_failed"


def test_query_dimension_mismatch_reports_embedding_dim_mismatch(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _index(client, "w", "d", "A healthy document about pelicans.").status_code == 200
    monkeypatch.setenv("RAG_EMBED_DIM", "32")
    from slimx_rag.embed import reset_embedder_cache

    reset_embedder_cache()
    res = client.post("/api/retrieve", json={"question": "pelicans", "workspace_id": "w"})
    assert res.status_code == 503 and res.json()["detail"]["code"] == "embedding_dim_mismatch"


def test_chunk_listing_is_authoritative_after_a_lost_state_commit(client: TestClient, tmp_path: Path) -> None:
    assert (
        _index(client, "w", "doomed", "First paragraph about zebrafish.\n\nSecond paragraph about newts.").status_code
        == 200
    )
    before = client.get("/api/documents/doomed/chunks", params={"workspace_id": "w"}).json()
    _lose_state_commit(tmp_path / "out" / "index_state.json")
    after = client.get("/api/documents/doomed/chunks", params={"workspace_id": "w"}).json()
    assert after["chunk_count"] == before["chunk_count"] > 0
    assert [c["chunk_id"] for c in after["chunks"]] == [c["chunk_id"] for c in before["chunks"]]


def test_identifier_that_lives_only_in_an_empty_heading_stays_reachable(client: TestClient) -> None:
    body = (
        "# Spec\n\n## Module MAX_PAYLOAD_KG\n\n### Overview\nThe module limits the carriage payload.\n\n"
        "## Other\n\n### Overview\nUnrelated overview text.\n"
    )
    res = client.post(
        "/api/index/file",
        data={"workspace_id": "w", "document_id": "spec", "filename": "spec.md", "mime_type": "text/markdown"},
        files={"file": ("spec.md", body, "text/markdown")},
    )
    assert res.status_code == 200, res.text
    chunks = client.post(
        "/api/retrieve", json={"question": "What does MAX_PAYLOAD_KG do?", "workspace_id": "w"}
    ).json()["chunks"]
    top = chunks[0]
    assert top["metadata"]["section_path"] == ["Spec", "Module MAX_PAYLOAD_KG", "Overview"]
    assert top["metadata"]["exact_match"] is True  # matched through the ancestor heading
    listing = client.get("/api/documents/spec/chunks", params={"workspace_id": "w"}).json()["chunks"]
    assert all("Module MAX_PAYLOAD_KG" not in (c["text"] or "") or "Path:" not in c["text"] for c in listing)


@pytest.mark.parametrize("file,replacement", [(False, False), (True, True)])
def test_delete_retires_inflight_and_future_ingest(client: TestClient, monkeypatch, file, replacement):
    if replacement:
        assert _index(client, "w", "a", "Original pelican").status_code == 200
        assert _index(client, "w", "a", "Updated pelican").status_code == 200

    def send():
        if file:
            return client.post(
                "/api/index/file",
                data={"workspace_id": "w", "document_id": "a", "filename": "a.txt"},
                files={"file": ("a.txt", b"Late quokka", "text/plain")},
            )
        return _index(client, "w", "a", "Late quokka")

    paused, resume = threading.Event(), threading.Event()
    publish = server._publish_document

    def pause(**kwargs):
        paused.set()
        assert resume.wait(10)
        return publish(**kwargs)

    with monkeypatch.context() as fault, ThreadPoolExecutor(max_workers=1) as pool:
        fault.setattr(server, "_publish_document", pause)
        pending = pool.submit(send)
        try:
            assert paused.wait(10)
            ack = client.delete("/api/documents/a?workspace_id=w").json()
            assert ack["deleted_chunks"] == int(replacement)
        finally:
            resume.set()
        late = pending.result(timeout=10)

    server._reset_index_cache()
    for response in (late, send()):
        assert response.status_code == 409, response.text
        assert response.json()["detail"] == {"code": "document_deleted", "retryable": False}
    assert ack["workspace_id"] == "w" and ack["deletion_fenced"] is True
    assert _texts(client) == []
    assert _index(client, "other", "a", "Allowed").status_code == 200
    assert client.post("/api/admin/embedding", json={"dim": 24}).status_code == 200
    assert send().json()["detail"]["code"] == "document_deleted"
    assert _index(client, "w", "new", "Recreated").status_code == 200


def test_delete_commit_failure_and_cli_rebuild(client, tmp_path, monkeypatch, caplog):
    from slimx_rag.cli import main
    from slimx_rag.index.publication import LocalPublication

    assert _index(client, "w", "a.md", "Pelican").status_code == 200
    pub = LocalPublication(server._index_path(), server._state_path())
    unlink = Path.unlink

    def interrupt(path, *args, **kwargs):
        if path == pub.pending:
            raise OSError("marker removal interrupted")
        unlink(path, *args, **kwargs)

    url = "/api/documents/a.md?workspace_id=w"
    with monkeypatch.context() as fault:
        fault.setattr(Path, "unlink", interrupt)
        assert client.delete(url).status_code == 503
        assert client.get("/ready").status_code == 503
    assert _retrieve(client, "Pelican", workspace_id="w") == [("w", "a.md")]
    assert _index(client, "w", "a.md", "Still live").status_code == 200
    assert client.delete(url).json()["deletion_fenced"] is True
    kb = tmp_path / "kb"
    (kb / "w").mkdir(parents=True)
    file = kb / "w" / "a.md"
    file.write_text("Old export")
    args = ["run", "--kb-dir", str(kb), "--out-dir", str(tmp_path / "out"), "--reindex"]
    assert main(args) == 1 and "document_deleted" in caplog.text
    file.rename(kb / "w" / "fresh.md")
    assert main(args) == 0
    assert _index(client, "w", "a.md", "Retry").json()["detail"]["code"] == "document_deleted"


@pytest.mark.parametrize("restore", ["index", "state", "ledger", "mismatched-row"])
def test_retired_identity_blocks_mixed_restore(client: TestClient, restore: str, monkeypatch: pytest.MonkeyPatch):
    if restore == "ledger":
        monkeypatch.setenv("RAG_INDEX_BACKEND", "LOCAL")
    assert _index(client, "w", "a", "Retired quokka").status_code == 200
    assert _index(client, "w", "b", "Live quokka").status_code == 200
    index, state = server._index_path(), server._state_path()
    rows = [json.loads(line) for line in index.read_text().splitlines()]
    for row in rows:
        if row["metadata"]["document_id"] == "a":
            row["metadata"]["doc_id"] = server.path_id("w/other")
    snapshots = {
        "index": (index, index.read_bytes()),
        "state": (state, state.read_bytes()),
        "mismatched-row": (index, b"\n".join(json.dumps(row).encode() for row in rows)),
    }
    if restore == "ledger":
        # Importing a newer retirement into an already warm generation must invalidate it.
        assert client.delete("/api/documents/absent?workspace_id=w").status_code == 200
        assert ("w", "a") in _retrieve(client, "quokka", workspace_id="w")
        (index.parent / ".slimx-deleted" / server.path_id("w/a")).touch()
    else:
        assert client.delete("/api/documents/a?workspace_id=w").status_code == 200
        path, data = snapshots[restore]
        path.write_bytes(data)
        server._reset_index_cache()
    assert client.get("/ready").status_code == 503
    assert client.post("/api/retrieve", json=_QUERY).status_code == 503
    assert client.get("/api/documents/a/chunks?workspace_id=w").status_code == 503


def test_restore_without_format_fence_cannot_reopen_retired_generation(client: TestClient):
    assert _index(client, "w", "a", "Retained quokka").status_code == 200
    marker = server._index_instance_id_path()
    unfenced = marker.read_bytes()
    assert client.delete("/api/documents/never-indexed?workspace_id=w").status_code == 200
    fenced = marker.read_bytes()
    marker.write_bytes(unfenced)
    assert client.get("/ready").status_code == 503
    marker.write_bytes(fenced)
    assert _retrieve(client, "quokka", workspace_id="w") == [("w", "a")]
    assert _index(client, "w", "never-indexed", "Stale retry").status_code == 409


def test_waiting_query_runs_before_large_write_finishes(client, monkeypatch):
    assert _index(client, "w", "a", "original quokka").status_code == 200
    model = server.get_cached_embedder(server._embed_settings())
    started, waiting = threading.Event(), threading.Event()
    calls = []
    encode = model.embed_documents
    query = model.embed_query
    wait = server._embeddings.condition.wait

    def documents(texts):
        calls.append(len(texts))
        if not started.is_set():
            started.set()
            assert waiting.wait(5)
        return encode(texts)

    def observe(timeout):
        waiting.set()
        return wait(timeout)

    def read(text):
        calls.append("query")
        return query(text)

    monkeypatch.setattr(server._embeddings.condition, "wait", observe)
    monkeypatch.setattr(model, "embed_documents", documents)
    monkeypatch.setattr(model, "embed_query", read)
    with ThreadPoolExecutor(2) as pool:
        write = pool.submit(_index, client, "w", "a", "new quokka " * 1300)
        assert started.wait(5)
        read_back = pool.submit(client.post, "/api/retrieve", json=_QUERY)
        assert write.result(timeout=10).status_code == 200
        assert read_back.result(timeout=10).status_code == 200
    assert calls[:2] == [1, "query"]
    assert len(calls) > 2


def test_admission_checks_auth_before_parsing_the_body(client, monkeypatch):
    monkeypatch.setenv("RAG_AUTH_TOKEN", "test-token")
    headers = {"content-type": "application/json"}
    for path in ("/api/index", "/api/retrieve", "/api/ask"):
        assert client.post(path, content=b"{", headers=headers).status_code == 401


def test_disconnect_during_embedding_keeps_the_previous_document(client, monkeypatch):
    import asyncio

    assert _index(client, "w", "a", "original quokka").status_code == 200
    model = server.get_cached_embedder(server._embed_settings())
    encode = model.embed_documents
    started, delivered = threading.Event(), threading.Event()
    calls = []

    def disconnect(texts):
        calls.append(len(texts))
        started.set()
        delivered.wait(2)  # Let the ASGI server deliver the disconnect during this batch.
        return encode(texts)

    monkeypatch.setattr(model, "embed_documents", disconnect)

    async def run():
        body = json.dumps({"workspace_id": "w", "document_id": "a", "text": "replacement " * 1300}).encode()
        scope = {
            "type": "http", "method": "POST", "path": "/api/index", "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
        }
        messages = [{"type": "http.request", "body": body}]

        async def receive():
            if messages:
                return messages.pop()
            assert await asyncio.to_thread(started.wait, 2)
            asyncio.get_running_loop().call_soon(delivered.set)
            return {"type": "http.disconnect"}

        async def send(message):
            pass

        await server.app(scope, receive, send)

    asyncio.run(run())
    assert calls == [1]
    assert _texts(client) == ["original quokka"]
    assert _index(client, "w", "a", "success").status_code == 200


def test_generation_admission_reserves_capacity_for_reads(client, monkeypatch):
    assert _index(client, "w", "a", "quokka").status_code == 200
    monkeypatch.setenv("SLIMX_LLM_MODEL", "fake:grounded")
    started, release = threading.Event(), threading.Event()
    original = server.answer

    def wait(*args, **kwargs):
        if not started.is_set():
            started.set()
            assert release.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(server, "answer", wait)
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(client.post, "/api/ask", json=_QUERY)
        try:
            assert started.wait(5)
            busy = client.post("/api/ask", content=b"{", headers={"content-type": "application/json"})
            assert busy.status_code == 503
            assert busy.json()["detail"] == {"code": "generation_busy", "retryable": True}
            assert _texts(client) == ["quokka"]
        finally:
            release.set()
        assert first.result().status_code == 200
    assert client.post("/api/ask", json=_QUERY).status_code == 200
