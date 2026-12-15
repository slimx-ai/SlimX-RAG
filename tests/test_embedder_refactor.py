"""Embedder refactor: document/query split, prefixes, dim/seq exposure, cache, tokens."""

from __future__ import annotations

import sys
import types
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from langchain_core.documents import Document

from slimx_rag.embed import (
    HashEmbedder,
    HuggingFaceEmbedder,
    embed_chunks,
    get_cached_embedder,
    make_embedder,
    reset_embedder_cache,
)
from slimx_rag.settings import EmbedConfigError, EmbedSettings


class _FakeTokenizer:
    def encode(self, text: str) -> list[str]:
        return text.split()

    def get_vocab(self) -> dict[str, int]:
        return {"a": 0, "b": 1, "c": 2}


class _FakeST:
    """SentenceTransformers stand-in WITHOUT encode_query/encode_document (prefix path)."""

    last_inputs: list[str] | None = None
    last_normalize: bool | None = None

    def __init__(self, model: str, device: str | None = None, **kwargs: object) -> None:
        self.tokenizer = _FakeTokenizer()

    def encode(self, texts, normalize_embeddings=False, show_progress_bar=False):  # noqa: ANN001
        _FakeST.last_inputs = list(texts)
        _FakeST.last_normalize = normalize_embeddings
        return [[float(len(t)), 0.0, 1.0] for t in texts]

    def get_sentence_embedding_dimension(self) -> int:
        return 3

    def get_max_seq_length(self) -> int:
        return 128

    def _first_module(self) -> object:
        config = types.SimpleNamespace(_commit_hash="fake-model-commit")
        return types.SimpleNamespace(auto_model=types.SimpleNamespace(config=config))


class _FakeST2:
    """Stand-in WITH encode_query/encode_document so we can prove they're preferred."""

    def __init__(self, model: str, device: str | None = None, **kwargs: object) -> None:
        self.tokenizer = _FakeTokenizer()

    def encode(self, texts, **_k):  # noqa: ANN001
        return [[1.0] for _ in texts]

    def encode_document(self, texts, **_k):  # noqa: ANN001
        return [[2.0] for _ in texts]

    def encode_query(self, texts, **_k):  # noqa: ANN001
        return [[3.0] for _ in texts]

    def get_sentence_embedding_dimension(self) -> int:
        return 1

    def get_max_seq_length(self) -> int:
        return 64

    def _first_module(self) -> object:
        config = types.SimpleNamespace(_commit_hash="fake-model-commit")
        return types.SimpleNamespace(auto_model=types.SimpleNamespace(config=config))


def _install(monkeypatch: pytest.MonkeyPatch, st_cls: type) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=st_cls))
    reset_embedder_cache()


def test_document_and_query_prefixes_applied(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _FakeST)
    emb = make_embedder(EmbedSettings(provider="hf", hf_model="m", query_prefix="query: ", document_prefix="passage: "))
    emb.embed_documents(["doc text"])
    assert _FakeST.last_inputs == ["passage: doc text"]
    assert _FakeST.last_normalize is True  # normalize_embeddings default True
    emb.embed_query("q")
    assert _FakeST.last_inputs == ["query: q"]


def test_dim_and_max_seq_length_exposed(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _FakeST)
    emb = make_embedder(EmbedSettings(provider="hf", hf_model="m"))
    assert emb.dim == 3
    assert emb.max_seq_length == 128


def test_encode_query_document_preferred_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _FakeST2)
    emb = make_embedder(EmbedSettings(provider="hf", hf_model="m"))
    assert emb.embed_documents(["d"]) == [[2.0]]  # encode_document path
    assert emb.embed_query("q") == [3.0]  # encode_query path


def test_query_during_chunk_count_uses_the_same_tokenizer_safely(monkeypatch: pytest.MonkeyPatch) -> None:
    counting, release, querying = Event(), Event(), Event()

    class BusyTokenizer(_FakeTokenizer):
        def encode(self, text: str, **kwargs: object) -> list[str]:
            if text == "document":
                counting.set()
                release.wait(5)
            elif counting.is_set() and not release.is_set():
                raise RuntimeError("Already borrowed")
            return text.split()

    class Model(_FakeST):
        def __init__(self, *args, **kwargs):
            self.tokenizer = BusyTokenizer()

        def encode(self, texts, **kwargs):
            querying.set()
            return [[float(len(self.tokenizer.encode(text)))] for text in texts]

    _install(monkeypatch, Model)
    model = get_cached_embedder(EmbedSettings(provider="hf", hf_model="m"))
    counter = model.token_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        count = pool.submit(counter.count, "document")
        try:
            assert counting.wait(5)
            query = pool.submit(model.embed_query, "two words")
            querying.wait(0.25)
        finally:
            release.set()
        assert query.result() == [2.0]
        assert count.result() == 1


def test_token_counter_uses_embedding_tokenizer(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _FakeST)
    counter = make_embedder(EmbedSettings(provider="hf", hf_model="m")).token_counter()
    assert counter.count("a b c d") == 4
    assert counter.max_tokens == 128
    assert counter.version == "embedding-tokenizer-v1"
    assert counter.identity.startswith("hf:m@model:fake-model-commit:")
    assert "@unpinned" not in counter.identity
    assert ":vocab:" in counter.identity


def test_token_counter_prefers_resolved_model_commit_over_mutable_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _ResolvedTokenizer(_FakeTokenizer):
        init_kwargs = {"revision": "main", "_commit_hash": "tokenizer-commit"}

    class _ResolvedST(_FakeST):
        def __init__(self, model: str, device: str | None = None, **kwargs: object) -> None:
            self.tokenizer = _ResolvedTokenizer()

        def _first_module(self) -> object:
            config = types.SimpleNamespace(_commit_hash="model-commit")
            return types.SimpleNamespace(auto_model=types.SimpleNamespace(config=config))

    _install(monkeypatch, _ResolvedST)
    counter = make_embedder(EmbedSettings(provider="hf", hf_model="m")).token_counter()

    assert counter.identity.startswith("hf:m@model:model-commit:")
    assert "@main" not in counter.identity
    assert "@tokenizer-commit" in counter.identity
    assert ":vocab:" in counter.identity


def _hf_embedder(revision: str) -> HuggingFaceEmbedder:
    """Build the hf embedder directly (no settings validation) to test the counter's own rules."""
    return HuggingFaceEmbedder(
        model="m", device=None, normalize_embeddings=True, query_prefix="", document_prefix="", revision=revision
    )


def test_unpinned_hf_counter_rejects_unresolved_model_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _UnresolvedST(_FakeST):
        def _first_module(self) -> object:
            raise AttributeError("no resolved model commit")

    _install(monkeypatch, _UnresolvedST)

    # The settings guard fires first on every construction path (RAG-AUD-057/059) ...
    with pytest.raises(EmbedConfigError):
        make_embedder(EmbedSettings(provider="hf", hf_model="m", revision="main"))
    # ... and the counter keeps its own guard when an embedder is built directly.
    with pytest.raises(RuntimeError, match="model revision identity"):
        _hf_embedder("main").token_counter()


@pytest.mark.parametrize("revision", ["a" * 40, "B" * 64])
def test_hf_counter_accepts_explicit_immutable_commit_when_runtime_hash_is_unavailable(
    monkeypatch: pytest.MonkeyPatch, revision: str
) -> None:
    class _UnresolvedST(_FakeST):
        def _first_module(self) -> object:
            raise AttributeError("no runtime commit metadata")

    _install(monkeypatch, _UnresolvedST)
    # The counter accepts any explicit immutable hash; the settings contract is narrower (an
    # exact 40-hex Hugging Face commit), so the 64-hex variant bypasses make_embedder.
    counter = _hf_embedder(revision).token_counter()

    assert f"@model:{revision.lower()}:" in counter.identity
    assert "@main" not in counter.identity


def test_hash_token_counter_is_heuristic() -> None:
    counter = HashEmbedder(dim=8).token_counter()
    assert counter.count("one two three") == 3
    assert counter.version == "heuristic-counter-v1"


def test_cache_reuses_instance_and_keys_on_vector_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _FakeST)
    s = EmbedSettings(provider="hf", hf_model="m")
    a = get_cached_embedder(s)
    assert get_cached_embedder(s) is a  # same key -> reused, not reconstructed
    other = get_cached_embedder(EmbedSettings(provider="hf", hf_model="m", normalize_embeddings=False))
    assert other is not a  # a vector-affecting change -> distinct instance
    reset_embedder_cache()
    assert get_cached_embedder(s) is not a  # cleared


def test_embed_chunks_uses_document_path_hash() -> None:
    chunks = [Document(page_content="hello", metadata={"chunk_id": "c1"})]
    out = list(embed_chunks(iter(chunks), settings=EmbedSettings(provider="hash", dim=8)))
    assert len(out) == 1
    assert len(out[0].vector) == 8
    assert out[0].chunk_id == "c1"


def test_concurrent_first_load_is_shared_and_failure_is_not_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    started, release, duplicate = Event(), Event(), Event()
    calls = []

    class Loading(_FakeST):
        def __init__(self, *args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("cold load")
            if len(calls) == 2:
                started.set()
                assert release.wait(5)
            else:
                duplicate.set()
            super().__init__(*args, **kwargs)

    _install(monkeypatch, Loading)
    settings = EmbedSettings(provider="hf", hf_model="cold")
    with pytest.raises(RuntimeError, match="cold load"):
        get_cached_embedder(settings)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(get_cached_embedder, settings)
        assert started.wait(5)
        second = pool.submit(get_cached_embedder, settings)
        duplicate.wait(0.1)
        release.set()
        assert first.result() is second.result()
    assert len(calls) == 2
    reset_embedder_cache()


def test_long_dense_query_preserves_both_ends_and_counts_query_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _FakeST)
    model = make_embedder(EmbedSettings(provider="hf", hf_model="m", query_prefix="question: "))
    fits = "policy " * 126 + "approved"
    model.embed_query(fits)
    assert _FakeST.last_inputs == ["question: " + fits]
    query = "budget " + "policy " * 126 + "rejected"
    model.embed_query(query)
    sent = _FakeST.last_inputs[0]
    assert len(sent.split()) <= 128 and sent.startswith("question: budget ") and sent.endswith(" rejected")
    _, usage = model.embed_query_with_usage(query)
    assert usage["query_tokens"] == 129 and usage["query_truncated"] is True
    assert usage["query_tokens_used"] <= 128


def test_cuda_runtime_failure_holds_encoder_without_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    class BrokenCuda(_FakeST):
        device = "cuda:0"

        def encode(self, texts, **_kwargs):
            calls.append(1)
            raise RuntimeError("CUDA error")

    _install(monkeypatch, BrokenCuda)
    settings = EmbedSettings(provider="hf", device="cuda", retries=3, retry_backoff_s=0.001)
    model = get_cached_embedder(settings)
    docs = [Document(page_content="test", metadata={"chunk_id": "id"})]
    with pytest.raises(RuntimeError):
        list(embed_chunks(docs, settings=settings, embedder=model))
    with pytest.raises(RuntimeError):
        model.embed_query("test")
    assert calls == [1]
    reset_embedder_cache()
