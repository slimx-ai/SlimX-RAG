"""Embedding providers, a model cache, and a tokenizer-backed token counter.

Design notes:

- ``embed_documents`` (passages) and ``embed_query`` (questions) are separated so
  asymmetric models can apply the right prompt/prefix; symmetric models share one path.
- The loaded model is cached by ``get_cached_embedder`` keyed on *every* setting that
  changes the vector representation, so service mode never reconstructs a
  ``SentenceTransformer`` per request.
- ``Embedder.token_counter()`` returns a counter aligned with the embedding tokenizer
  (the chunker uses it to bound chunks so vectors are never silently truncated).
- ``embed_texts`` is retained (it is the document path) for backward compatibility.
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import cached_property
from threading import RLock

from langchain_core.documents import Document

from slimx_rag.chunk.tokenizer import HeuristicTokenCounter, TokenCounter
from slimx_rag.settings import EmbedSettings
from slimx_rag.utils.commons import _normalize_text

logger = logging.getLogger(__name__)
_IMMUTABLE_HF_REVISION = re.compile(r"^(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})$")


def _first_nonempty_string(candidates: Iterable[object]) -> str | None:
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return None


def _resolved_hf_model_revision(model: object, configured: str | None) -> str | None:
    candidates: list[object] = []
    first_module = getattr(model, "_first_module", None)
    if callable(first_module):
        try:
            module = first_module()
            config = getattr(getattr(module, "auto_model", None), "config", None)
            candidates.append(getattr(config, "_commit_hash", None))
        except Exception:  # noqa: BLE001 — best-effort runtime provenance
            pass
    resolved = _first_nonempty_string(candidates)
    if resolved is not None:
        return resolved
    if configured is not None and _IMMUTABLE_HF_REVISION.fullmatch(configured.strip()):
        return configured.strip().lower()
    return None


def _resolved_hf_tokenizer_revision(tokenizer: object, *, model_revision: str | None) -> str | None:
    init_kwargs = getattr(tokenizer, "init_kwargs", None)
    candidates: list[object] = [getattr(tokenizer, "_commit_hash", None)]
    if isinstance(init_kwargs, dict):
        candidates.append(init_kwargs.get("_commit_hash"))
    # The model's resolved snapshot is a safe fallback when the tokenizer does not expose
    # its own commit. Never use the configured/mutable label (commonly ``main``).
    candidates.append(model_revision)
    return _first_nonempty_string(candidates)


def _tokenizer_vocab_fingerprint(tokenizer: object) -> str | None:
    get_vocab = getattr(tokenizer, "get_vocab", None)
    if not callable(get_vocab):
        return None
    try:
        vocab = get_vocab()
    except Exception:  # noqa: BLE001 — an opaque tokenizer may not expose its vocab
        return None
    if not isinstance(vocab, dict):
        return None
    digest = hashlib.blake2b(digest_size=16)
    for token, token_id in sorted(vocab.items(), key=lambda item: str(item[0])):
        digest.update(str(token).encode("utf-8", errors="surrogatepass"))
        digest.update(b"\x00")
        digest.update(str(token_id).encode("ascii", errors="ignore"))
        digest.update(b"\x1e")
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class EmbeddedChunk:
    chunk_id: str
    vector: list[float]
    text: str
    metadata: dict[str, object]


class EmbeddingTokenCounter:
    """Token counter backed by a Hugging Face tokenizer (the embedding model's own)."""

    name = "embedding"
    version = "embedding-tokenizer-v1"

    def __init__(
        self,
        tokenizer: object,
        *,
        max_tokens: int = 256,
        identity: str = "embedding-tokenizer:unknown",
        document_prefix: str = "",
        lock: RLock | None = None,
    ) -> None:
        self._lock = lock or RLock()
        self._tok = tokenizer
        self._document_prefix = document_prefix
        self.max_tokens = max_tokens
        self.identity = identity

    def count(self, text: str) -> int:
        with self._lock:
            return self._count(text)

    def _count(self, text: str) -> int:
        text = self._document_prefix + (text or "")
        encode = getattr(self._tok, "encode", None)
        if callable(encode):
            # verbose=False: measuring a whole parent before splitting legitimately exceeds the
            # model limit; the chunker enforces the cap, so the tokenizer's warning is noise.
            try:
                return len(encode(text, verbose=False))
            except TypeError:
                try:
                    return len(encode(text))
                except Exception:  # noqa: BLE001 — fall back to the call form below
                    pass
            except Exception:  # noqa: BLE001 — fall back to the call form below
                pass
        try:
            out = self._tok(text)  # type: ignore[operator]
            ids = out["input_ids"]
            if ids and isinstance(ids[0], list):
                ids = ids[0]
            return len(ids)
        except Exception:  # noqa: BLE001 — degenerate tokenizer; estimate by words
            return len(text.split())


class EmbeddingDeviceFault(RuntimeError):
    """The loaded CUDA encoder cannot be safely used again."""


class Embedder(ABC):
    """Provider-neutral embedder. Subclasses implement at least ``embed_texts``."""

    name: str = "embedder"
    device: str | None = None
    device_fault = False

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts (the document path by default)."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed passages for indexing. Defaults to ``embed_texts``."""
        return self.embed_texts(texts)

    def embed_query(self, query: str) -> list[float]:
        """Embed one query. Symmetric models reuse the document path."""
        return self.embed_documents([query])[0]

    def embed_query_with_usage(self, query: str) -> tuple[list[float], dict[str, int | bool]]:
        """Report token counts only when the embedding tokenizer is available."""
        return self.embed_query(query), {}

    @property
    def dim(self) -> int | None:
        return None

    @property
    def max_seq_length(self) -> int | None:
        return None

    @property
    def revision(self) -> str | None:
        return None

    def token_counter(self) -> TokenCounter:
        """A token counter aligned with this embedder (heuristic unless overridden)."""
        return HeuristicTokenCounter(max_tokens=self.max_seq_length or 256)


class HashEmbedder(Embedder):
    """Deterministic, offline pseudo-embedder (no network). Not semantically meaningful."""

    name = "hash"

    def __init__(self, dim: int = 384):
        if dim <= 0:
            raise ValueError("dim must be > 0")
        self._dim = dim

    @property
    def dim(self) -> int | None:
        return self._dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            vec: list[float] = []
            seed = (t or "").encode("utf-8", errors="ignore")
            counter = 0
            while len(vec) < self._dim:
                h = hashlib.blake2b(digest_size=64)
                h.update(seed)
                h.update(b"\n")
                h.update(str(counter).encode("utf-8"))
                for b in h.digest():
                    if len(vec) >= self._dim:
                        break
                    vec.append((b / 255.0) * 2.0 - 1.0)
                counter += 1
            out.append(vec)
        return out


class OpenAIEmbedder(Embedder):
    """OpenAI embeddings via langchain-openai (optional dependency)."""

    name = "openai"

    def __init__(self, model: str):
        try:
            from langchain_openai import OpenAIEmbeddings  # type: ignore
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                "OpenAIEmbedder requires optional dependency 'langchain-openai'. Install extras and set OPENAI_API_KEY."
            ) from e
        self._emb = OpenAIEmbeddings(model=model)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return self._emb.embed_documents(texts)

    def embed_query(self, query: str) -> list[float]:
        return self._emb.embed_query(query)


class HuggingFaceEmbedder(Embedder):
    """HuggingFace/SentenceTransformers embeddings (optional dependency).

    Uses ``encode_document``/``encode_query`` when the installed SentenceTransformers
    version provides them; otherwise applies the configured query/document prefixes and
    falls back to ``encode``. Vectors are normalized when ``normalize_embeddings`` is set.
    """

    name = "hf"

    def __init__(
        self,
        model: str,
        device: str | None = None,
        *,
        normalize_embeddings: bool = True,
        query_prefix: str = "",
        document_prefix: str = "",
        revision: str | None = None,
    ):
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                "HuggingFaceEmbedder requires optional dependency 'sentence-transformers'. "
                "Install extras (e.g. `uv sync --extra hf`)."
            ) from e
        # device=None lets SentenceTransformers auto-select (CUDA if available, else CPU).
        if revision:
            self._model = SentenceTransformer(model, device=device, revision=revision)
        else:
            self._model = SentenceTransformer(model, device=device)
        # Fast tokenizers change padding and truncation in place. Chunk counting
        # and both SentenceTransformer encode paths borrow the same tokenizer.
        self._tokenizer_lock = RLock()
        observed = str(getattr(self._model, "device", ""))
        if re.fullmatch(r"(cpu|cuda|mps)(:[0-9]+)?", observed):
            self.device = observed
        self._normalize = normalize_embeddings
        self._query_prefix = query_prefix
        self._document_prefix = document_prefix
        self._revision = revision
        self._model_id = model

    @property
    def dim(self) -> int | None:
        fn = getattr(self._model, "get_sentence_embedding_dimension", None)
        if callable(fn):
            try:
                return int(fn())
            except Exception:  # noqa: BLE001
                return None
        return None

    @property
    def max_seq_length(self) -> int | None:
        fn = getattr(self._model, "get_max_seq_length", None)
        if callable(fn):
            try:
                v = fn()
                return int(v) if v else None
            except Exception:  # noqa: BLE001
                pass
        v = getattr(self._model, "max_seq_length", None)
        return int(v) if isinstance(v, int) else None

    @property
    def revision(self) -> str | None:
        return self._revision

    def _encode(self, texts: list[str], method: str, prefix: str) -> list[list[float]]:
        with self._tokenizer_lock:
            if self.device_fault:
                raise EmbeddingDeviceFault("CUDA encoder held after a runtime failure")
            encode = getattr(self._model, method, None)
            if not callable(encode):
                encode = self._model.encode
                if prefix:
                    texts = [prefix + text for text in texts]
            try:
                embs = encode(texts, normalize_embeddings=self._normalize, show_progress_bar=False)
            except RuntimeError as exc:
                if not (self.device or "").startswith("cuda"):
                    raise
                self.device_fault = True
                raise EmbeddingDeviceFault("CUDA encoding failed, inspect the device before restart") from exc
        return [[float(x) for x in row] for row in embs]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return self.embed_documents(texts)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts, "encode_document", self._document_prefix)

    def embed_query(self, query: str) -> list[float]:
        return self.embed_query_with_usage(query)[0]

    def embed_query_with_usage(self, query: str) -> tuple[list[float], dict[str, int | bool]]:
        # Preserve the question and its final qualification in one dense vector.
        # Lexical retrieval and the answer model still receive the original text.
        usage: dict[str, int | bool] = {}
        limit = self.max_seq_length
        tokenizer = getattr(self._model, "tokenizer", None)
        if limit and tokenizer is not None:
            prompts = getattr(self._model, "prompts", {}) or {}
            default = prompts.get(getattr(self._model, "default_prompt_name", None), "")
            prefix = default + self._query_prefix
            if callable(getattr(self._model, "encode_query", None)):
                prefix = prompts.get("query", default)
            count = EmbeddingTokenCounter(tokenizer, lock=self._tokenizer_lock, document_prefix=prefix).count
            original = used = count(query)
            if original > limit:
                lo, hi = 1, len(query) // 2
                fitted = ""
                while lo <= hi:
                    keep = (lo + hi) // 2
                    candidate = query[:keep].rstrip() + " … " + query[-keep:].lstrip()
                    size = count(candidate)
                    if size <= limit:
                        fitted, used = candidate, size
                        lo = keep + 1
                    else:
                        hi = keep - 1
                if not fitted:
                    raise ValueError("Query prefix and minimum query exceed the embedding window")
                query = fitted
            usage = {
                "query_tokens": original, "query_token_limit": limit,
                "query_tokens_used": used, "query_truncated": original > limit,
            }
        return self._encode([query], "encode_query", self._query_prefix)[0], usage

    def token_counter(self) -> TokenCounter:
        return self._counter

    @cached_property
    def _counter(self) -> TokenCounter:
        with self._tokenizer_lock:
            return self._build_counter()

    def _build_counter(self) -> TokenCounter:
        # The model cache owns tokenizer lifetime. Hash its vocabulary once per load.
        tok = getattr(self._model, "tokenizer", None)
        if tok is not None:
            model_revision = _resolved_hf_model_revision(self._model, self._revision)
            tokenizer_revision = _resolved_hf_tokenizer_revision(
                tok,
                model_revision=model_revision,
            )
            vocab_fingerprint = _tokenizer_vocab_fingerprint(tok)
            if model_revision is None:
                raise RuntimeError("Could not resolve Hugging Face model revision identity")
            if tokenizer_revision is None and vocab_fingerprint is None:
                raise RuntimeError("Could not resolve Hugging Face tokenizer revision or vocabulary identity")
            tokenizer_type = f"{type(tok).__module__}.{type(tok).__qualname__}"
            prompts = getattr(self._model, "prompts", {}) or {}
            default = prompts.get(getattr(self._model, "default_prompt_name", None), "")
            prefix = default + self._document_prefix
            if callable(getattr(self._model, "encode_document", None)):
                prefix = next((prompts[k] for k in ("document", "passage", "corpus") if k in prompts), default)
            return EmbeddingTokenCounter(
                tok,
                lock=self._tokenizer_lock,
                max_tokens=self.max_seq_length or 256,
                document_prefix=prefix,
                identity=(
                    f"hf:{self._model_id}@model:{model_revision}:tokenizer:{tokenizer_type}"
                    f"@{tokenizer_revision or 'vocab-bound'}:"
                    f"vocab:{vocab_fingerprint or 'unavailable'}"
                ),
            )
        raise RuntimeError("Hugging Face embedder exposes no tokenizer identity")


def make_embedder(settings: EmbedSettings) -> Embedder:
    """Construct a fresh embedder (no caching). See ``get_cached_embedder`` for reuse.

    Every construction validates the settings first, so an invalid configuration (a mutable
    ``RAG_HF_REVISION`` such as ``main``) fails closed on every path that embeds — the cached
    service paths and the dense-only retrieval path of the non-local backends alike.
    """
    settings.validate()
    if settings.provider == "hash":
        return HashEmbedder(dim=settings.dim)
    if settings.provider == "openai":
        return OpenAIEmbedder(model=settings.model)
    if settings.provider == "hf":
        return HuggingFaceEmbedder(
            model=settings.hf_model,
            device=settings.device,
            normalize_embeddings=settings.normalize_embeddings,
            query_prefix=settings.query_prefix,
            document_prefix=settings.document_prefix,
            revision=settings.revision,
        )
    raise ValueError(f"Unknown embed provider: {settings.provider}")


# --- model cache -----------------------------------------------------------------------
# Service mode reuses one loaded model across requests. The key includes everything that
# changes the produced vectors, so switching any of them yields a distinct cached model.
_EMBEDDER_CACHE_LOCK = RLock()
_EMBEDDER_CACHE: dict[tuple[object, ...], Embedder] = {}


def _cache_key(s: EmbedSettings) -> tuple[object, ...]:
    return (
        s.provider,
        s.model,
        s.hf_model,
        s.dim,
        s.device,
        s.normalize_embeddings,
        s.query_prefix,
        s.document_prefix,
        s.revision,
    )


def get_cached_embedder(settings: EmbedSettings) -> Embedder:
    """Return a process-cached embedder for ``settings`` (constructs once per key).

    The settings are validated on every call (cache hits included; ``make_embedder`` validates
    every construction as well), so an invalid configuration from the environment (a mutable
    ``RAG_HF_REVISION`` such as ``main``) fails closed on every path that embeds — not only at
    the admin route and the CLI, which validate their own inputs.
    """
    settings.validate()
    key = _cache_key(settings)
    with _EMBEDDER_CACHE_LOCK:
        embedder = _EMBEDDER_CACHE.get(key)
        if embedder is None:
            embedder = make_embedder(settings)
            _EMBEDDER_CACHE[key] = embedder
        return embedder


def reset_embedder_cache() -> None:
    """Clear the embedder cache (tests / after a model switch)."""
    with _EMBEDDER_CACHE_LOCK:
        _EMBEDDER_CACHE.clear()


def make_token_counter(settings: EmbedSettings) -> TokenCounter:
    """A token counter aligned with the active embedding model (cached)."""
    return get_cached_embedder(settings).token_counter()


def _validate_vectors(
    vectors: list[list[float]],
    *,
    expected_dim: int | None,
    count: int,
) -> None:
    if len(vectors) != count:
        raise RuntimeError(f"Embedding provider returned {len(vectors)} vectors for {count} texts")
    dim0: int | None = None
    for v in vectors:
        if dim0 is None:
            dim0 = len(v)
        elif len(v) != dim0:
            raise RuntimeError("Embedding provider returned inconsistent vector dimensions within batch")
    if expected_dim is not None and expected_dim > 0 and dim0 is not None and dim0 != expected_dim:
        raise RuntimeError(f"Embedding dim mismatch: expected {expected_dim}, got {dim0}")


def embed_chunks(
    chunks: Iterable[Document],
    *,
    settings: EmbedSettings,
    batch_size: int | None = None,
    embedder: Embedder | None = None,
) -> Iterator[EmbeddedChunk]:
    """Embed chunk Documents into vectors using the document path.

    Requires each chunk to have metadata['chunk_id']. Pass ``embedder`` to reuse a cached
    model (service mode); otherwise a fresh one is constructed.
    """
    embedder = embedder or make_embedder(settings)
    bs = batch_size or settings.batch_size

    batch_docs: list[Document] = []
    batch_texts: list[str] = []

    def flush() -> Iterator[EmbeddedChunk]:
        nonlocal batch_docs, batch_texts
        if not batch_docs:
            return
        texts = [
            _normalize_text(t, max_chars=settings.max_chars, normalize=settings.normalize_text) for t in batch_texts
        ]
        try:
            last_err: Exception | None = None
            for attempt in range(settings.retries):
                try:
                    vectors = embedder.embed_documents(texts)
                    _validate_vectors(
                        vectors,
                        expected_dim=(settings.dim if settings.provider == "hash" else None),
                        count=len(texts),
                    )
                    for d, v, t_in in zip(batch_docs, vectors, texts, strict=True):
                        md = dict(d.metadata)
                        cid = str(md.get("chunk_id") or "")
                        if not cid:
                            raise ValueError("Chunk is missing metadata['chunk_id']")
                        yield EmbeddedChunk(
                            chunk_id=cid,
                            vector=[float(x) for x in v],
                            text=t_in,
                            metadata=md,
                        )
                    return
                except EmbeddingDeviceFault:
                    raise
                except Exception as e:
                    last_err = e
                    if attempt < settings.retries - 1:
                        time.sleep(settings.retry_backoff_s * (2**attempt))
                        continue
                    raise RuntimeError(f"Embedding failed after {settings.retries} attempts") from last_err
        finally:
            batch_docs.clear()
            batch_texts.clear()

    empty_count = 0
    for d in chunks:
        batch_docs.append(d)
        batch_texts.append(d.page_content or "")
        if not (d.page_content or "").strip():
            empty_count += 1
        if len(batch_docs) >= bs:
            yield from flush()

    yield from flush()
    if empty_count:
        logger.warning("Embedded %d empty-text chunk(s); they add no retrieval value", empty_count)
