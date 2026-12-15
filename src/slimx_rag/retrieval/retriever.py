from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from slimx_rag.embed import get_cached_embedder, make_embedder
from slimx_rag.index import IndexBackend, make_index_backend
from slimx_rag.index.types import SearchResult
from slimx_rag.settings import EmbedSettings, IndexSettings


class ScopeNotSupportedError(ValueError):
    """Raised when workspace/document scoping is requested on a backend that cannot serve it.

    Remote/ANN backends must push the filter down natively first.
    """


def in_scope(md: dict[str, object], workspace: str | None, documents: set[str] | None) -> bool:
    # Missing or non-string metadata must never match literal IDs like "None".
    ws = md.get("workspace_id")
    doc = md.get("document_id")
    return (workspace is None or (isinstance(ws, str) and ws == workspace)) and (
        documents is None or (isinstance(doc, str) and doc in documents)
    )


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    chunk_id: str
    score: float
    text: str
    metadata: dict[str, object]
    citation: str

    @classmethod
    def from_search_result(cls, result: SearchResult) -> RetrievedChunk:
        metadata = dict(result.metadata or {})
        source = (
            metadata.get("parent_kb_relpath")
            or metadata.get("kb_relpath")
            or metadata.get("source")
            or "unknown"
        )
        chunk_index = metadata.get("chunk_index", metadata.get("page", "?"))
        return cls(
            chunk_id=result.chunk_id,
            score=float(result.score),
            text=result.text,
            metadata=metadata,
            citation=f"[{source}:{chunk_index}]",
        )


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    query: str
    chunks: list[RetrievedChunk]
    embed: dict[str, Any]
    elapsed_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "chunks": [asdict(chunk) for chunk in self.chunks],
            "embed": self.embed,
            "elapsed_ms": self.elapsed_ms,
        }


def retrieve(
    question: str,
    *,
    index_path: Path,
    embed_settings: EmbedSettings,
    index_settings: IndexSettings,
    state_path: Path | None = None,
    top_k: int | None = None,
    workspace_id: str | None = None,
    document_ids: list[str] | None = None,
    backend: IndexBackend | None = None,
) -> RetrievalResult:
    if workspace_id is not None and (not isinstance(workspace_id, str) or not workspace_id.strip()):
        raise ValueError("workspace_id must be a non-empty string")
    if document_ids is not None:
        if not workspace_id:
            raise ValueError("document_ids requires workspace_id")
        if not isinstance(document_ids, list) or not document_ids or any(
            not isinstance(doc, str) or not doc.strip() for doc in document_ids
        ):
            raise ValueError("document_ids must contain non-empty strings")
    started = time.perf_counter()
    # A caller (e.g. the server) may pass a pre-loaded backend to avoid re-reading the
    # index from disk on every request; otherwise construct + load one as before.
    if backend is not None:
        idx = backend
    else:
        idx = make_index_backend(index_path, settings=index_settings, state_path=state_path)
        idx.load()

    scope_docs = set(document_ids) if document_ids else None
    if (workspace_id or scope_docs) and not getattr(idx, "supports_inmemory_scope_filter", False):
        raise ScopeNotSupportedError(
            f"workspace_id/document_ids scoping is not supported by the "
            f"{index_settings.backend!r} backend; use the 'local' backend "
            f"(backend-native filtering for remote backends is not yet implemented)."
        )

    embedder = get_cached_embedder(embed_settings) if backend is not None else make_embedder(embed_settings)
    qvec, usage = embedder.embed_query_with_usage(question)
    k = top_k or index_settings.top_k

    if workspace_id or scope_docs:
        eligible = [cid for cid, _, md in idx.iter_chunks() if in_scope(md, workspace_id, scope_docs)]
        raw_results = idx.query_subset(list(map(float, qvec)), eligible, top_k=k)
    else:
        raw_results = idx.query(list(map(float, qvec)), top_k=k)
    chunks = [RetrievedChunk.from_search_result(result) for result in raw_results]
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    return RetrievalResult(
        query=question,
        chunks=chunks,
        embed={
            "provider": embed_settings.provider,
            "model": embed_settings.model,
            "hf_model": embed_settings.hf_model,
            "dim": embed_settings.dim,
            **usage,
        },
        elapsed_ms=elapsed_ms,
    )
