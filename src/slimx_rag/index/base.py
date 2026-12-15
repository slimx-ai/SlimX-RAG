from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Collection, Iterable
from pathlib import Path

from slimx_rag.embed import EmbeddedChunk
from slimx_rag.settings import EmbedSettings, IndexSettings

from .types import IndexState, SearchResult


def config_int(config: dict[str, object] | None, key: str, default: int) -> int:
    """Read an integer from a backend_config dict, with a clear error for bad values."""
    raw = (config or {}).get(key, default)
    if raw is None or raw == "":
        return default
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        raise ValueError(f"backend_config[{key!r}] must be an integer, got {raw!r}")
    try:
        return int(raw)
    except ValueError as e:
        raise ValueError(f"backend_config[{key!r}] must be an integer, got {raw!r}") from e


class IndexBackend(ABC):
    """Backend-agnostic index interface.

    Implementations can be local (JSONL), local-binary (FAISS), or remote (Qdrant / pgvector).
    The pipeline (CLI + future library users) should depend only on this interface.
    """

    # Whether retrieval-time metadata scoping (workspace_id/document_ids) can be served by
    # over-fetching the whole index and filtering in Python. Only safe for backends that
    # hold every vector in memory and report len() accurately (the local backend).
    # Remote/ANN backends must push the filter down natively before enabling this; until
    # then, retrieve() raises rather than silently returning under-filled results.
    supports_inmemory_scope_filter: bool = False

    def __init__(
        self,
        index_path: Path,
        *,
        settings: IndexSettings | None = None,
        state_path: Path | None = None,
    ) -> None:
        self.index_path = Path(index_path)
        self.settings = settings or IndexSettings()
        # Canonical state path: prefer explicit path; else place next to index output directory.
        self.state_path = Path(state_path) if state_path else (self.index_path.parent / self.settings.state_filename)
        self.state: IndexState = IndexState.load(self.state_path)
        self._dim: int | None = None

    def __len__(self) -> int:
        """Optional: some backends can report number of chunks (best-effort)."""
        return 0

    def get_chunks(self, chunk_ids: Iterable[str]) -> list[SearchResult]:
        """Return stored chunks (text + metadata) for the given ids, in the requested order.

        For *inspection* (e.g. listing a document's chunks), not retrieval — the returned
        ``SearchResult.score`` is unused (0.0). Unknown ids are skipped. Best-effort and
        backend-specific: backends that hold their chunks in memory (the local backend)
        implement this; remote/ANN backends may not be able to read text back and return
        ``[]`` by default rather than reimplementing storage here.
        """
        return []

    def iter_chunks(self) -> Iterable[tuple[str, str, dict[str, object]]]:
        """Yield (chunk_id, text, metadata) for all stored chunks.

        Used to build the lexical (BM25) sidecar for hybrid retrieval. Only in-memory
        backends that hold the corpus implement this; others return nothing and hybrid
        retrieval reports ``strategy="dense"`` rather than falsely claiming hybrid.
        """
        return iter(())

    @property
    def dim(self) -> int | None:
        return self._dim

    @abstractmethod
    def load(self) -> None:
        """Load backend resources into memory (if applicable)."""

    @abstractmethod
    def save(self) -> None:
        """Persist backend resources (if applicable). Remote backends may treat this as a no-op."""

    @abstractmethod
    def upsert(self, items: Iterable[EmbeddedChunk], *, skip_existing: bool = True) -> int:
        """Upsert embedded chunks. Returns number of newly written chunks."""

    @abstractmethod
    def delete(self, chunk_ids: Iterable[str]) -> int:
        """Delete chunks by chunk_id. Returns number of deleted chunks (best-effort)."""

    @abstractmethod
    def query(self, query_vector: list[float], *, top_k: int | None = None) -> list[SearchResult]:
        """Return top-k most similar chunks."""

    def query_subset(
        self, query_vector: list[float], chunk_ids: Collection[str], *, top_k: int
    ) -> list[SearchResult]:
        """Exact search on an enumerable backend. Backends may avoid scoring excluded vectors."""
        if not self.supports_inmemory_scope_filter:
            raise NotImplementedError("This backend cannot search a subset")
        ranked = self.query(query_vector, top_k=len(self) or top_k)
        return [r for r in ranked if r.chunk_id in chunk_ids][:top_k]

    def set_embed_config(self, embed: EmbedSettings, *, dimension: int | None = None) -> None:
        """Persist embedding configuration used to produce vectors.

        This intentionally does not set backend dimension. The backend dimension
        is the actual stored vector dimension and should be inferred from vectors
        or explicitly constrained by backend_config['dim'] where a backend needs
        to create remote storage before upsert. Callers that already emitted vectors
        pass their actual ``dimension`` so readiness and receipts describe the corpus,
        not a provider's inactive/default configured dimension.
        """
        actual_dimension = int(dimension) if dimension is not None and int(dimension) > 0 else None
        self.state.embed = {
            "provider": embed.provider,
            "model": embed.model,
            "hf_model": embed.hf_model,
            "dim": actual_dimension or embed.dim,
            "actual_dim": actual_dimension,
            "batch_size": embed.batch_size,
            "retries": embed.retries,
            "retry_backoff_s": embed.retry_backoff_s,
            "normalize_text": embed.normalize_text,
            "max_chars": embed.max_chars,
            "normalize_embeddings": embed.normalize_embeddings,
            "query_prefix": embed.query_prefix,
            "document_prefix": embed.document_prefix,
            "revision": embed.revision,
        }

    def _apply_metadata_whitelist(self, md: dict[str, object]) -> dict[str, object]:
        """Apply the shared metadata whitelist contract for all backends."""
        wl = self.settings.metadata_whitelist
        if not wl:
            return dict(md)
        keep = {str(k) for k in wl}
        return {k: v for k, v in dict(md).items() if k in keep}

    @staticmethod
    def _sort_results(results: Iterable[SearchResult], *, top_k: int | None = None) -> list[SearchResult]:
        """Deterministically order results by score descending, then chunk_id ascending."""
        ordered = sorted(results, key=lambda r: (-float(r.score), str(r.chunk_id)))
        return ordered[:top_k] if top_k is not None else ordered

    def _save_state_if_enabled(self) -> None:
        if self.settings.write_state:
            self.state.save(self.state_path)

    def apply_incremental_plan(self, *, current_docs: dict[str, tuple[str, list[str]]]) -> int:
        """Delete stale chunks based on doc_id/content_hash comparison.

        current_docs: doc_id -> (content_hash, [chunk_ids])
        Returns number of deleted chunks.

        This only issues backend deletes; it does not touch persisted state.
        Call commit_state() after a successful upsert + save.
        """
        deleted = 0
        previous_doc_ids = set(self.state.docs.keys())
        current_doc_ids = set(current_docs.keys())

        # Deleted docs: present in state, absent now
        for doc_id in previous_doc_ids - current_doc_ids:
            old = self.state.docs.get(doc_id) or {}
            deleted += self.delete(old.get("chunk_ids", []) or [])

        # Changed docs: content_hash differs
        for doc_id in current_doc_ids:
            new_hash, _new_chunk_ids = current_docs[doc_id]
            old = self.state.docs.get(doc_id) or {}
            if old and str(old.get("content_hash")) != str(new_hash):
                deleted += self.delete(old.get("chunk_ids", []) or [])

        return deleted

    def commit_state(self, current_docs: dict[str, tuple[str, list[str]]]) -> None:
        """Persist the doc-level state after a successful upsert + save.

        Crash-safety invariant: state is committed strictly last, so it may lag
        the backend (a re-run re-issues idempotent deletes/upserts and converges)
        but never runs ahead of it.
        """
        self.state.docs = {
            doc_id: {"content_hash": content_hash, "chunk_ids": list(chunk_ids)}
            for doc_id, (content_hash, chunk_ids) in current_docs.items()
        }
        self._save_state_if_enabled()

    # --- Per-document incremental ingest -------------------------------------------
    # The whole-corpus ``apply_incremental_plan`` / ``commit_state`` above reconcile the
    # full corpus in one pass (they delete docs absent from the set and replace the whole
    # state). That is wrong for single-document HTTP ingest, where the caller knows about
    # only one document and must not disturb the others. These helpers act on one doc.

    def delete_doc(self, doc_id: str) -> int:
        """Delete one document's currently-indexed chunks; returns the number deleted.

        Authoritative on backends that can enumerate their corpus: the bookkept chunk ids from
        ``IndexState`` are unioned with every stored chunk whose metadata ``doc_id`` matches, so a
        lost or lagging state commit (crash between ``save`` and ``commit_doc_state``) can never
        leave a document's chunks behind. Backends that cannot enumerate fall back to the
        bookkept ids only. See :meth:`delete_doc_detailed` for the split.
        """
        bookkept, swept = self.delete_doc_detailed(doc_id)
        return bookkept + swept

    def delete_doc_detailed(self, doc_id: str) -> tuple[int, int]:
        """Delete one document's chunks; return ``(deleted_by_bookkeeping, deleted_by_sweep)``."""
        old = self.state.docs.get(doc_id) or {}
        bookkept_ids = [str(cid) for cid in (old.get("chunk_ids", []) or [])]
        bookkept = self.delete(bookkept_ids)
        known = set(bookkept_ids)
        stray = [
            cid
            for cid, _text, metadata in self.iter_chunks()
            if cid not in known and str((metadata or {}).get("doc_id")) == str(doc_id)
        ]
        swept = self.delete(stray) if stray else 0
        return bookkept, swept

    def commit_doc_state(self, doc_id: str, content_hash: str, chunk_ids: list[str]) -> None:
        """Merge one document's state entry and persist; leaves other docs untouched.

        Committed strictly after a successful upsert + save, like ``commit_state``.
        """
        self.state.docs[doc_id] = {"content_hash": content_hash, "chunk_ids": list(chunk_ids)}
        self._save_state_if_enabled()

    def forget_doc_state(self, doc_id: str) -> None:
        """Drop one document's state entry and persist; the inverse of ``commit_doc_state``.

        Pairs with ``delete_doc`` for a *permanent* removal: ``delete_doc`` deletes the
        document's vectors, this forgets the ``doc_id -> chunk_ids`` bookkeeping so the
        document is fully gone (unlike the index path, which re-commits the entry after
        replacing chunks). Committed strictly after the backend save, like ``commit_doc_state``,
        so a crash leaves at most a harmless stale state entry, never state ahead of the index.
        """
        if doc_id in self.state.docs:
            del self.state.docs[doc_id]
            self._save_state_if_enabled()
