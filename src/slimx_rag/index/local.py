from __future__ import annotations

import json
from collections.abc import Collection, Iterable
from pathlib import Path

import numpy as np
from pydantic_core import to_json

from slimx_rag.core.hashing import path_id
from slimx_rag.embed import EmbeddedChunk
from slimx_rag.settings import IndexSettings
from slimx_rag.utils.commons import _atomic_write_lines

from .base import IndexBackend
from .publication import LocalPublication, retired_ids
from .types import IndexState, SearchResult


def _vector(values: list[float]) -> np.ndarray:
    vector = np.array(values, dtype=np.float64)
    if vector.ndim != 1 or not np.isfinite(vector).all():
        raise ValueError("Expected a one-dimensional vector of finite numbers")
    return vector


class LocalJsonlIndexBackend(IndexBackend):
    """Simple local JSONL vector index (MVP backend plugin).

    - stores vectors + text + metadata in a JSONL file
    - loads into memory for query
    - supports incremental updates via IndexState (doc_id/content_hash tracking)

    Production note: this won't scale to huge corpora; it's a good stepping stone before FAISS/Qdrant/pgvector.
    """

    supports_inmemory_scope_filter = True

    def __init__(
        self,
        index_path: Path,
        *,
        settings: IndexSettings | None = None,
        state_path: Path | None = None,
    ):
        super().__init__(index_path, settings=settings, state_path=state_path)
        self._items: dict[str, tuple[np.ndarray, str, dict[str, object]]] = {}
        # Lazily-built query cache: a stacked vector matrix + row norms, parallel to _cids.
        # Rebuilt on demand whenever _items changes (load/upsert/delete set _dirty).
        self._matrix: np.ndarray | None = None
        self._mnorms: np.ndarray | None = None
        self._cids: list[str] = []
        self._dirty = True
        # Override state load to use the shared IndexState type (for clarity)
        self.state = IndexState.load(self.state_path)

    def __len__(self) -> int:
        return len(self._items)

    def _rebuild_matrix(self) -> None:
        """Stack stored vectors into a numpy matrix for vectorized cosine query."""
        self._cids = list(self._items.keys())
        if self._cids:
            self._matrix = np.array([self._items[c][0] for c in self._cids], dtype=np.float64)
            self._mnorms = np.linalg.norm(self._matrix, axis=1)
        else:
            self._matrix = np.zeros((0, self._dim or 0), dtype=np.float64)
            self._mnorms = np.zeros((0,), dtype=np.float64)
        self._dirty = False

    def load(self) -> None:
        # CLI and direct loaders cannot reconcile an interrupted HTTP write.
        if LocalPublication(self.index_path, self.state_path).has_pending():
            raise RuntimeError("index_publication_incomplete: recover with the service /ready endpoint")
        self._items.clear()
        self._dim = None
        self._dirty = True
        # A restore can mix a pre-delete snapshot with a newer retirement ledger.
        retired = retired_ids(self.index_path)
        self.state = IndexState.load(self.state_path)
        if not retired.isdisjoint(self.state.docs):
            raise RuntimeError("Corrupt index state: retired document present")
        if not self.index_path.exists():
            return

        with self.index_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                cid = str(rec.get("chunk_id") or "")
                vec = _vector(rec.get("vector") or [])
                txt = str(rec.get("text") or "")
                md = dict(rec.get("metadata") or {})
                if retired:
                    # Scoped retrieval uses public IDs, even if a restored hash is stale.
                    ws, doc = md.get("workspace_id"), md.get("document_id")
                    if md.get("doc_id") in retired or (
                        isinstance(ws, str) and isinstance(doc, str) and path_id(f"{ws}/{doc}") in retired
                    ):
                        raise RuntimeError("Corrupt index state: retired chunk present")
                if not cid:
                    continue

                if self._dim is None:
                    self._dim = len(vec)
                elif len(vec) != self._dim:
                    raise RuntimeError("Index contains mixed vector dimensions")

                self._items[cid] = (vec, txt, md)

    def save(self) -> None:
        # deterministic order for reproducible builds
        items_sorted = sorted(self._items.items())
        _atomic_write_lines(
            self.index_path,
            (
                to_json({"chunk_id": cid, "vector": vec.tolist(), "text": txt, "metadata": md}).decode("utf-8") + "\n"
                for cid, (vec, txt, md) in items_sorted
            ),
        )
        self._save_state_if_enabled()

    def delete(self, chunk_ids: Iterable[str]) -> int:
        deleted = 0
        for cid in chunk_ids:
            if cid in self._items:
                del self._items[cid]
                self._dirty = True
                deleted += 1
        if not self._items:
            self._dim = None
        return deleted

    def upsert(self, items: Iterable[EmbeddedChunk], *, skip_existing: bool = True) -> int:
        # Validate the batch before changing the live library view, even when
        # there is no HTTP publication to roll back a malformed vector.
        staged: dict[str, tuple[np.ndarray, str, dict[str, object]]] = {}
        dim = self._dim
        written = 0
        for it in items:
            cid = it.chunk_id
            if skip_existing and (cid in self._items or cid in staged):
                continue
            vec = _vector(it.vector)
            if dim is None:
                dim = len(vec)
            elif len(vec) != dim:
                raise RuntimeError(f"Vector dim mismatch: index dim {dim} vs item dim {len(vec)}")
            staged[cid] = (vec, it.text, self._apply_metadata_whitelist(dict(it.metadata)))
            written += 1
        if staged:
            self._items.update(staged)
            self._dim = dim
            self._dirty = True
        return written

    def get_chunks(self, chunk_ids: Iterable[str]) -> list[SearchResult]:
        # Read stored text + metadata back for inspection (no vector search). Preserve the
        # caller's order (the document's chunk order, as recorded in IndexState) and skip
        # ids that are no longer in the index.
        results: list[SearchResult] = []
        for cid in chunk_ids:
            item = self._items.get(cid)
            if item is None:
                continue
            _vec, txt, md = item
            results.append(SearchResult(chunk_id=cid, score=0.0, text=txt, metadata=md))
        return results

    def iter_chunks(self) -> Iterable[tuple[str, str, dict[str, object]]]:
        for cid, (_vec, txt, md) in self._items.items():
            yield cid, txt, md

    def _check_query(self, query_vector: list[float]) -> None:
        if self._dim is not None and len(query_vector) != self._dim:
            raise RuntimeError(f"Query vector dim {len(query_vector)} does not match index dim {self._dim}")

    def query(self, query_vector: list[float], *, top_k: int | None = None) -> list[SearchResult]:
        self._check_query(query_vector)
        k = int(top_k or self.settings.top_k)
        if self._dirty:
            self._rebuild_matrix()
        if not self._cids:
            return []

        assert self._matrix is not None and self._mnorms is not None
        return self._rank(self._cids, self._scores(query_vector, self._matrix, self._mnorms), k)

    def query_subset(
        self, query_vector: list[float], chunk_ids: Collection[str], *, top_k: int
    ) -> list[SearchResult]:
        self._check_query(query_vector)
        if not chunk_ids:
            return []
        if len(chunk_ids) == len(self) and self._items.keys() == set(chunk_ids):
            return self.query(query_vector, top_k=top_k)
        # Bound temporary matrix memory on broad scopes. Neither a membership
        # decision nor a partial vector cache survives the current request.
        ids = list(chunk_ids)
        scores = np.empty(len(ids), dtype=np.float64)
        block = 4096
        for start in range(0, len(ids), block):
            matrix = np.asarray([self._items[c][0] for c in ids[start : start + block]], dtype=np.float64)
            scores[start : start + block] = self._scores(query_vector, matrix, np.linalg.norm(matrix, axis=1))
        return self._rank(ids, scores, top_k)

    @staticmethod
    def _scores(query_vector: list[float], matrix: np.ndarray, norms: np.ndarray) -> np.ndarray:
        q = np.asarray(query_vector, dtype=np.float64)
        qn = float(np.linalg.norm(q))
        if qn <= 0.0:
            return np.zeros(len(matrix), dtype=np.float64)
        denom = norms * qn
        # BLAS may round a tail row differently when an excluded insertion
        # changes the block shape. Identical vectors must remain exact ties.
        dots = np.einsum("ij,j->i", matrix, q, optimize=False)
        return np.divide(dots, denom, out=np.zeros_like(dots), where=denom > 0.0)

    def _rank(self, ids: list[str], scores: np.ndarray, k: int) -> list[SearchResult]:
        # Rank by score descending, then chunk_id ascending — identical to the shared
        # _sort_results contract, but via lexsort so we only materialize the top-k results
        # instead of one SearchResult per indexed chunk.
        cids = np.asarray(ids)
        order = np.lexsort((cids, -scores))[:k]
        return [
            SearchResult(
                chunk_id=ids[i],
                score=float(scores[i]),
                text=self._items[ids[i]][1],
                metadata=self._items[ids[i]][2],
            )
            for i in order.tolist()
        ]
