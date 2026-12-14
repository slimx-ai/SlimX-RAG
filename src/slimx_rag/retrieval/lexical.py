"""Backend-independent lexical retrieval (Okapi BM25) over the chunk corpus.

This is a small, dependency-free sidecar so hybrid retrieval works regardless of the
vector backend. It is built from chunk text the local backend already holds in memory;
remote/ANN backends that cannot expose their corpus simply run dense-only and the trace
reports ``strategy="dense"`` (never a false claim of hybrid).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterable
from typing import Protocol, runtime_checkable

from .tokenize import lexical_tokens


@runtime_checkable
class LexicalIndex(Protocol):
    def search(self, query: str, *, top_k: int, allow: Callable[[str], bool] | None = None) -> list[tuple[str, float]]:
        """Return ``(chunk_id, score)`` ranked by lexical relevance, best first.

        ``allow`` filters candidates BEFORE the top-k cut, so a retrieval scoped to one
        workspace/document set receives ``top_k`` in-scope candidates instead of a budget
        consumed by other tenants' chunks.
        """
        ...

    def __len__(self) -> int: ...


class Bm25Index:
    """In-memory Okapi BM25 index keyed by chunk id."""

    def __init__(self, *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._ids: list[str] = []
        self._tf: list[Counter[str]] = []
        self._len: list[int] = []
        self._df: dict[str, int] = {}
        self._avgdl: float = 0.0
        self._n: int = 0

    def build(self, docs: Iterable[tuple[str, str]]) -> Bm25Index:
        self._ids, self._tf, self._len, self._df = [], [], [], {}
        total = 0
        for chunk_id, text in docs:
            tokens = lexical_tokens(text)
            tf = Counter(tokens)
            self._ids.append(chunk_id)
            self._tf.append(tf)
            self._len.append(len(tokens))
            total += len(tokens)
            for term in tf:
                self._df[term] = self._df.get(term, 0) + 1
        self._n = len(self._ids)
        self._avgdl = (total / self._n) if self._n else 0.0
        return self

    def __len__(self) -> int:
        return self._n

    def search(self, query: str, *, top_k: int, allow: Callable[[str], bool] | None = None) -> list[tuple[str, float]]:
        terms = Counter(t for t in lexical_tokens(query) if t in self._df)
        if not terms:
            return []
        # Reuse cached term frequencies, never corpus-wide IDF or length statistics
        # for scoped reads. Only query terms need scoped document frequencies.
        indices: range | list[int] = range(self._n)
        df, avgdl = self._df, self._avgdl
        if allow is not None:
            indices = [i for i, cid in enumerate(self._ids) if allow(cid)]
            if not indices:
                return []
            avgdl = sum(self._len[i] for i in indices) / len(indices)
            df = Counter(t for i in indices for t in terms.keys() & self._tf[i].keys())
        weights = {
            t: freq * math.log(1.0 + (len(indices) - df[t] + 0.5) / (df[t] + 0.5))
            for t, freq in terms.items()
            if df.get(t)
        }
        scored: list[tuple[str, float]] = []
        for i in indices:
            tf = self._tf[i]
            norm = self.k1 * (1.0 - self.b + self.b * self._len[i] / (avgdl or 1.0))
            score = 0.0
            for term, weight in weights.items():
                f = tf.get(term, 0)
                if f:
                    score += weight * (f * (self.k1 + 1.0)) / (f + norm)
            if score > 0.0:
                scored.append((self._ids[i], score))
        scored.sort(key=lambda kv: (-kv[1], kv[0]))
        return scored[:top_k]
