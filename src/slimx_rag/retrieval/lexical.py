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
        self._texts: dict[str, str] = {}
        self._counts: dict[str, tuple[Counter[str], int]] = {}

    def build(self, docs: Iterable[tuple[str, str]]) -> Bm25Index:
        # Reuse only token counts. A replacement can keep a chunk ID but change
        # its text. Removed rows must leave the cache even when their ID is reused.
        texts = dict(docs)
        self._counts = {cid: row for cid, row in self._counts.items() if texts.get(cid) == self._texts[cid]}
        self._texts = texts
        return self

    def __len__(self) -> int:
        return len(self._texts)

    def search(self, query: str, *, top_k: int, allow: Callable[[str], bool] | None = None) -> list[tuple[str, float]]:
        terms = Counter(lexical_tokens(query))
        if not terms:
            return []
        # Membership, length and document frequencies always belong to this request.
        matched: list[str] = []
        df: Counter[str] = Counter()
        total = count = 0
        for cid, text in self._texts.items():
            if allow is not None and not allow(cid):
                continue
            row = self._counts.get(cid)
            if row is None:
                tokens = lexical_tokens(text)
                row = self._counts[cid] = (Counter(tokens), len(tokens))
            tf, length = row
            count += 1
            total += length
            present = terms.keys() & tf.keys()
            if present:
                matched.append(cid)
                df.update(present)
        if not matched:
            return []
        avgdl = total / count
        weights = {
            t: freq * math.log(1.0 + (count - df[t] + 0.5) / (df[t] + 0.5))
            for t, freq in terms.items()
            if df.get(t)
        }
        scored: list[tuple[str, float]] = []
        for cid in matched:
            tf, length = self._counts[cid]
            norm = self.k1 * (1.0 - self.b + self.b * length / (avgdl or 1.0))
            score = 0.0
            for term, weight in weights.items():
                f = tf.get(term, 0)
                if f:
                    score += weight * (f * (self.k1 + 1.0)) / (f + norm)
            if score > 0.0:
                scored.append((cid, score))
        scored.sort(key=lambda kv: (-kv[1], kv[0]))
        return scored[:top_k]
