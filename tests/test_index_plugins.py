from __future__ import annotations

import numpy as np
import pytest

from slimx_rag.embed import EmbeddedChunk
from slimx_rag.index import make_index_backend
from slimx_rag.settings import EmbedSettings, IndexSettings


def test_index_public_exports_are_factory_first():
    namespace: dict[str, object] = {}
    exec("from slimx_rag.index import *", namespace)

    assert callable(namespace["make_index_backend"])
    assert "IndexBackend" in namespace
    assert "SearchResult" in namespace
    assert "IndexState" in namespace
    assert "LocalJsonlIndex" not in namespace
    assert "LocalJsonlIndexBackend" not in namespace


def test_local_backend_infers_external_provider_dimension_from_vectors(tmp_path):
    idx_path = tmp_path / "index.jsonl"
    st_path = tmp_path / "index_state.json"

    idx = make_index_backend(idx_path, settings=IndexSettings(backend="local"), state_path=st_path)
    idx.load()

    # Non-hash providers may return model-defined dimensions. The backend must
    # not force EmbedSettings.dim=384 before seeing the first actual vector.
    idx.set_embed_config(EmbedSettings(provider="hf", dim=384))
    assert idx.dim is None

    written = idx.upsert(
        [
            EmbeddedChunk(chunk_id="c1", vector=[1.0, 0.0, 0.0], text="A", metadata={}),
            EmbeddedChunk(chunk_id="c2", vector=[0.0, 1.0, 0.0], text="B", metadata={}),
        ]
    )

    assert written == 2
    assert idx.dim == 3
    assert idx.query([1.0, 0.0, 0.0], top_k=1)[0].chunk_id == "c1"


def test_local_backend_infers_hash_provider_dimension_from_vectors(tmp_path):
    idx_path = tmp_path / "index.jsonl"
    st_path = tmp_path / "index_state.json"

    idx = make_index_backend(idx_path, settings=IndexSettings(backend="local"), state_path=st_path)
    idx.load()

    # Even for hash, EmbedSettings.dim is provider configuration. The index
    # backend dimension is inferred from the actual vector that is stored.
    idx.set_embed_config(EmbedSettings(provider="hash", dim=2))
    assert idx.dim is None

    written = idx.upsert([
        EmbeddedChunk(chunk_id="c1", vector=[1.0, 0.0], text="A", metadata={}),
    ])

    assert written == 1
    assert idx.dim == 2


def test_local_query_orders_equal_scores_by_chunk_id(tmp_path):
    idx = make_index_backend(
        tmp_path / "index.jsonl",
        settings=IndexSettings(backend="local", top_k=3),
        state_path=tmp_path / "index_state.json",
    )
    idx.load()

    idx.upsert([
        EmbeddedChunk(chunk_id="c3", vector=[1.0, 0.0], text="C", metadata={}),
        EmbeddedChunk(chunk_id="c1", vector=[1.0, 0.0], text="A", metadata={}),
        EmbeddedChunk(chunk_id="c2", vector=[1.0, 0.0], text="B", metadata={}),
    ])

    assert [r.chunk_id for r in idx.query([1.0, 0.0], top_k=3)] == ["c1", "c2", "c3"]


def test_excluded_addition_cannot_break_dense_ties(tmp_path):
    idx = make_index_backend(tmp_path / "index.jsonl")
    gen = np.random.default_rng(12)
    query, vector = gen.normal(size=16).tolist(), gen.normal(size=16).tolist()
    ids = [f"{i:05d}" for i in range(4097)]
    idx.upsert(EmbeddedChunk(cid, vector, "equal", {}) for cid in ids)
    before = idx.query_subset(query, ids, top_k=3)
    idx.upsert([EmbeddedChunk("unrelated", vector, "excluded", {})])
    assert idx.query_subset(query, ids, top_k=3) == before
    assert [r.chunk_id for r in before] == ids[:3]


def test_local_query_ranks_by_cosine_and_survives_mutation(tmp_path):
    """The vectorized (numpy) query must rank by cosine similarity and stay correct
    after upsert/delete invalidate the cached matrix."""
    idx = make_index_backend(
        tmp_path / "index.jsonl",
        settings=IndexSettings(backend="local", top_k=3),
        state_path=tmp_path / "index_state.json",
    )
    idx.load()
    idx.upsert([
        EmbeddedChunk(chunk_id="near", vector=[1.0, 0.1], text="near", metadata={}),
        EmbeddedChunk(chunk_id="mid", vector=[1.0, 1.0], text="mid", metadata={}),
        EmbeddedChunk(chunk_id="far", vector=[0.0, 1.0], text="far", metadata={}),
    ])
    # Query aligned with x-axis: ranking is near > mid > far by cosine.
    assert [r.chunk_id for r in idx.query([1.0, 0.0], top_k=3)] == ["near", "mid", "far"]
    # A zero query vector yields all-zero scores (no NaNs from the divide).
    assert all(r.score == 0.0 for r in idx.query([0.0, 0.0], top_k=3))

    # Mutating the index must invalidate the cached matrix used by query().
    idx.delete(["near"])
    idx.upsert([EmbeddedChunk(chunk_id="exact", vector=[1.0, 0.0], text="exact", metadata={})])
    top = idx.query([1.0, 0.0], top_k=3)
    assert top[0].chunk_id == "exact"
    assert "near" not in {r.chunk_id for r in top}

    # Rejection must preserve both the cached ranking and the stored row.
    for bad, error in [([1.0], RuntimeError), ([float("nan"), 1.0], ValueError)]:
        with pytest.raises(error, match="Vector dim mismatch|finite"):
            idx.upsert([
                EmbeddedChunk("exact", [0.0, 1.0], "replacement", {}),
                EmbeddedChunk("invalid", bad, "invalid", {}),
            ], skip_existing=False)
        assert idx.query([1.0, 0.0], top_k=3) == top
        assert [row.text for row in idx.get_chunks(["exact", "invalid"])] == ["exact"]

    def interrupted():
        yield "mid"
        raise OSError("read failed")

    with pytest.raises(OSError, match="read failed"):
        idx.delete(interrupted())
    assert [r.chunk_id for r in idx.query([1.0, 0.0])] == ["exact", "far"]


def test_index_backend_local_roundtrip_and_query(tmp_path):
    idx_path = tmp_path / "index.jsonl"
    st_path = tmp_path / "index_state.json"

    settings = IndexSettings(
        backend="local",
        top_k=2,
        metadata_whitelist=["keep"],
        write_state=True,
        state_filename="index_state.json",
    )

    idx = make_index_backend(idx_path, settings=settings, state_path=st_path)
    idx.load()
    idx.set_embed_config(EmbedSettings(provider="hash", dim=2))
    assert idx.dim is None

    # Initialize incremental state for two docs
    current_docs = {
        "doc1": ("h1", ["c1"]),
        "doc2": ("h2", ["c2"]),
    }
    assert idx.apply_incremental_plan(current_docs=current_docs) == 0

    # Upsert two chunks (vectors are orthogonal)
    written = idx.upsert(
        [
            EmbeddedChunk(chunk_id="c1", vector=[1.0, 0.0], text="A", metadata={"keep": 1, "drop": 2}),
            EmbeddedChunk(chunk_id="c2", vector=[0.0, 1.0], text="B", metadata={"keep": 3, "drop": 4}),
        ],
        skip_existing=True,
    )
    assert written == 2
    assert idx.dim == 2
    idx.save()
    idx.commit_state(current_docs)

    # Reload and query
    idx2 = make_index_backend(idx_path, settings=settings, state_path=st_path)
    idx2.load()

    res = idx2.query([1.0, 0.0], top_k=1)
    assert len(res) == 1
    assert res[0].chunk_id == "c1"
    assert res[0].text == "A"
    # metadata whitelist applied
    assert res[0].metadata == {"keep": 1}

    # Remove doc2 and ensure incremental deletion removes c2
    deleted = idx2.apply_incremental_plan(current_docs={"doc1": ("h1", ["c1"])})
    assert deleted == 1
    idx2.save()
    idx2.commit_state({"doc1": ("h1", ["c1"])})

    idx3 = make_index_backend(idx_path, settings=settings, state_path=st_path)
    idx3.load()
    res2 = idx3.query([0.0, 1.0], top_k=2)
    assert all(r.chunk_id != "c2" for r in res2)
