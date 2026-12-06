"""Acceptance tests for Qdrant generation-isolated source rebuilds.

The scenario the feature is built for, exercised exactly as specified:

* **Fixed vectors** — a deterministic six-axis embedder (no model download);
* **two sources** — ``source-alpha`` (rebuilt) and ``source-beta`` (the
  isolation witness that must stay readable and untouched);
* **an interruptible write stub** — a client wrapper around the real
  in-process Qdrant engine that gates or fails chunk upserts mid-rebuild.

Covered:

* retrieval before the switch reads only the old generation, after the switch
  only the new one; source scoping and payload metadata filters work on both
  sides of the switch;
* a write failure / cancellation keeps the old index and removes the temporary
  generation;
* retrying after failure is idempotent (one correct generation, no duplicate
  or leftover collections; a second rebuild retires the previous generation);
* concurrent rebuild vs delete has one clear winner, and old-generation /
  source cleanup never removes the new generation or the other source;
* the existing ``docsgpt.vectorstore.staged_rebuild`` seam (the worker's actual
  integration) drives the same Qdrant generation flow.

Run with the repo's vector-store tests, e.g.::

    python -m pytest tests/vectorstore/test_qdrant_generation_rebuild.py -q \
        --noconftest
"""

from __future__ import annotations

import threading
import uuid
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

import pytest
from qdrant_client import QdrantClient, models

from docsgpt.vectorstore import staged_rebuild
from docsgpt.vectorstore.qdrant_generation import (
    GenerationBusy,
    GenerationCancelled,
    QdrantGenerationManager,
    generation_collection_name,
    is_source_generation_collection,
    parse_generation_collection,
    rebuild_source_generation,
    source_slug,
    state_collection_name,
)
from docsgpt.vectorstore.vector_creator import VectorCreator

BASE = "gen_acceptance"
SRC_A = "source-alpha"
SRC_B = "source-beta"

# ---------------------------------------------------------------------------
# Fixed vectors: one axis per topic so rank assertions are exact.
# ---------------------------------------------------------------------------

_AXES: List[Tuple[Tuple[str, ...], List[float]]] = [
    (("paris", "france", "louvre", "geo"), [1.0, 0, 0, 0, 0, 0]),
    (("postgres", "database", "sql", "mvcc", "db"), [0, 1.0, 0, 0, 0, 0]),
    (("redis", "cache", "memory"), [0, 0, 1.0, 0, 0, 0]),
    (("kafka", "stream", "streaming"), [0, 0, 0, 1.0, 0, 0]),
    (("celery", "queue", "worker", "task"), [0, 0, 0, 0, 1.0, 0]),
]
_DEFAULT_VECTOR = [0.2, 0.2, 0.2, 0.2, 0.2, 0.2]


class FixedVectors:
    """Deterministic 6-dim embeddings: texts sharing a topic share an axis."""

    dimension = 6

    def _vector(self, text: str) -> List[float]:
        lowered = (text or "").lower()
        for keywords, vector in _AXES:
            if any(keyword in lowered for keyword in keywords):
                return list(vector)
        return list(_DEFAULT_VECTOR)

    def embed_query(self, query: str) -> List[float]:
        return self._vector(query)

    def embed_documents(self, documents: List[str]) -> List[List[float]]:
        return [self._vector(d) for d in documents]


# Old versions live in the legacy shared collection (the pre-generation layout).
OLD_A: List[Tuple[str, Dict[str, Any]]] = [
    ("Alpha old: Paris is the capital of France.",
     {"topic": "geo", "rev": "old", "path": "a/geo.txt"}),
    ("Alpha old: Postgres is a relational database.",
     {"topic": "db", "rev": "old", "path": "a/db.txt"}),
]
OLD_B: List[Tuple[str, Dict[str, Any]]] = [
    ("Beta old: Celery runs background task queues.",
     {"topic": "queue", "rev": "old", "path": "b/queue.txt"}),
]

# The replacement generation for source A.
NEW_A: List[Tuple[str, Dict[str, Any]]] = [
    ("Alpha new: Paris now has new Louvre districts.",
     {"topic": "geo", "doc_kind": "geo-new", "path": "a/geo-v2.txt"}),
    ("Alpha new: Postgres adds MVCC and better indexes.",
     {"topic": "db", "doc_kind": "db-new", "path": "a/db-v2.txt"}),
    ("Alpha new: Redis caches hot keys in memory.",
     {"topic": "cache", "doc_kind": "cache", "path": "a/cache.txt"}),
    ("Alpha new: Kafka streams events between services.",
     {"topic": "stream", "doc_kind": "stream", "path": "a/stream.txt"}),
]
NEW_A_V2: List[Tuple[str, Dict[str, Any]]] = [
    ("Alpha v2: only the newest Paris guide remains.",
     {"topic": "geo", "doc_kind": "geo-v2", "path": "a/geo-v3.txt"}),
]


# ---------------------------------------------------------------------------
# Interruptible write stub
# ---------------------------------------------------------------------------


class InterruptibleWriteStub:
    """Wrap a real Qdrant client; interrupt *chunk* upserts on generations.

    Control-plane calls (collection lifecycle, the state pointer) and reads
    are delegated untouched, so the stub isolates the write path under test.

    * ``gate`` (a clear ``threading.Event``) makes each chunk upsert block
      after the previous write reached the engine — the rebuild is frozen
      mid-ingest with a partial generation on disk.
    * ``fail_on_call`` makes the Nth chunk upsert raise before writing.
    """

    def __init__(self, inner: QdrantClient, *, base: str = BASE):
        self._inner = inner
        self._base = base
        self.gate: Optional[threading.Event] = None
        self.fail_on_call: Optional[int] = None
        self.entered = threading.Event()
        self.chunk_calls = 0
        self.chunk_writes: List[Tuple[str, int]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def _is_chunk_collection(self, collection_name: str) -> bool:
        return (
            isinstance(collection_name, str)
            and collection_name.startswith(f"{self._base}__")
            and not collection_name.endswith("__generation_state")
        )

    def upsert(self, collection_name: str, points: List[Any], **kwargs: Any) -> Any:
        if self._is_chunk_collection(collection_name):
            self.chunk_calls += 1
            # Let the write land first so the frozen build is genuinely partial.
            result = self._inner.upsert(
                collection_name=collection_name, points=points, **kwargs
            )
            self.chunk_writes.append((collection_name, len(points)))
            self.entered.set()
            if self.gate is not None:
                if not self.gate.wait(timeout=30):
                    raise RuntimeError("interruptible stub gate timed out")
            if self.fail_on_call is not None and self.chunk_calls >= self.fail_on_call:
                raise RuntimeError("interruptible write stub: chunk write interrupted")
            return result
        return self._inner.upsert(collection_name=collection_name, points=points, **kwargs)


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


def _chunk_points(
    chunks: List[Tuple[str, Dict[str, Any]]], source_id: str, embeddings: FixedVectors
) -> List[models.PointStruct]:
    vectors = embeddings.embed_documents([text for text, _ in chunks])
    points = []
    for (text, metadata), vector in zip(chunks, vectors):
        payload_metadata = dict(metadata or {})
        payload_metadata["source_id"] = source_id
        points.append(
            models.PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={"page_content": text, "metadata": payload_metadata},
            )
        )
    return points


def _seed_legacy(client: QdrantClient, embeddings: FixedVectors) -> None:
    client.create_collection(
        BASE, vectors_config=models.VectorParams(size=6, distance=models.Distance.COSINE)
    )
    client.upsert(BASE, points=_chunk_points(OLD_A, SRC_A, embeddings))
    client.upsert(BASE, points=_chunk_points(OLD_B, SRC_B, embeddings))


@pytest.fixture
def client() -> QdrantClient:
    qdrant = QdrantClient(location=":memory:")
    yield qdrant
    qdrant.close()


@pytest.fixture
def embeddings() -> FixedVectors:
    return FixedVectors()


@pytest.fixture
def seeded(client: QdrantClient, embeddings: FixedVectors) -> QdrantClient:
    _seed_legacy(client, embeddings)
    return client


def make_store(client: QdrantClient, embeddings: FixedVectors, source_id: str):
    """A production ``QdrantStore`` read path bound to the shared client."""
    from docsgpt.vectorstore.qdrant import QdrantStore

    with patch(
        "docsgpt.vectorstore.base.BaseVectorStore._get_embeddings",
        return_value=embeddings,
    ), patch("docsgpt.vectorstore.qdrant.settings") as mock_settings:
        mock_settings.EMBEDDINGS_NAME = "fixed-vectors"
        mock_settings.QDRANT_COLLECTION_NAME = BASE
        return QdrantStore(source_id=source_id, embeddings_key="k", client=client)


def visible_texts(client: QdrantClient, source_id: str, embeddings: FixedVectors,
                 query: str = "topic", k: int = 20) -> List[str]:
    manager = QdrantGenerationManager(client, base_collection=BASE)
    collection = manager.visible_collection(source_id)
    source_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="metadata.source_id", match=models.MatchValue(value=source_id)
            )
        ]
    )
    hits = client.query_points(
        collection_name=collection,
        query=embeddings.embed_query(query),
        query_filter=source_filter,
        limit=k,
        with_payload=True,
    ).points
    return [hit.payload["page_content"] for hit in hits]


def collection_names(client: QdrantClient) -> List[str]:
    return sorted(description.name for description in client.get_collections().collections)


def source_count(client: QdrantClient, collection: str, source_id: str) -> int:
    source_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="metadata.source_id", match=models.MatchValue(value=source_id)
            )
        ]
    )
    return int(client.count(collection, count_filter=source_filter, exact=True).count)


@pytest.mark.unit
class TestGenerationSwitch:
    def test_reads_old_during_build_then_new_after_atomic_switch(
        self, seeded: QdrantClient, embeddings: FixedVectors
    ):
        stub = InterruptibleWriteStub(seeded)
        gate = threading.Event()
        stub.gate = gate

        # Before the rebuild: the live store reads the old generation.
        store_a = make_store(seeded, embeddings, SRC_A)
        old_hits = store_a.search("Paris France capital", k=3)
        assert "Paris is the capital of France" in old_hits[0].page_content
        store_b = make_store(seeded, embeddings, SRC_B)
        assert "Celery" in store_b.search("Celery task queue", k=1)[0].page_content

        outcome: Dict[str, Any] = {}
        errors: List[BaseException] = []

        def run_rebuild() -> None:
            try:
                outcome["result"] = rebuild_source_generation(
                    client=stub,
                    source_id=SRC_A,
                    chunks=NEW_A,
                    embeddings=embeddings,
                    base_collection=BASE,
                    batch_size=1,
                )
            except BaseException as err:  # pragma: no cover - asserted via join
                errors.append(err)

        thread = threading.Thread(target=run_rebuild, name="qdrant-rebuild")
        thread.start()
        assert stub.entered.wait(10), "the stub never saw a chunk write"
        # The rebuild is frozen after the first chunk landed in the new gen.
        assert len(stub.chunk_writes) == 1
        build_collection = generation_collection_name(BASE, SRC_A, 1)
        assert seeded.collection_exists(build_collection)

        # During the build the production read path still resolves the old
        # shared collection and sees exactly the old chunks.
        during = make_store(seeded, embeddings, SRC_A).search("Paris", k=5)
        during_texts = [doc.page_content for doc in during]
        assert any("capital of France" in text for text in during_texts)
        assert not any("Louvre" in text for text in during_texts)
        # The half-built isolated generation is not the visible one.
        manager = QdrantGenerationManager(seeded, base_collection=BASE)
        assert manager.visible_collection(SRC_A) == BASE
        # Source isolation holds while A is mid-rebuild.
        assert all(SRC_B not in str(doc.metadata.get("source_id")) for doc in during)
        assert "Celery" in make_store(seeded, embeddings, SRC_B).search(
            "Celery queue", k=1
        )[0].page_content

        gate.set()
        thread.join(timeout=30)
        assert not errors, errors
        result = outcome["result"]
        assert result.generation == 1
        assert result.chunks == len(NEW_A)
        assert result.collection == build_collection
        thread.join()

        # After the atomic switch a fresh store reads the new generation.
        after_a = make_store(seeded, embeddings, SRC_A)
        paris = after_a.search("Paris Louvre", k=1)[0]
        assert "new Louvre districts" in paris.page_content
        redis = after_a.search("Redis cache memory", k=1)[0]
        assert "Redis caches hot keys" in redis.page_content
        kafka = after_a.search("Kafka streams", k=1)[0]
        assert "Kafka streams events" in kafka.page_content
        # The old A chunks are no longer served for A.
        all_a = after_a.get_chunks()
        assert len(all_a) == len(NEW_A)
        assert all("capital of France" not in c["text"] for c in all_a)
        assert {c["metadata"]["source_id"] for c in all_a} == {SRC_A}

        # Source B's old index is untouched and still ranks exactly.
        b_hits = make_store(seeded, embeddings, SRC_B).search_with_scores(
            "Celery background task queues", k=3
        )
        assert b_hits[0][0].page_content == OLD_B[0][0]
        assert b_hits[0][1] == pytest.approx(1.0, abs=1e-3)

        # The legacy shared collection lost only A's old points; B remains.
        assert source_count(seeded, BASE, SRC_A) == 0
        assert source_count(seeded, BASE, SRC_B) == 1
        names = collection_names(seeded)
        assert build_collection in names
        assert state_collection_name(BASE) in names
        # No generation collection was ever created for B.
        assert not any(
            parse_generation_collection(name, BASE, SRC_B) is not None for name in names
        )

    def test_metadata_and_source_filters_work_before_and_after_switch(
        self, seeded: QdrantClient, embeddings: FixedVectors
    ):
        # Before switch: payload filter on the legacy generation.
        legacy_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.source_id",
                    match=models.MatchValue(value=SRC_A),
                ),
                models.FieldCondition(
                    key="metadata.rev", match=models.MatchValue(value="old")
                ),
            ]
        )
        old_rows = seeded.scroll(
            BASE, scroll_filter=legacy_filter, limit=10, with_payload=True
        )[0]
        assert {row.payload["metadata"]["path"] for row in old_rows} == {
            "a/geo.txt",
            "a/db.txt",
        }

        result = rebuild_source_generation(
            client=seeded,
            source_id=SRC_A,
            chunks=NEW_A,
            embeddings=embeddings,
            base_collection=BASE,
            batch_size=2,
        )

        # After switch: the same source filter plus a new metadata filter hits
        # exactly the matching new chunk in the isolated generation.
        cache_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.source_id",
                    match=models.MatchValue(value=SRC_A),
                ),
                models.FieldCondition(
                    key="metadata.doc_kind", match=models.MatchValue(value="cache")
                ),
            ]
        )
        rows = seeded.scroll(
            result.collection, scroll_filter=cache_filter, limit=10, with_payload=True
        )[0]
        assert len(rows) == 1
        assert rows[0].payload["page_content"] == NEW_A[2][0]

        # A filter naming source B against A's generation returns nothing —
        # the isolated collection cannot leak another source's payloads.
        cross_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.source_id",
                    match=models.MatchValue(value=SRC_B),
                )
            ]
        )
        assert seeded.scroll(
            result.collection, scroll_filter=cross_filter, limit=10
        )[0] == []

        # Vector retrieval through the store still honors the source filter:
        # a B-topic query against A's new generation never returns B's text.
        hits = make_store(seeded, embeddings, SRC_A).search("Celery task queue", k=10)
        assert all("Celery runs background" not in doc.page_content for doc in hits)


@pytest.mark.unit
class TestFailureRecoveryAndRetry:
    def test_write_failure_keeps_old_and_removes_temp_generation(
        self, seeded: QdrantClient, embeddings: FixedVectors
    ):
        stub = InterruptibleWriteStub(seeded)
        stub.fail_on_call = 2  # first chunk lands, the second write is interrupted

        with pytest.raises(RuntimeError, match="interruptible write stub"):
            rebuild_source_generation(
                client=stub,
                source_id=SRC_A,
                chunks=NEW_A,
                embeddings=embeddings,
                base_collection=BASE,
                batch_size=1,
            )

        # The old version is still fully readable through the production store.
        old = make_store(seeded, embeddings, SRC_A).search("Paris France", k=3)
        assert "capital of France" in old[0].page_content
        assert len(make_store(seeded, embeddings, SRC_A).get_chunks()) == len(OLD_A)

        # The temporary generation collection is gone and no building state
        # points at it; the visible pointer is back on the legacy base.
        manager = QdrantGenerationManager(seeded, base_collection=BASE)
        assert manager.owned_generations(SRC_A) == []
        assert manager.visible_collection(SRC_A) == BASE
        assert not seeded.collection_exists(generation_collection_name(BASE, SRC_A, 1))

        # Source B is unaffected.
        assert "Celery" in visible_texts(seeded, SRC_B, embeddings, "Celery queue")[0]

    def test_cancelled_rebuild_cleans_temp_and_keeps_old(
        self, seeded: QdrantClient, embeddings: FixedVectors
    ):
        cancel = threading.Event()
        cancel.set()  # cancelled before the first batch

        with pytest.raises(GenerationCancelled):
            rebuild_source_generation(
                client=seeded,
                source_id=SRC_A,
                chunks=NEW_A,
                embeddings=embeddings,
                base_collection=BASE,
                cancel_event=cancel,
            )

        assert "capital of France" in make_store(seeded, embeddings, SRC_A).search(
            "Paris", k=1
        )[0].page_content
        manager = QdrantGenerationManager(seeded, base_collection=BASE)
        assert manager.owned_generations(SRC_A) == []
        assert manager.visible_collection(SRC_A) == BASE

    def test_retry_after_failure_is_idempotent_and_second_rebuild_retires_old_gen(
        self, seeded: QdrantClient, embeddings: FixedVectors
    ):
        # Attempt 1 fails mid-write and cleans up.
        broken = InterruptibleWriteStub(seeded)
        broken.fail_on_call = 2
        with pytest.raises(RuntimeError):
            rebuild_source_generation(
                client=broken,
                source_id=SRC_A,
                chunks=NEW_A,
                embeddings=embeddings,
                base_collection=BASE,
                batch_size=1,
            )

        # Attempt 2 (a healthy client) retries the same rebuild.
        first = rebuild_source_generation(
            client=seeded,
            source_id=SRC_A,
            chunks=NEW_A,
            embeddings=embeddings,
            base_collection=BASE,
            batch_size=3,
        )
        assert first.generation == 1
        store_a = make_store(seeded, embeddings, SRC_A)
        chunks = store_a.get_chunks()
        assert len(chunks) == len(NEW_A)
        assert {c["text"] for c in chunks} == {text for text, _ in NEW_A}
        manager = QdrantGenerationManager(seeded, base_collection=BASE)
        assert [name for _, name in manager.owned_generations(SRC_A)] == [
            generation_collection_name(BASE, SRC_A, 1)
        ]
        # No duplicate points anywhere in the promoted generation.
        assert source_count(seeded, first.collection, SRC_A) == len(NEW_A)

        # Attempt 3: another full rebuild promotes generation 2 and the
        # generation 1 collection is retired, never leaving duplicates.
        second = rebuild_source_generation(
            client=seeded,
            source_id=SRC_A,
            chunks=NEW_A_V2,
            embeddings=embeddings,
            base_collection=BASE,
        )
        assert second.generation == 2
        assert second.collection == generation_collection_name(BASE, SRC_A, 2)
        assert generation_collection_name(BASE, SRC_A, 1) in second.removed
        assert not seeded.collection_exists(generation_collection_name(BASE, SRC_A, 1))
        assert len(make_store(seeded, embeddings, SRC_A).get_chunks()) == len(NEW_A_V2)
        assert manager.visible_collection(SRC_A) == second.collection
        assert [g for g, _ in manager.owned_generations(SRC_A)] == [2]

        # B's old index survived every A rebuild and cleanup.
        assert source_count(seeded, BASE, SRC_B) == 1
        assert "Celery runs background task queues" in visible_texts(
            seeded, SRC_B, embeddings, "Celery"
        )[0]


@pytest.mark.unit
class TestConcurrentWinnersAndDeleteSafety:
    def test_delete_during_active_rebuild_loses_then_delete_after_wins(
        self, seeded: QdrantClient, embeddings: FixedVectors
    ):
        stub = InterruptibleWriteStub(seeded)
        gate = threading.Event()
        stub.gate = gate
        manager = QdrantGenerationManager(seeded, base_collection=BASE)

        errors: List[BaseException] = []

        def rebuild() -> None:
            try:
                rebuild_source_generation(
                    client=stub,
                    source_id=SRC_A,
                    chunks=NEW_A,
                    embeddings=embeddings,
                    base_collection=BASE,
                    batch_size=1,
                )
            except BaseException as err:  # pragma: no cover
                errors.append(err)

        thread = threading.Thread(target=rebuild)
        thread.start()
        assert stub.entered.wait(10)

        # A concurrent delete cannot take the source while the rebuild owns it:
        # the rebuild is the clear winner and the delete is refused.
        with pytest.raises(GenerationBusy):
            manager.delete_source(SRC_A, wait_timeout=0)
        # The old index is still the visible one and B is still queryable.
        assert manager.visible_collection(SRC_A) == BASE
        assert "capital of France" in visible_texts(seeded, SRC_A, embeddings, "Paris")[0]

        gate.set()
        thread.join(timeout=30)
        assert not errors

        # The rebuild won and switched; now a delete (lock free) removes the
        # whole A footprint, including the brand-new generation.
        result = manager.delete_source(SRC_A)
        assert result.removed_collections == [generation_collection_name(BASE, SRC_A, 1)]
        assert result.legacy_points_deleted is True
        assert manager.owned_generations(SRC_A) == []
        assert manager._state.load(SRC_A) is None
        assert source_count(seeded, BASE, SRC_A) == 0

        # The other source and the shared control collection are untouched.
        assert source_count(seeded, BASE, SRC_B) == 1
        assert "Celery" in visible_texts(seeded, SRC_B, embeddings, "Celery")[0]
        assert seeded.collection_exists(state_collection_name(BASE))

    def test_delete_after_failed_rebuild_wins_and_spares_other_source(
        self, seeded: QdrantClient, embeddings: FixedVectors
    ):
        broken = InterruptibleWriteStub(seeded)
        broken.fail_on_call = 2
        with pytest.raises(RuntimeError):
            rebuild_source_generation(
                client=broken,
                source_id=SRC_A,
                chunks=NEW_A,
                embeddings=embeddings,
                base_collection=BASE,
                batch_size=1,
            )

        manager = QdrantGenerationManager(seeded, base_collection=BASE)
        # The interrupted rebuild already cleaned its temp generation; the
        # delete then removes the old legacy slice of A.
        result = manager.delete_source(SRC_A)
        assert result.removed_collections == []  # no generation was promoted
        assert result.legacy_points_deleted is True
        assert source_count(seeded, BASE, SRC_A) == 0
        # B is entirely intact.
        assert source_count(seeded, BASE, SRC_B) == 1
        assert [c["text"] for c in make_store(seeded, embeddings, SRC_B).get_chunks()] == [
            OLD_B[0][0]
        ]

    def test_second_concurrent_rebuild_is_refused_with_busy(self, seeded: QdrantClient):
        manager = QdrantGenerationManager(seeded, base_collection=BASE)
        # Hold the source operation in this thread; a rebuild helper from a
        # worker thread using a zero wait must lose immediately.
        with manager.lock(SRC_B, wait_timeout=0):
            box: Dict[str, BaseException] = {}

            def contender() -> None:
                try:
                    rebuild_source_generation(
                        client=seeded,
                        source_id=SRC_B,
                        chunks=NEW_A,
                        embeddings=FixedVectors(),
                        base_collection=BASE,
                        wait_timeout=0,
                    )
                except BaseException as err:  # noqa: BLE001
                    box["error"] = err

            thread = threading.Thread(target=contender)
            thread.start()
            thread.join(timeout=10)
        assert isinstance(box.get("error"), GenerationBusy)
        # Nothing was created for the refused contender.
        assert manager.owned_generations(SRC_B) == []

    def test_cleanup_ownership_guard_never_touches_other_sources(self, client: QdrantClient):
        """Two sources with generations: sweeping A names only A's slug."""
        embeddings = FixedVectors()
        client.create_collection(
            BASE, vectors_config=models.VectorParams(size=6, distance=models.Distance.COSINE)
        )
        manager = QdrantGenerationManager(client, base_collection=BASE)

        a1 = generation_collection_name(BASE, SRC_A, 1)
        a2 = generation_collection_name(BASE, SRC_A, 2)
        b1 = generation_collection_name(BASE, SRC_B, 1)
        for name, source, text in (
            (a1, SRC_A, "A gen one chunk"),
            (a2, SRC_A, "A gen two chunk"),
            (b1, SRC_B, "B gen one chunk"),
        ):
            manager._ensure_generation_collection(name, 6)
            client.upsert(
                name,
                points=_chunk_points([(text, {"k": 1})], source, embeddings),
            )

        assert [g for g, _ in manager.owned_generations(SRC_A)] == [1, 2]
        assert [g for g, _ in manager.owned_generations(SRC_B)] == [1]
        assert is_source_generation_collection(b1, BASE, SRC_A) is False
        assert parse_generation_collection(a2, BASE, SRC_B) is None
        # The slug is stable and Qdrant-name-safe, and differs per source.
        assert source_slug(SRC_A) != source_slug(SRC_B)
        assert all(ch.isalnum() or ch in "_-" for ch in source_slug(SRC_A))

        result = manager.delete_source(SRC_A)
        assert sorted(result.removed_collections) == sorted([a1, a2])
        assert not client.collection_exists(a1)
        assert not client.collection_exists(a2)
        # B's generation and points survive A's cleanup/delete.
        assert client.collection_exists(b1)
        b_hits = client.query_points(
            b1, query=embeddings.embed_query("B gen"), limit=5, with_payload=True
        ).points
        assert any(h.payload["page_content"] == "B gen one chunk" for h in b_hits)


@pytest.mark.unit
class TestStagedRebuildSeamIntegration:
    """The worker calls ``staged_rebuild.staged_index_id`` / promote / discard;
    Qdrant now answers that seam with generation collections."""

    def test_qdrant_is_a_staged_store_and_marker_matches(self, monkeypatch):
        monkeypatch.setattr(staged_rebuild.settings, "VECTOR_STORE", "qdrant")
        assert VectorCreator.supports_staged_rebuild("qdrant") is True
        assert staged_rebuild.staged_index_id(SRC_A) == f"{SRC_A}:staging"
        # Other backends keep their existing staging capability.
        monkeypatch.setattr(staged_rebuild.settings, "VECTOR_STORE", "milvus")
        assert staged_rebuild.staged_index_id(SRC_A) is None

    def test_worker_style_build_promote_and_discard_flow(
        self, seeded: QdrantClient, embeddings: FixedVectors, monkeypatch
    ):
        from docsgpt.vectorstore.qdrant import QdrantStore

        monkeypatch.setattr(staged_rebuild.settings, "VECTOR_STORE", "qdrant")
        staged_id = staged_rebuild.staging_id(SRC_A)

        created: Dict[str, QdrantStore] = {}

        def _create(store_type: str, *args: Any, source_id: Optional[str] = None,
                    embeddings_key: Optional[str] = None, **kwargs: Any) -> QdrantStore:
            resolved = source_id if source_id is not None else args[0]
            store = QdrantStore(
                source_id=resolved, embeddings_key=embeddings_key, client=seeded
            )
            created[resolved] = store
            return store

        monkeypatch.setattr(
            VectorCreator, "create_vectorstore", staticmethod(_create)
        )

        with patch(
            "docsgpt.vectorstore.base.BaseVectorStore._get_embeddings",
            return_value=embeddings,
        ), patch("docsgpt.vectorstore.qdrant.settings") as mock_settings:
            mock_settings.EMBEDDINGS_NAME = "fixed-vectors"
            mock_settings.QDRANT_COLLECTION_NAME = BASE

            # --- Build phase: the pipeline creates the staging store, wipes a
            # fresh run and writes the new chunks. ---
            builder = VectorCreator.create_vectorstore(
                "qdrant", source_id=staged_id, embeddings_key="k"
            )
            assert builder._source_id == SRC_A  # payloads/filter keep the owner
            builder.delete_index()  # fresh-run wipe of the isolated build
            ids = builder.add_texts(
                [text for text, _ in NEW_A],
                [dict(meta) for _, meta in NEW_A],
            )
            assert len(ids) == len(NEW_A)
            # During the build the live source store reads the old index.
            live_during = QdrantStore(
                source_id=SRC_A, embeddings_key="k", client=seeded
            )
            assert "capital of France" in live_during.search("Paris", k=1)[0].page_content

            # --- Promote via the exact helper the worker calls. ---
            moved = staged_rebuild.promote_staged_index(SRC_A, staged_id, len(NEW_A))
            assert moved == len(NEW_A)

            live_after = QdrantStore(
                source_id=SRC_A, embeddings_key="k", client=seeded
            )
            assert len(live_after.get_chunks()) == len(NEW_A)
            assert "new Louvre districts" in live_after.search("Paris", k=1)[0].page_content
            # Old legacy A points were removed; B stays.
            assert source_count(seeded, BASE, SRC_A) == 0
            assert source_count(seeded, BASE, SRC_B) == 1

    def test_worker_style_discard_removes_build_and_keeps_old(
        self, seeded: QdrantClient, embeddings: FixedVectors, monkeypatch
    ):
        from docsgpt.vectorstore.qdrant import QdrantStore

        monkeypatch.setattr(staged_rebuild.settings, "VECTOR_STORE", "qdrant")
        staged_id = staged_rebuild.staging_id(SRC_A)

        def _create(store_type: str, *args: Any, source_id: Optional[str] = None,
                    embeddings_key: Optional[str] = None, **kwargs: Any) -> QdrantStore:
            resolved = source_id if source_id is not None else args[0]
            return QdrantStore(
                source_id=resolved, embeddings_key=embeddings_key, client=seeded
            )

        monkeypatch.setattr(
            VectorCreator, "create_vectorstore", staticmethod(_create)
        )

        with patch(
            "docsgpt.vectorstore.base.BaseVectorStore._get_embeddings",
            return_value=embeddings,
        ), patch("docsgpt.vectorstore.qdrant.settings") as mock_settings:
            mock_settings.EMBEDDINGS_NAME = "fixed-vectors"
            mock_settings.QDRANT_COLLECTION_NAME = BASE

            builder = VectorCreator.create_vectorstore(
                "qdrant", source_id=staged_id, embeddings_key="k"
            )
            builder.add_texts(
                [text for text, _ in NEW_A],
                [dict(meta) for _, meta in NEW_A],
            )
            build_collection = builder._collection
            assert seeded.collection_exists(build_collection)

            # The refusal/failure path calls discard_staged_index.
            staged_rebuild.discard_staged_index(SRC_A)

            assert not seeded.collection_exists(build_collection)
            manager = QdrantGenerationManager(seeded, base_collection=BASE)
            assert manager.visible_collection(SRC_A) == BASE
            assert "capital of France" in QdrantStore(
                source_id=SRC_A, embeddings_key="k", client=seeded
            ).search("Paris", k=1)[0].page_content
            assert source_count(seeded, BASE, SRC_B) == 1
