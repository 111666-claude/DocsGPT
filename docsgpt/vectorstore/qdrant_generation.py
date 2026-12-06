"""Generation-isolated full rebuilds for the Qdrant vector backend.

The shared Qdrant collection used by the classic store holds every source's
chunks behind a ``metadata.source_id`` filter. Rebuilding a large source in
place deletes its old points first and writes the new ones over hours, so a
search during the rebuild sees an empty or half-built index.

This module gives a Qdrant source a *new generation* for every full rebuild:

* The old version keeps serving reads. Generation ``0`` is the legacy shared
  ``QDRANT_COLLECTION_NAME`` collection, source-scoped by its filter.
* The rebuild writes all new chunks and metadata into a fresh, isolated
  collection named ``{base}__{source-slug}__g{n}``.
* Only after the chunk count and every payload's source/metadata are verified
  is the visible-generation pointer swapped. The pointer is one state point
  in the control collection ``{base}__generation_state``; its upsert is a
  single atomic Qdrant write, so readers resolve either the old generation or
  the new one, never a half state.
* The previous generation is removed only after the switch and only by its
  exact, ownership-checked collection name. The legacy generation is cleaned
  with a source-filtered delete inside the shared collection, so other sources
  sharing it are untouched.

A failed or cancelled rebuild discards its build collection and leaves the
visible generation exactly as it was. A retry starts from a fresh generation;
``open_build`` also reconciles generations left behind by a process that died
before cleanup.

Concurrency is settled per source by a process-wide re-entrant lock
(:func:`source_operation_lock`); the worker/request layer additionally holds
the Redis ``source_index_lock`` around a sync and a delete. Two rebuilds or a
rebuild and a delete therefore have one winner: the operation that takes the
lock proceeds; the other gets :class:`GenerationBusy` (or waits, for callers
that ask).

The module talks to the qdrant-client surface duck-typed, so an interruptible
write stub wrapping a real (in-process) client can drive the same flow in
tests.
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from docsgpt.core.settings import settings
from docsgpt.vectorstore.base import StagedIndexIncomplete

logger = logging.getLogger(__name__)

#: Suffix a full-rebuild staging id carries (mirrors
#: ``docsgpt.vectorstore.staged_rebuild._STAGING_SUFFIX``; duplicated here to
#: keep this module importable without pulling the vector-creator cycle).
STAGING_SUFFIX = ":staging"

#: Control collection holding one visible-generation state point per source.
STATE_COLLECTION_SUFFIX = "__generation_state"

#: Payload marker on control points.
STATE_KIND = "qdrant_generation_state"

_PHASE_BUILDING = "building"
_PHASE_ACTIVE = "active"


class QdrantGenerationError(RuntimeError):
    """Base class for generation-rebuild failures."""


class GenerationBusy(QdrantGenerationError):
    """Another generation operation (rebuild or delete) holds the source."""


class GenerationCancelled(QdrantGenerationError):
    """A rebuild was cancelled before its new generation was promoted."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Names and ownership
# ---------------------------------------------------------------------------


def staging_owner(index_id: str) -> str:
    """The source a staging id (``<source>:staging``) rebuilds; else the id."""
    index_id = str(index_id or "")
    return index_id[: -len(STAGING_SUFFIX)] if index_id.endswith(STAGING_SUFFIX) else index_id


def is_staging_id(index_id: str) -> bool:
    return str(index_id or "").endswith(STAGING_SUFFIX)


def source_slug(source_id: str) -> str:
    """A Qdrant-safe, deterministic slug for a source id.

    The readable part is kept (truncated) so collection names are diagnosable;
    a short hash of the *full* id makes distinct source ids never collide and
    makes the ownership prefix unambiguous.
    """
    raw = str(source_id or "")
    raw = raw.replace("docsgpt/indexes/", "").rstrip("/")
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", raw).strip("_") or "source"
    if len(cleaned) > 48:
        cleaned = cleaned[:48].rstrip("_") or "source"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    return f"{cleaned}-{digest}"


def state_collection_name(base_collection: str) -> str:
    return f"{base_collection}{STATE_COLLECTION_SUFFIX}"


def state_point_id(base_collection: str, source_id: str) -> str:
    """Deterministic UUID for a source's control point (stable across processes)."""
    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"docsgpt:qdrant-generation-state:{base_collection}:{source_id}",
        )
    )


def generation_collection_name(base_collection: str, source_id: str, generation: int) -> str:
    return f"{base_collection}__{source_slug(source_id)}__g{int(generation):03d}"


def _generation_prefix(base_collection: str, source_id: str) -> str:
    return f"{base_collection}__{source_slug(source_id)}__g"


_GENERATION_NAME_RE_TEMPLATE = r"^%s(?P<generation>\d+)$"


def parse_generation_collection(name: str, base_collection: str, source_id: str) -> Optional[int]:
    """Return the generation number when ``name`` is this source's gen collection.

    The match is anchored on the source's own slug (with its hash), so a
    collection belonging to another source never matches.
    """
    prefix = re.escape(_generation_prefix(base_collection, source_id))
    match = re.match(_GENERATION_NAME_RE_TEMPLATE % prefix, str(name))
    return int(match.group("generation")) if match else None


def is_source_generation_collection(name: str, base_collection: str, source_id: str) -> bool:
    return parse_generation_collection(name, base_collection, source_id) is not None


# ---------------------------------------------------------------------------
# Per-source process-wide coordination
# ---------------------------------------------------------------------------

_source_locks_guard = threading.Lock()
_source_locks: Dict[Tuple[str, str], threading.RLock] = {}


def source_operation_lock(base_collection: str, source_id: str) -> threading.RLock:
    """The process-wide re-entrant lock for one ``(base collection, source)``.

    Shared by every manager/store instance in this process so separately
    constructed stores (the embed pipeline's builder and the promote call's
    live store) still coordinate.
    """
    key = (str(base_collection), str(source_id))
    with _source_locks_guard:
        lock = _source_locks.get(key)
        if lock is None:
            lock = threading.RLock()
            _source_locks[key] = lock
        return lock


@contextmanager
def source_operation(base_collection: str, source_id: str, wait_timeout: Optional[float] = None):
    """Hold the source's generation lock.

    Args:
        wait_timeout: ``None`` blocks until the lock is free; ``0`` is
            non-blocking; a positive number waits that many seconds.

    Raises:
        GenerationBusy: The lock was held and the wait elapsed.
    """
    lock = source_operation_lock(base_collection, source_id)
    if wait_timeout is None:
        acquired = lock.acquire()
    else:
        acquired = lock.acquire(timeout=max(0.0, float(wait_timeout)))
    if not acquired:
        raise GenerationBusy(
            f"Another generation operation for source {source_id} is running"
        )
    try:
        yield lock
    finally:
        lock.release()


# ---------------------------------------------------------------------------
# Persistent visible-generation pointer
# ---------------------------------------------------------------------------


@dataclass
class GenerationState:
    """The visible-generation pointer for one source."""

    source_id: str
    phase: str = _PHASE_ACTIVE
    #: The collection readers must use: the shared legacy base (generation 0)
    #: or an isolated ``gN`` collection.
    active_collection: str = ""
    active_generation: int = 0
    build_collection: Optional[str] = None
    build_generation: Optional[int] = None
    token: Optional[str] = None
    updated_at: str = field(default_factory=_now_iso)

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "kind": STATE_KIND,
            "source_id": self.source_id,
            "phase": self.phase,
            "active_collection": self.active_collection,
            "active_generation": int(self.active_generation or 0),
            "build_collection": self.build_collection,
            "build_generation": self.build_generation,
            "token": self.token,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_metadata(cls, source_id: str, metadata: Dict[str, Any]) -> "GenerationState":
        metadata = metadata or {}
        return cls(
            source_id=str(source_id),
            phase=str(metadata.get("phase") or _PHASE_ACTIVE),
            active_collection=str(metadata.get("active_collection") or ""),
            active_generation=int(metadata.get("active_generation") or 0),
            build_collection=metadata.get("build_collection") or None,
            build_generation=(
                int(metadata["build_generation"])
                if metadata.get("build_generation") is not None
                else None
            ),
            token=metadata.get("token") or None,
            updated_at=str(metadata.get("updated_at") or _now_iso()),
        )


class QdrantGenerationStateStore:
    """Persist :class:`GenerationState` as one point in the Qdrant control collection.

    The control point carries a dummy vector (Qdrant requires the field on
    ``PointStruct``); it is only ever retrieved by its deterministic id.
    """

    def __init__(self, client: Any, base_collection: str, models: Any = None):
        self._client = client
        self._base = str(base_collection)
        self._models = models

    @property
    def collection(self) -> str:
        return state_collection_name(self._base)

    def _models_module(self) -> Any:
        if self._models is not None:
            return self._models
        from qdrant_client import models

        self._models = models
        return models

    def ensure_collection(self) -> None:
        models = self._models_module()
        try:
            if not self._client.collection_exists(self.collection):
                self._client.create_collection(
                    collection_name=self.collection,
                    vectors_config=models.VectorParams(size=1, distance=models.Distance.COSINE),
                )
        except Exception as err:  # noqa: BLE001 - a concurrent process may win creation
            if "already exists" not in str(err).lower():
                logger.warning("Qdrant generation state collection setup: %s", err)

    def load(self, source_id: str) -> Optional[GenerationState]:
        """Return the source's state, or ``None`` when absent/unreadable."""
        point_id = state_point_id(self._base, source_id)
        try:
            records = self._client.retrieve(
                collection_name=self.collection,
                ids=[point_id],
                with_payload=True,
                with_vectors=False,
            )
        except Exception as err:  # noqa: BLE001 - no state means legacy/shared layout
            logger.debug("No Qdrant generation state for %s: %s", source_id, err)
            return None
        if not records:
            return None
        metadata = (records[0].payload or {}).get("metadata") or {}
        # The deterministic id is per (base, source); a payload that disagrees
        # means a foreign/corrupt control point — ignore it rather than follow.
        if metadata.get("source_id") not in (None, str(source_id)):
            logger.warning(
                "Qdrant generation state point %s disagrees with source %s; ignoring",
                point_id,
                source_id,
            )
            return None
        return GenerationState.from_metadata(source_id, metadata)

    def save(self, state: GenerationState) -> None:
        """Atomically upsert the state point (the visible-generation switch)."""
        models = self._models_module()
        self.ensure_collection()
        self._client.upsert(
            collection_name=self.collection,
            points=[
                models.PointStruct(
                    id=state_point_id(self._base, state.source_id),
                    vector=[0.0],
                    payload={"page_content": "", "metadata": state.to_metadata()},
                )
            ],
        )

    def delete(self, source_id: str) -> None:
        try:
            # The control collection is created lazily by the first save; a
            # source that never ran a generation rebuild has no state point.
            if not self._client.collection_exists(self.collection):
                return
            models = self._models_module()
            self._client.delete(
                collection_name=self.collection,
                points_selector=models.PointIdsList(
                    points=[state_point_id(self._base, source_id)]
                ),
            )
        except Exception as err:  # noqa: BLE001 - the collection sweep is the real cleanup
            logger.warning("Could not delete generation state of %s: %s", source_id, err)


class InMemoryGenerationStateStore:
    """Process-local state for tests with a stub Qdrant client or single-process runs."""

    def __init__(self, initial: Optional[Dict[str, GenerationState]] = None):
        self._states: Dict[str, GenerationState] = dict(initial or {})

    def load(self, source_id: str) -> Optional[GenerationState]:
        state = self._states.get(str(source_id))
        return state

    def save(self, state: GenerationState) -> None:
        self._states[str(state.source_id)] = state

    def delete(self, source_id: str) -> None:
        self._states.pop(str(source_id), None)


# ---------------------------------------------------------------------------
# Build handle / results
# ---------------------------------------------------------------------------


@dataclass
class BuildHandle:
    source_id: str
    build_collection: str
    generation: int
    token: str
    reused: bool = False
    previous_active_collection: str = ""
    previous_active_generation: int = 0


@dataclass
class PromotionResult:
    source_id: str
    generation: int
    collection: str
    chunks: int
    previous_collection: Optional[str]
    removed: List[str] = field(default_factory=list)


@dataclass
class SourceDeleteResult:
    source_id: str
    removed_collections: List[str] = field(default_factory=list)
    legacy_points_deleted: bool = False


# ---------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------


class QdrantGenerationManager:
    """Coordinate generation rebuilds, switches and safe cleanup for Qdrant.

    Args:
        client: A qdrant-client ``QdrantClient`` (real server, ``:memory:``
            local engine) or an interruptible wrapper/stub with the same
            collection/point surface.
        base_collection: The legacy shared collection name (``settings
            .QDRANT_COLLECTION_NAME``). Generation collections are prefixed
            with it.
        models: The ``qdrant_client.models`` module; imported when omitted.
        state_store: Durable pointer store; defaults to a Qdrant control
            collection. Pass :class:`InMemoryGenerationStateStore` for stub
            driven tests.
        distance: Distance function used when creating generation collections.
    """

    def __init__(
        self,
        client: Any,
        *,
        base_collection: Optional[str] = None,
        models: Any = None,
        state_store: Optional[Any] = None,
        distance: str = "Cosine",
    ):
        self._client = client
        self._base = str(base_collection or settings.QDRANT_COLLECTION_NAME)
        self._models = models
        self._distance = distance
        self._state = state_store or QdrantGenerationStateStore(client, self._base, models)

    @property
    def base_collection(self) -> str:
        return self._base

    def _models_module(self) -> Any:
        if self._models is not None:
            return self._models
        from qdrant_client import models

        self._models = models
        return models

    def lock(self, source_id: str, wait_timeout: Optional[float] = None):
        return source_operation(self._base, source_id, wait_timeout)

    # -- collection inventory and ownership ---------------------------------

    def owned_generations(self, source_id: str) -> List[Tuple[int, str]]:
        """All ``(generation, collection)`` collections owned by this source."""
        try:
            descriptions = self._client.get_collections().collections
        except Exception as err:  # noqa: BLE001 - nothing enumerable; callers stay safe
            logger.warning("Could not list Qdrant collections for %s: %s", source_id, err)
            return []
        owned: List[Tuple[int, str]] = []
        for description in descriptions:
            name = getattr(description, "name", None) or (
                description.get("name") if isinstance(description, dict) else None
            )
            if not name:
                continue
            generation = parse_generation_collection(name, self._base, source_id)
            if generation is not None:
                owned.append((generation, name))
        return sorted(owned)

    def _collection_exists(self, name: str) -> bool:
        try:
            return bool(self._client.collection_exists(collection_name=name))
        except Exception as err:  # noqa: BLE001
            logger.warning("Could not check collection %s: %s", name, err)
            return False

    def _ensure_generation_collection(self, name: str, vector_size: int) -> None:
        models = self._models_module()
        if not self._collection_exists(name):
            self._client.create_collection(
                collection_name=name,
                vectors_config=models.VectorParams(
                    size=int(vector_size),
                    distance=models.Distance[self._distance.upper()],
                ),
            )
        try:
            self._client.create_payload_index(
                collection_name=name,
                field_name="metadata.source_id",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
        except Exception as err:  # noqa: BLE001 - a concurrent worker may create it first
            if "already exists" not in str(err).lower():
                logger.warning("Qdrant payload index on %s: %s", name, err)

    def _delete_collection(self, name: str) -> bool:
        """Drop one collection. Never raises; returns whether the call succeeded."""
        try:
            self._client.delete_collection(collection_name=name)
            logger.info("Dropped Qdrant generation collection %s", name)
            return True
        except Exception as err:  # noqa: BLE001 - the next rebuild reconciles it
            logger.warning("Could not drop Qdrant collection %s: %s", name, err)
            return False

    def _delete_legacy_source_points(self, source_id: str) -> bool:
        """Delete this source's points from the shared legacy collection."""
        models = self._models_module()
        source_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.source_id",
                    match=models.MatchValue(value=str(source_id)),
                )
            ]
        )
        try:
            self._client.delete(
                collection_name=self._base,
                points_selector=models.FilterSelector(filter=source_filter),
            )
            logger.info("Removed legacy points of source %s from %s", source_id, self._base)
            return True
        except Exception as err:  # noqa: BLE001 - the pointer already moved; retry later
            logger.warning(
                "Could not remove legacy points of source %s from %s: %s",
                source_id,
                self._base,
                err,
            )
            return False

    # -- rebuild lifecycle --------------------------------------------------

    def open_build(self, source_id: str, vector_size: Optional[int] = None) -> BuildHandle:
        """Allocate (or reuse) the isolated generation a rebuild writes to.

        A building state whose collection still exists is reused so a Celery
        retry / checkpoint resume continues the same generation. Otherwise all
        of the source's non-visible generation collections (an abandoned build
        or an old generation whose cleanup crashed) are reconciled away and a
        fresh next generation is created.

        Raises:
            QdrantGenerationError: When the vector width is unknown and a
                collection must be created.
        """
        source_id = str(source_id)
        with source_operation_lock(self._base, source_id):
            state = self._state.load(source_id)

            if (
                state is not None
                and state.phase == _PHASE_BUILDING
                and state.build_collection
                and is_source_generation_collection(
                    state.build_collection, self._base, source_id
                )
                and self._collection_exists(state.build_collection)
            ):
                logger.info(
                    "Reusing in-progress generation %s for source %s (%s)",
                    state.build_generation,
                    source_id,
                    state.build_collection,
                )
                return BuildHandle(
                    source_id=source_id,
                    build_collection=state.build_collection,
                    generation=int(state.build_generation or 0),
                    token=state.token or "",
                    reused=True,
                    previous_active_collection=state.active_collection or self._base,
                    previous_active_generation=int(state.active_generation or 0),
                )

            previous_active = (state.active_collection if state else "") or self._base
            previous_gen = int(state.active_generation or 0) if state else 0

            # Reconcile every owned generation that is not the visible one.
            for generation, name in self.owned_generations(source_id):
                if name != previous_active:
                    self._delete_collection(name)

            existing_gens = [g for g, _ in self.owned_generations(source_id)]
            next_generation = max(existing_gens + [previous_gen], default=0) + 1
            build_name = generation_collection_name(self._base, source_id, next_generation)

            if vector_size is None:
                raise QdrantGenerationError(
                    f"Cannot create generation {build_name} for {source_id}: "
                    "the embedding vector dimension is unknown"
                )
            self._ensure_generation_collection(build_name, vector_size)

            token = uuid.uuid4().hex
            new_state = GenerationState(
                source_id=source_id,
                phase=_PHASE_BUILDING,
                active_collection=previous_active,
                active_generation=previous_gen,
                build_collection=build_name,
                build_generation=next_generation,
                token=token,
                updated_at=_now_iso(),
            )
            try:
                self._state.save(new_state)
            except BaseException:
                # The collection exists but the build pointer does not: drop
                # the orphan so a failed begin leaves no temporary generation.
                self._delete_collection(build_name)
                raise
            logger.info(
                "Opened generation %s for source %s: %s (visible stays %s)",
                next_generation,
                source_id,
                build_name,
                previous_active,
            )
            return BuildHandle(
                source_id=source_id,
                build_collection=build_name,
                generation=next_generation,
                token=token,
                reused=False,
                previous_active_collection=previous_active,
                previous_active_generation=previous_gen,
            )

    def verify_build(self, handle: BuildHandle, expected: Optional[int] = None) -> int:
        """Check the build's chunk count and every chunk's metadata.

        Returns the verified chunk count.

        Raises:
            StagedIndexIncomplete: The count disagrees with ``expected`` or a
                point is missing text / carries another source's id. The
                visible generation is not touched.
        """
        count = int(self._client.count(collection_name=handle.build_collection, exact=True).count)
        if expected is not None and count != int(expected):
            raise StagedIndexIncomplete(
                f"generation {handle.generation} of source {handle.source_id} "
                f"holds {count} of {expected} chunks; the visible generation is kept"
            )

        scanned = 0
        bad: List[str] = []
        offset = None
        while True:
            records, offset = self._client.scroll(
                collection_name=handle.build_collection,
                scroll_filter=None,
                limit=100,
                with_payload=True,
                with_vectors=False,
                offset=offset,
            )
            for record in records:
                scanned += 1
                payload = record.payload or {}
                text = payload.get("page_content")
                metadata = payload.get("metadata") or {}
                if not isinstance(text, str) or not text.strip():
                    bad.append(f"{record.id}:empty-text")
                if metadata.get("source_id") != handle.source_id:
                    bad.append(f"{record.id}:source={metadata.get('source_id')!r}")
            if offset is None:
                break

        if scanned != count:
            raise StagedIndexIncomplete(
                f"generation {handle.generation} of source {handle.source_id}: "
                f"count says {count} but scroll read {scanned}; the visible generation is kept"
            )
        if bad:
            sample = ", ".join(bad[:5])
            raise StagedIndexIncomplete(
                f"generation {handle.generation} of source {handle.source_id}: "
                f"{len(bad)} chunk(s) failed metadata verification ({sample}); "
                "the visible generation is kept"
            )
        return scanned

    def promote_build(
        self,
        source_id: str,
        expected: Optional[int] = None,
        *,
        verify: bool = True,
    ) -> PromotionResult:
        """Verify the build and atomically switch the visible generation.

        The switch is the state-point upsert; the previous generation is then
        removed with ownership guards. On any verification failure the state
        is left ``building`` and the live generation keeps serving.
        """
        source_id = str(source_id)
        with source_operation_lock(self._base, source_id):
            state = self._state.load(source_id)
            if state is None or state.phase != _PHASE_BUILDING or not state.build_collection:
                raise QdrantGenerationError(
                    f"No in-progress generation rebuild for source {source_id}"
                )
            build_name = state.build_collection
            if not is_source_generation_collection(build_name, self._base, source_id):
                raise QdrantGenerationError(
                    f"Build collection {build_name} is not owned by source {source_id}; "
                    "refusing to promote"
                )
            handle = BuildHandle(
                source_id=source_id,
                build_collection=build_name,
                generation=int(state.build_generation or 0),
                token=state.token or "",
                previous_active_collection=state.active_collection or self._base,
                previous_active_generation=int(state.active_generation or 0),
            )

            chunks = self.verify_build(handle, expected) if verify else int(
                self._client.count(collection_name=build_name, exact=True).count
            )

            previous_collection = handle.previous_active_collection or self._base
            # THE atomic visible switch: one control-point upsert. Every reader
            # resolves the pointer before or after this write; both targets are
            # complete collections.
            switched = GenerationState(
                source_id=source_id,
                phase=_PHASE_ACTIVE,
                active_collection=build_name,
                active_generation=handle.generation,
                build_collection=None,
                build_generation=None,
                token=None,
                updated_at=_now_iso(),
            )
            self._state.save(switched)
            logger.info(
                "Switched source %s to generation %s (%s, %s chunks); previous=%s",
                source_id,
                handle.generation,
                build_name,
                chunks,
                previous_collection,
            )

            removed: List[str] = []
            # Remove the previous visible generation. Exact ownership check:
            # never drop a name that is not this source's generation.
            if previous_collection and previous_collection != build_name:
                if is_source_generation_collection(previous_collection, self._base, source_id):
                    if self._delete_collection(previous_collection):
                        removed.append(previous_collection)
                elif previous_collection == self._base:
                    if self._delete_legacy_source_points(source_id):
                        removed.append(f"{self._base}#source_id={source_id}")
                else:
                    logger.error(
                        "Refusing to clean previous collection %s for source %s: "
                        "it is neither a owned generation nor the legacy base",
                        previous_collection,
                        source_id,
                    )

            # Reconcile any other stale owned generations left by a crash.
            for generation, name in self.owned_generations(source_id):
                if name != build_name and name not in removed:
                    if self._delete_collection(name):
                        removed.append(name)

            return PromotionResult(
                source_id=source_id,
                generation=handle.generation,
                collection=build_name,
                chunks=chunks,
                previous_collection=previous_collection,
                removed=removed,
            )

    def discard_build(self, source_id: str) -> int:
        """Delete a failed/cancelled build's collection and reset the pointer.

        The visible generation (old version) is untouched. When the old version
        is the legacy shared base the control point is removed entirely, so
        stores resolve the legacy layout as before. Best effort: never raises.

        Returns:
            The number of points the build held when counted (``0`` if unknown).
        """
        source_id = str(source_id)
        try:
            with source_operation_lock(self._base, source_id):
                state = self._state.load(source_id)
                build_name = state.build_collection if state else None
                count = 0
                if (
                    build_name
                    and is_source_generation_collection(build_name, self._base, source_id)
                ):
                    try:
                        count = int(
                            self._client.count(
                                collection_name=build_name, exact=True
                            ).count
                        )
                    except Exception:  # noqa: BLE001
                        pass
                    self._delete_collection(build_name)
                if state is not None:
                    active = state.active_collection or self._base
                    if active == self._base:
                        # First generation rebuild cancelled: the old index is
                        # still the shared legacy collection; no pointer needed.
                        self._state.delete(source_id)
                    else:
                        self._state.save(
                            GenerationState(
                                source_id=source_id,
                                phase=_PHASE_ACTIVE,
                                active_collection=active,
                                active_generation=int(state.active_generation or 0),
                                updated_at=_now_iso(),
                            )
                        )
                logger.info("Discarded generation build of source %s (%s points)", source_id, count)
                return count
        except Exception as err:  # noqa: BLE001 - cleanup must not mask the original failure
            logger.warning("Could not discard the generation build of %s: %s", source_id, err)
            return 0

    def delete_source(self, source_id: str, wait_timeout: Optional[float] = None) -> SourceDeleteResult:
        """Remove every generation, the control point and the legacy points of a source.

        This is the delete side of the concurrency contract: under the source
        lock it sweeps exactly the collections owned by ``source_id`` and a
        source-filtered slice of the shared legacy collection. Other sources'
        generations and the shared collection's other points are never touched.

        Args:
            wait_timeout: ``None`` blocks until a concurrent rebuild/delete
                finishes; ``0`` fails immediately with :class:`GenerationBusy`
                when another operation holds the source.
        """
        source_id = str(source_id)
        with source_operation(self._base, source_id, wait_timeout):
            result = SourceDeleteResult(source_id=source_id)
            for _generation, name in self.owned_generations(source_id):
                if self._delete_collection(name):
                    result.removed_collections.append(name)
            self._state.delete(source_id)
            result.legacy_points_deleted = self._delete_legacy_source_points(source_id)
            logger.info(
                "Deleted all Qdrant generations of source %s: %s collections, legacy=%s",
                source_id,
                len(result.removed_collections),
                result.legacy_points_deleted,
            )
            return result

    def visible_collection(self, source_id: str) -> str:
        """The collection a reader for ``source_id`` must query right now."""
        state = self._state.load(source_id)
        if state is not None and state.active_collection:
            return state.active_collection
        return self._base


# ---------------------------------------------------------------------------
# Chunk writer (the interruptible-write seam)
# ---------------------------------------------------------------------------


class GenerationChunkWriter:
    """Embed and upsert chunks into one generation collection.

    The client is injected, so a test can wrap it in an interruptible stub
    whose ``upsert`` blocks on a gate, fails after a number of batches or
    raises a cancellation. The payload shape is identical to
    :meth:`QdrantStore.add_texts`.
    """

    def __init__(
        self,
        client: Any,
        models: Any,
        collection: str,
        source_id: str,
        embeddings: Any,
    ):
        self._client = client
        self._models = models
        self._collection = collection
        self._source_id = str(source_id)
        self._embeddings = embeddings

    def write_all(
        self,
        chunks: Sequence[Tuple[str, Optional[Dict[str, Any]]]],
        *,
        batch_size: int = 64,
        cancel_event: Optional[threading.Event] = None,
        on_batch: Optional[Callable[[int, int], None]] = None,
    ) -> int:
        chunks = list(chunks)
        if not chunks:
            return 0
        texts = [str(text) for text, _metadata in chunks]
        metadatas = [dict(metadata or {}) for _text, metadata in chunks]
        written = 0
        for batch_index, start in enumerate(range(0, len(texts), max(1, int(batch_size)))):
            if cancel_event is not None and cancel_event.is_set():
                raise GenerationCancelled(
                    f"Generation rebuild of {self._source_id} cancelled after {written} chunks"
                )
            batch_texts = texts[start : start + batch_size]
            batch_metas = metadatas[start : start + batch_size]
            vectors = self._embeddings.embed_documents(batch_texts)
            points = []
            for text, metadata, vector in zip(batch_texts, batch_metas, vectors):
                payload_metadata = dict(metadata)
                payload_metadata["source_id"] = self._source_id
                points.append(
                    self._models.PointStruct(
                        id=str(uuid.uuid4()),
                        vector=vector,
                        payload={"page_content": text, "metadata": payload_metadata},
                    )
                )
            # The interruptible stub intercepts this call.
            self._client.upsert(collection_name=self._collection, points=points)
            written += len(points)
            if on_batch is not None:
                on_batch(batch_index, written)
        return written


# ---------------------------------------------------------------------------
# One-call rebuild orchestration (used by acceptance tests and future callers)
# ---------------------------------------------------------------------------


def rebuild_source_generation(
    *,
    client: Any,
    source_id: str,
    chunks: Sequence[Tuple[str, Optional[Dict[str, Any]]]],
    embeddings: Any,
    base_collection: Optional[str] = None,
    models: Any = None,
    state_store: Optional[Any] = None,
    manager: Optional[QdrantGenerationManager] = None,
    batch_size: int = 64,
    cancel_event: Optional[threading.Event] = None,
    wait_timeout: Optional[float] = None,
    expected: Optional[int] = None,
    verify: bool = True,
) -> PromotionResult:
    """Run one isolated generation rebuild end to end.

    Steps: acquire the source operation lock (so a concurrent delete/rebuild
    has a clear loser), open a fresh isolated generation, write all chunks
    through ``client`` (interruptible via the client stub or
    ``cancel_event``), verify count/metadata and atomically promote. Any
    failure or cancellation discards the build collection and keeps the old
    visible generation, then the original error is re-raised.

    Args:
        client: Qdrant client or interruptible wrapper.
        source_id: The source being rebuilt.
        chunks: ``(text, metadata)`` pairs; ``source_id`` is stamped on each.
        embeddings: Object with ``embed_documents(list[str]) -> list[vector]``
            (and optionally ``dimension``).
        wait_timeout: Lock wait; ``0`` makes a concurrent operation fail with
            :class:`GenerationBusy` immediately.
        expected: Expected chunk count; defaults to the number of chunks given.
    """
    manager = manager or QdrantGenerationManager(
        client,
        base_collection=base_collection,
        models=models,
        state_store=state_store,
    )
    source_id = str(source_id)
    vector_size = getattr(embeddings, "dimension", None)
    if not vector_size:
        try:
            vector_size = len(embeddings.embed_query("dimension probe"))
        except Exception:  # noqa: BLE001 - the collection creation reports the real issue
            vector_size = None

    with manager.lock(source_id, wait_timeout):
        try:
            handle = manager.open_build(source_id, vector_size=vector_size)
            writer = GenerationChunkWriter(
                client,
                manager._models_module(),
                handle.build_collection,
                source_id,
                embeddings,
            )
            written = writer.write_all(
                chunks, batch_size=batch_size, cancel_event=cancel_event
            )
            return manager.promote_build(
                source_id,
                expected=expected if expected is not None else written,
                verify=verify,
            )
        except BaseException:
            # Failure or cancellation: keep the visible generation and remove
            # every byte of the temporary build. open_build cleans its own
            # half-opened collection when the pointer write fails; discard is
            # the cleanup for a build that reached the writing phase.
            manager.discard_build(source_id)
            raise


# ---------------------------------------------------------------------------
# Naming aliases for callers that use "rebuilder/coordinator" terminology.
# ---------------------------------------------------------------------------

QdrantGenerationRebuilder = QdrantGenerationManager
GenerationRebuildCoordinator = QdrantGenerationManager
rebuild_qdrant_source = rebuild_source_generation
