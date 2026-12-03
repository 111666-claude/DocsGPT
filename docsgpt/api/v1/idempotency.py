"""Layer-1 idempotency for the OpenAI-compatible ``/v1/chat/completions`` route.

The ``/v1`` tool round-trip is fully stateless (the pause finalizes the prior
turn as ``complete`` and resumes via ``build_continuation_from_messages`` with
no ``pending_tool_state``). Dropping the native ``resume_from_tool_actions``
path also dropped its ``mark_resuming`` guard, so a duplicated/retried POST
could re-run the agent → a duplicate answer row + double token billing.

This module restores protection the OpenAI-compatible way: a client-supplied
``Idempotency-Key`` header makes retries return the *stored first response*
instead of re-running the agent. It is opt-in (no header → today's behavior,
byte-for-byte) and scoped to **non-streaming** requests only (the b2b client
and the actual regression); streaming replay is intentionally unsupported.

Storage reuses the existing ``task_dedup`` table via
:class:`~docsgpt.storage.db.repositories.idempotency.IdempotencyRepository`
— no new table or migration.

Ownership-fenced lease protocol
-------------------------------

Every claim mints a per-request ``owner_id`` (a fencing identity) and stores
it on the row together with a short ``lease_expires_at``. All four lifecycle
operations are conditional on that identity:

- **claim** (:func:`claim_or_replay` → :meth:`Claim`): atomic insert, or
  take over a pending row whose lease has expired (or an ownerless legacy
  row past the stale window). A live lease yields a 409; a within-TTL
  ``completed`` row yields the cached response.
- **renew** (:func:`renew` + the heartbeat thread): bumps the expiry only
  while ``lease_owner_id`` still matches.
- **complete** (:func:`finalize`): the terminal write is
  ``WHERE key = ? AND lease_owner_id = this owner AND status = 'pending'``;
  a stale holder's late completion updates zero rows and cannot overwrite the
  new holder's result.
- **release** (:func:`release`): the error-path delete is owner-scoped too,
  so a stale holder's late release cannot delete the new holder's placeholder.

The clock goes through :func:`_now` so tests can drive the takeover
interleaving with a controllable clock instead of waiting real TTLs.

Only successful (2xx) responses are cached; a 4xx/5xx releases the claim so a
genuine retry can still succeed (matches OpenAI).
"""

from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

from flask import jsonify, make_response, request, Response

from docsgpt.storage.db.repositories.idempotency import IdempotencyRepository
from docsgpt.storage.db.session import db_readonly, db_session

logger = logging.getLogger(__name__)

# Distinct ``task_name`` so v1 chat dedup rows never collide with ingest /
# webhook rows that share the ``task_dedup`` table.
TASK_NAME = "v1_chat_completion"

_IDEMPOTENCY_KEY_MAX_LEN = 256

# Lease lifetime for one HTTP request's claim. The route runs the agent
# synchronously and a daemon heartbeat renews the lease every
# :data:`LEASE_HEARTBEAT_INTERVAL`, so a healthy long run never loses its
# lease. A lease that lapses means the holder process is gone or stalled
# (its heartbeat stopped), so a same-key retry may atomically take over.
LEASE_TTL_SECONDS = 60
LEASE_HEARTBEAT_INTERVAL = 20

# Pending claims written by the pre-lease HTTP flow carry NULL lease columns
# and were considered stale after this many seconds of ``created_at`` age.
# The takeover predicate keeps that window for mixed-version rows. Kept as
# the historical name so existing callers/tests importing the constant keep
# working.
STALE_PENDING_SECONDS = 300


@dataclass(frozen=True)
class Claim:
    """The ownership identity of one claimed ``Idempotency-Key`` request.

    Args:
        key: The tenant-scoped idempotency key.
        owner_id: This request's unique fencing identity, stored in
            ``task_dedup.lease_owner_id`` and required by every later
            conditional mutation (renew/complete/release).
        task_id: The request id stamped on the row at claim time.
        ttl_seconds: The lease lifetime used for renewals.
    """

    key: str
    owner_id: str
    task_id: str
    ttl_seconds: int = LEASE_TTL_SECONDS


def _now() -> datetime:
    """Return the current time as a timezone-aware UTC datetime.

    Indirected through a module function on purpose: tests install a
    controllable clock with ``monkeypatch.setattr(v1_idempotency, "_now",
    fake_clock.now)`` and every lease predicate (claim/renew) uses the value
    the repository binds instead of the database's ``now()``.
    """
    return datetime.now(timezone.utc)


def read_idempotency_key() -> Tuple[Optional[str], Optional[Response]]:
    """Read and validate the ``Idempotency-Key`` request header.

    Returns:
        ``(key, error_response)``. An absent/empty header yields
        ``(None, None)`` (idempotency is opt-in). An oversized header yields
        ``(None, <400 response>)`` so the caller can short-circuit.
    """
    key = request.headers.get("Idempotency-Key")
    if not key:
        return None, None
    if len(key) > _IDEMPOTENCY_KEY_MAX_LEN:
        return None, make_response(
            jsonify(
                {
                    "error": {
                        "message": (f"Idempotency-Key exceeds maximum length of {_IDEMPOTENCY_KEY_MAX_LEN} characters"),
                        "type": "invalid_request",
                    }
                }
            ),
            400,
        )
    return key, None


def scoped_key(idempotency_key: Optional[str], agent_id: Optional[str]) -> Optional[str]:
    """Compose ``{agent_id}:{idempotency_key}`` so tenants never collide.

    Two agents replaying the same key value resolve to distinct stored rows.
    Falls back to ``api_key`` scoping at the call site when no agent id is
    available; returns ``None`` when either component is missing (idempotency
    is then skipped, preserving today's behavior).
    """
    if not idempotency_key or not agent_id:
        return None
    return f"{agent_id}:{idempotency_key}"


def claim_or_replay(key: str) -> Tuple[Optional[Claim], Optional[Response]]:
    """Claim ``key`` for this request under a fresh ownership identity, or return the prior outcome.

    Claim-before-process with an owner-fenced lease. The outcomes:

    - **claimed** → ``(Claim, None)``: this caller owns the run and must pass
      the returned :class:`Claim` to :func:`finalize` (success/non-2xx) or
      :func:`release` (error) afterwards, and may start a heartbeat with
      :func:`start_lease_heartbeat`.
    - **``completed`` within the dedup TTL** → ``(None, <cached response>)``:
      replay the stored body + status code without re-running.
    - **live ``pending`` lease** → ``(None, <409 response>)``: a same-key
      request is in progress with a current lease.
    - **expired/ownerless-stale ``pending``** → the claim CAS takes over
      atomically and returns a :class:`Claim` with a new ``owner_id``; the
      previous holder's later mutations are fenced by that identity.

    Args:
        key: The tenant-scoped idempotency key.

    Returns:
        ``(claim, response)``. Exactly one is non-``None``: a claim handle
        when this caller owns the run, or the response to return immediately
        (replay/409).
    """
    owner_id = str(uuid.uuid4())
    task_id = str(uuid.uuid4())
    now = _now()
    with db_session() as conn:
        claimed = IdempotencyRepository(conn).claim_request_lease(
            key=key,
            task_name=TASK_NAME,
            task_id=task_id,
            owner_id=owner_id,
            ttl_seconds=LEASE_TTL_SECONDS,
            now=now,
            legacy_stale_seconds=STALE_PENDING_SECONDS,
        )
    if claimed is not None:
        return (
            Claim(
                key=key,
                owner_id=owner_id,
                task_id=task_id,
                ttl_seconds=LEASE_TTL_SECONDS,
            ),
            None,
        )

    # The CAS lost: resolve why against the committed row. The upsert only
    # withholds its RETURNING row for a blocker it did not replace, so the
    # row is always visible here.
    with db_readonly() as conn:
        existing = IdempotencyRepository(conn).get_task(key)

    if existing is not None and existing.get("status") == "completed":
        return None, _replay_response(existing.get("result_json"))

    # A pending row with a live lease (or an ownerless row still inside the
    # legacy stale window): another request is in flight.
    return None, _conflict_response()


def renew(claim: Claim) -> bool:
    """Renew ``claim``'s lease if it is still the current holder.

    This is the owner-conditional 续占 operation used by the heartbeat and by
    callers driving a controlled clock.

    Args:
        claim: The claim handle returned by :func:`claim_or_replay`.

    Returns:
        ``True`` when the lease expiry was bumped; ``False`` when ownership
        was lost (taken over after expiry, row terminal or gone).
    """
    try:
        with db_session() as conn:
            return IdempotencyRepository(conn).renew_request_lease(
                key=claim.key,
                owner_id=claim.owner_id,
                ttl_seconds=claim.ttl_seconds,
                now=_now(),
            )
    except Exception:
        logger.exception(
            "v1 idempotency lease renew failed for key=%s owner=%s",
            claim.key,
            claim.owner_id,
        )
        return False


def finalize(claim: Claim, response: Response) -> bool:
    """Cache a successful (2xx) response under ``claim``, or release otherwise.

    The terminal write is conditional on ``claim.owner_id`` still owning the
    pending row, so a stale holder's late completion is a no-op and cannot
    overwrite the current holder's result. Non-2xx responses are not cached
    — the claim is owner-scoped released so a genuine retry can still succeed
    (matches OpenAI).

    Args:
        claim: The claim handle this request owns.
        response: The Flask response produced by running the request.

    Returns:
        ``True`` when this holder's result was committed (or its error claim
        was released); ``False`` when the stale holder's operation was
        fenced out. Best-effort DB failures are logged and return ``False``
        rather than raising — the task response must not fail because the
        dedup record could not be written.
    """
    status_code = response.status_code
    if not (200 <= status_code < 300):
        return release(claim)
    try:
        body = response.get_json(silent=True)
    except Exception:
        body = None
    result_json = {"status_code": status_code, "body": body}
    try:
        with db_session() as conn:
            committed = IdempotencyRepository(conn).complete_request_lease(
                key=claim.key,
                owner_id=claim.owner_id,
                result_json=result_json,
            )
    except Exception:
        logger.exception(
            "Failed to finalize v1 idempotency record for key=%s owner=%s",
            claim.key,
            claim.owner_id,
        )
        return False
    if not committed:
        logger.warning(
            "v1 idempotency finalize fenced out: key=%s owner=%s is no longer "
            "the lease holder; the current holder's result stands",
            claim.key,
            claim.owner_id,
        )
    return committed


def release(claim: Claim) -> bool:
    """Delete this request's pending claim on the error path, owner-scoped.

    A late release from a request whose lease was taken over matches no row
    (the new holder's ``lease_owner_id`` differs), so it cannot delete the
    new request's placeholder. Used on the error path (non-2xx or an
    exception before finalize) so a failed first attempt never blocks a
    legitimate retry.

    Args:
        claim: The claim handle this request owns.

    Returns:
        ``True`` when this holder's pending row was deleted; ``False`` when
        the operation was fenced or the DB write failed.
    """
    try:
        with db_session() as conn:
            deleted = IdempotencyRepository(conn).release_request_lease(
                key=claim.key,
                owner_id=claim.owner_id,
            )
    except Exception:
        logger.exception(
            "Failed to release v1 idempotency claim for key=%s owner=%s",
            claim.key,
            claim.owner_id,
        )
        return False
    if not deleted:
        logger.info(
            "v1 idempotency release skipped (not the current holder): key=%s owner=%s",
            claim.key,
            claim.owner_id,
        )
    return deleted


def start_lease_heartbeat(claim: Claim) -> Tuple[threading.Thread, threading.Event]:
    """Spawn a daemon thread that renews ``claim`` every heartbeat interval.

    Mirrors :func:`docsgpt.api.user.idempotency._start_lease_heartbeat` so
    the HTTP and Celery lease heartbeats share shape and cadence. The renew
    is owner-conditional; a lost lease is logged but does not kill the task
    body — the running response still completes and its finalize is fenced
    by the same identity check.

    Args:
        claim: The claim to keep alive.

    Returns:
        The started thread and its stop event; pass both to
        :func:`stop_lease_heartbeat` when the request finishes.
    """
    stop_event = threading.Event()
    thread = threading.Thread(
        target=_lease_heartbeat_loop,
        args=(claim, stop_event, LEASE_HEARTBEAT_INTERVAL),
        daemon=True,
        name=f"v1-idempotency-lease:{claim.key[:32]}",
    )
    thread.start()
    return thread, stop_event


def stop_lease_heartbeat(thread: threading.Thread, stop_event: threading.Event) -> None:
    """Signal the heartbeat thread to exit and join with a short timeout."""
    stop_event.set()
    thread.join(timeout=10)


def _lease_heartbeat_loop(
    claim: Claim,
    stop_event: threading.Event,
    interval: int,
) -> None:
    """Renew the lease until stopped or ownership is lost.

    A failed renewal (``False``) means another request took the lease after
    expiry; log once per tick at warning level and keep ticking so a later
    state change is still observable.
    """
    while not stop_event.wait(interval):
        if not renew(claim):
            logger.warning(
                "v1 idempotency lease lost mid-request for key=%s owner=%s (another request may have taken over)",
                claim.key,
                claim.owner_id,
            )


def _replay_response(result_json: Optional[Dict[str, Any]]) -> Response:
    """Rebuild a Flask response from a cached ``result_json`` row."""
    status_code = 200
    body: Any = None
    if isinstance(result_json, dict):
        status_code = int(result_json.get("status_code", 200))
        body = result_json.get("body")
    return make_response(jsonify(body), status_code)


def _conflict_response() -> Response:
    """OpenAI-shaped 409 for a same-key request already in progress."""
    return make_response(
        jsonify(
            {
                "error": {
                    "message": ("A request with this Idempotency-Key is already in progress"),
                    "type": "idempotency_conflict",
                }
            }
        ),
        409,
    )
