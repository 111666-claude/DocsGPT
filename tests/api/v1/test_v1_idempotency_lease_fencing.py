"""Acceptance: owner-fenced Idempotency-Key lease under a controllable clock.

The regression this closes: with the same ``Idempotency-Key``, request A's
lease lapses (its heartbeat stopped / the process stalled) and request B takes
over. A then wakes and its late ``finalize``/``release`` used to be key-only
writes — overwriting B's pending placeholder with A's result or deleting B's
row outright — which broke the dedup guard and let the agent run (and bill)
again.

The fix makes claim, renew, complete and release conditional on the request's
per-claim ownership identity (``lease_owner_id`` fencing token). These tests
interleave the two requests against a real ephemeral Postgres with a
:class:`FakeClock` (no real TTL waits) and accept the contract from the task:

- exactly **one answer write** and **one billing charge** for the winning
  (new holder) run;
- the stale holder's late renew/complete/release are all no-ops;
- the **new holder's result is replayable** by a later same-key request;
- the real ``/v1/chat/completions`` route wires the handle end-to-end and a
  keyless request is unaffected (the latter is pinned in
  ``test_v1_idempotency.py``).
"""

from __future__ import annotations

import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List
from unittest.mock import patch

import pytest
from flask import Flask
from sqlalchemy import text as sa_text

from docsgpt.api.v1 import idempotency as v1_idem
from docsgpt.api.v1.idempotency import (
    LEASE_TTL_SECONDS,
    Claim,
    claim_or_replay,
    finalize,
    release,
    renew,
    scoped_key,
)

# Reuse the repo's real route wiring + counting fake agent.
from tests.api.v1.test_v1_idempotency import (
    _build_app,
    _make_response,
    _post_chat,
    _row_count,
    _seed_agent,
    _seed_user,
    _wire_idem_db,
)
from tests.api.v1.test_v1_idempotency import _CountingAnswerAgent
from tests.api.v1.test_v1_tool_pause_finalization import _wire_v1_route_db

pytestmark = pytest.mark.fresh_db


# ---------------------------------------------------------------------------
# Controllable clock + workload ledger
# ---------------------------------------------------------------------------


class FakeClock:
    """A clock the test advances explicitly; installed as ``v1_idem._now``."""

    def __init__(self) -> None:
        # Start at the real instant so the fake timestamps stay in the same
        # epoch as Postgres' ``now()`` (only seconds are advanced).
        self.current = datetime.now(timezone.utc)

    def now(self) -> datetime:
        return self.current

    def advance(self, seconds: float) -> datetime:
        self.current += timedelta(seconds=seconds)
        return self.current


@dataclass(frozen=True)
class Charge:
    """One billing charge attributed to the request identity that ran."""

    owner_id: str
    key: str
    units: int


@dataclass
class WorkloadLedger:
    """Instruments the protected agent body: answer persistence + billing.

    In the real route these happen inside the run between claim and
    finalize (conversation-message write and token-usage charge); here the
    ledger is the explicit seam the acceptance assertions count.
    """

    answer_writes: int = 0
    answers: List[str] = field(default_factory=list)
    charges: List[Charge] = field(default_factory=list)

    def run(self, claim: Claim, answer_text: str, *, charge_units: int = 1) -> str:
        """Execute the holder's agent workload once: write the answer and bill."""
        self.answer_writes += 1
        self.answers.append(answer_text)
        self.charges.append(Charge(owner_id=claim.owner_id, key=claim.key, units=charge_units))
        return answer_text


WINNER_ANSWER = "NEW-HOLDER-WINNER-ANSWER-42"
STALE_ANSWER = "OLD-HOLDER-STALE-ANSWER-7"


# ---------------------------------------------------------------------------
# Headline acceptance — controlled-clock interleaving of two requests
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_controlled_clock_interleaving_one_answer_one_charge_winner_replays(pg_engine, monkeypatch):
    app = Flask(__name__)
    _wire_idem_db(pg_engine, monkeypatch)
    clock = FakeClock()
    monkeypatch.setattr(v1_idem, "_now", clock.now)

    key = f"agent:{uuid.uuid4().hex}"
    ledger = WorkloadLedger()

    with app.app_context():
        # ---- t0: request A claims the key (old holder) --------------------
        lease_a, replay_a = claim_or_replay(key)
        assert lease_a is not None
        assert replay_a is None
        assert lease_a.ttl_seconds == LEASE_TTL_SECONDS

        # A's heartbeat renews while its lease is still live (续占 works and
        # is owner-conditional).
        clock.advance(LEASE_TTL_SECONDS // 2)
        assert renew(lease_a) is True

        # A's process then stalls (heartbeat stops). Advance past the TTL so
        # its lease is expired and the key is reclaimable.
        clock.advance(LEASE_TTL_SECONDS + 5)

        # ---- t1: request B (same key) claims and takes over ---------------
        lease_b, replay_b = claim_or_replay(key)
        assert lease_b is not None
        assert replay_b is None
        assert lease_b.owner_id != lease_a.owner_id  # new fencing identity

        # The stale owner's renewal is now rejected by the ownership predicate.
        assert renew(lease_a) is False
        # The current holder can renew.
        assert renew(lease_b) is True

        # ---- B runs the agent exactly once: one answer write + one charge --
        ledger.run(lease_b, WINNER_ANSWER, charge_units=1)
        winner_response = _make_response(
            app,
            {"id": "chatcmpl-winner", "choices": [{"message": {"content": WINNER_ANSWER}}]},
            200,
        )
        stale_response = _make_response(
            app,
            {"id": "chatcmpl-stale", "choices": [{"message": {"content": STALE_ANSWER}}]},
            200,
        )

        # ---- A wakes DURING B's run and emits its late operations ---------
        # B's placeholder is still ``pending`` here, so a key-only write
        # (the old bug) would delete it or overwrite it. The owner predicates
        # must reject both stale operations.
        assert release(lease_a) is False
        assert finalize(lease_a, stale_response) is False

        # B's placeholder survived untouched: still pending, owned by B, no
        # result yet (A's stale body did not land).
        with pg_engine.connect() as conn:
            pending_row = conn.execute(
                sa_text("SELECT status, lease_owner_id, result_json FROM task_dedup WHERE idempotency_key = :k"),
                {"k": key},
            ).fetchone()
        assert pending_row[0] == "pending"
        assert pending_row[1] == lease_b.owner_id
        assert pending_row[2] is None

        # ---- B (the current holder) commits its result ---------------------
        assert finalize(lease_b, winner_response) is True

        # A's late operations after B committed are no-ops as well.
        assert release(lease_a) is False
        assert finalize(lease_a, stale_response) is False

        # ---- Acceptance counts: exactly one answer write, one billing ------
        assert ledger.answer_writes == 1
        assert ledger.answers == [WINNER_ANSWER]
        assert len(ledger.charges) == 1
        assert ledger.charges[0].owner_id == lease_b.owner_id
        assert ledger.charges[0].key == key

        # ---- The stored row is the NEW holder's completed response ---------
        with pg_engine.connect() as conn:
            row = conn.execute(
                sa_text(
                    "SELECT status, lease_owner_id, lease_expires_at, "
                    "result_json->'body'->'choices'->0->'message'->'content' AS answer "
                    "FROM task_dedup WHERE idempotency_key = :k"
                ),
                {"k": key},
            ).fetchone()
        assert row is not None
        assert row[0] == "completed"
        assert row[1] is None  # lease cleared on commit
        assert row[2] is None
        assert row[3] == WINNER_ANSWER

        # ---- A later same-key retry replays the new holder's result --------
        lease_c, replay_c = claim_or_replay(key)
        assert lease_c is None
        assert replay_c is not None
        assert replay_c.status_code == 200
        replayed = replay_c.get_json()
        assert replayed["choices"][0]["message"]["content"] == WINNER_ANSWER
        # The stale answer never reached the cache.
        assert STALE_ANSWER not in str(replayed)

        # The winning holder's own release after completion is a no-op too.
        assert release(lease_b) is False


# ---------------------------------------------------------------------------
# Route-level acceptance — real /v1 stack, real answer row, billing seam
# ---------------------------------------------------------------------------


class _WinnerAgent(_CountingAnswerAgent):
    """Fake agent whose single run emits the new holder's distinct answer."""

    ANSWER_TEXT = WINNER_ANSWER


def _build_winner_agent(*_args: Any, **_kwargs: Any) -> _WinnerAgent:
    # Patched onto ``StreamProcessor.build_agent`` as a plain function, so the
    # descriptor binds the processor instance as the first positional arg;
    # absorb it here (the existing suite uses a bound test method for the same
    # reason).
    return _WinnerAgent()


@pytest.mark.integration
def test_route_takeover_interleaving_one_answer_one_billed_run_winner_replays(pg_engine, monkeypatch):
    """Drive the real blueprint with a clocked takeover of a stalled old claim.

    Request A is the old holder claimed through the module (its route run is
    the stalled request whose only later actions are the fenced late ops).
    Request B goes through the real HTTP endpoint after the clock expires A's
    lease, so B's run writes the real conversation answer row and opens the
    real run-billing context exactly once. A's late finalize/release are
    rejected; a third POST replays B's byte-for-byte response without another
    agent run.
    """
    import docsgpt.api.answer.routes.base as base_mod

    user_id = f"user-{uuid.uuid4().hex[:8]}"
    api_key = f"key-{uuid.uuid4().hex[:8]}"
    with pg_engine.begin() as conn:
        _seed_user(conn, user_id)
        agent_id = _seed_agent(conn, user_id, api_key)

    app = _build_app()
    raw_key = f"accept-{uuid.uuid4().hex}"
    scoped = scoped_key(raw_key, str(agent_id))
    assert scoped is not None

    clock = FakeClock()
    _CountingAnswerAgent.gen_calls = 0
    billing_events: List[Dict[str, Any]] = []
    real_billed_to = base_mod.billed_to

    @contextmanager
    def _counting_billed_to(*args: Any, **kwargs: Any):
        # One entry per protected run that enters run billing.
        billing_events.append({"args": args, "kwargs": kwargs})
        with real_billed_to(*args, **kwargs) as billing:
            yield billing

    question_body = {
        "messages": [{"role": "user", "content": "what is the answer?"}],
        "docsgpt": {"save_conversation": True},
    }

    with (
        _wire_v1_route_db(pg_engine, monkeypatch),
        patch(
            "docsgpt.api.answer.services.stream_processor.StreamProcessor.build_agent",
            _build_winner_agent,
        ),
    ):
        _wire_idem_db(pg_engine, monkeypatch)
        monkeypatch.setattr(v1_idem, "_now", clock.now)
        monkeypatch.setattr(base_mod, "billed_to", _counting_billed_to)

        with app.app_context():
            # Old request A claims, then stalls past its lease.
            lease_a, replay_a = claim_or_replay(scoped)
            assert lease_a is not None and replay_a is None
            clock.advance(LEASE_TTL_SECONDS + 30)

            # New request B hits the real route with the same key.
            with app.test_client() as client:
                resp_b = _post_chat(client, question_body, api_key, idem_key=raw_key)

            assert resp_b.status_code == 200, resp_b.get_data(as_text=True)
            body_b = resp_b.get_json()
            assert body_b["choices"][0]["message"]["content"] == WINNER_ANSWER

            # The agent ran exactly once (only B's real run).
            assert _CountingAnswerAgent.gen_calls == 1
            # Exactly one persisted answer/conversation message row.
            with pg_engine.connect() as conn:
                assert _row_count(conn, user_id) == 1

            # Exactly one billed run opened (B's); the replay below must not
            # open another.
            assert len(billing_events) == 1

            # A wakes with its late completion + release: both fenced.
            stale_resp = _make_response(
                app,
                {"choices": [{"message": {"content": STALE_ANSWER}}]},
                200,
            )
            assert finalize(lease_a, stale_resp) is False
            assert release(lease_a) is False

            # A same-key retry through HTTP replays B's cached response.
            with app.test_client() as client:
                resp_c = _post_chat(client, question_body, api_key, idem_key=raw_key)

        assert resp_c.status_code == 200, resp_c.get_data(as_text=True)
        body_c = resp_c.get_json()
        assert body_c == body_b  # byte-for-byte cached response
        assert body_c["choices"][0]["message"]["content"] == WINNER_ANSWER
        # Replay did not re-run the agent, write another answer or bill again.
        assert _CountingAnswerAgent.gen_calls == 1
        assert len(billing_events) == 1
        with pg_engine.connect() as conn:
            assert _row_count(conn, user_id) == 1
            cached = conn.execute(
                sa_text(
                    "SELECT status, result_json->'body'->'choices'->0->"
                    "'message'->'content' AS answer FROM task_dedup "
                    "WHERE idempotency_key = :k"
                ),
                {"k": scoped},
            ).fetchone()
        assert cached[0] == "completed"
        assert cached[1] == WINNER_ANSWER


@pytest.mark.integration
def test_controlled_clock_live_lease_still_conflicts(pg_engine, monkeypatch):
    """Before the clock passes the TTL, a same-key retry gets 409 (no takeover)."""
    app = Flask(__name__)
    _wire_idem_db(pg_engine, monkeypatch)
    clock = FakeClock()
    monkeypatch.setattr(v1_idem, "_now", clock.now)
    key = f"agent:{uuid.uuid4().hex}"

    with app.app_context():
        lease_a, _ = claim_or_replay(key)
        assert lease_a is not None
        # Half a TTL later the lease is still live.
        clock.advance(LEASE_TTL_SECONDS // 2)
        lease_b, replay_b = claim_or_replay(key)
        assert lease_b is None
        assert replay_b is not None
        assert replay_b.status_code == 409
        # The original holder still owns the row.
        assert renew(lease_a) is True
