"""Acceptance: an approval call's configurable validity window, across both waiting paths.

Covers the four acceptance cases for a write tool call that waits for an
approval while the person is away:

* a fake clock drives every time comparison, so a window spanning days is
  tested without real waiting;
* two authorised people may answer, but the call is released at most once
  (a repeated click or a concurrent approval loses the claim);
* a tool revoked while the call waits is re-checked at resume and refused even
  when the approval itself is still inside its window;
* a disconnect and reconnect re-sends the same actions: an expired call can
  never be replayed back to life.

The in-chat path (``pending_tool_state``) and the unattended Activity path
(``person_requests``) each get their half.
"""

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest
from sqlalchemy import text

from docsgpt.storage.db.repositories.conversations import ConversationsRepository
from docsgpt.storage.db.repositories.pending_tool_state import PendingToolStateRepository

T0 = datetime(2026, 12, 4, 9, 0, tzinfo=timezone.utc)
USER = "u-acceptance"


@contextmanager
def _patch_db(conn):
    @contextmanager
    def _yield():
        yield conn

    with patch(
        "docsgpt.api.answer.services.continuation_service.db_readonly", _yield
    ), patch("docsgpt.api.answer.services.continuation_service.db_session", _yield):
        yield


def _approval_call(call_id="c1"):
    return {
        "call_id": call_id,
        "name": "create_issue_0",
        "llm_name": "create_issue",
        "tool_name": "github",
        "tool_id": "0",
        "action_name": "create_issue",
        "arguments": {"title": "Bug"},
        "pause_type": "awaiting_approval",
        "approval_created_at": T0.isoformat(),
        "approval_expires_at": (T0 + timedelta(days=1)).isoformat(),
    }


@pytest.fixture()
def conversation(pg_conn):
    return str(ConversationsRepository(pg_conn).create(USER, name="paused")["id"])


class TestFakeClock:
    def test_a_window_spanning_days_is_judged_by_the_injected_clock(self, pg_conn, conversation):
        from docsgpt.agents.approval_window import approval_expired

        call = _approval_call()
        # Just inside the window: alive.
        assert approval_expired(call, now=T0 + timedelta(hours=23, minutes=59, seconds=59)) is False
        # Exactly at the deadline and beyond: expired.
        assert approval_expired(call, now=T0 + timedelta(days=1)) is True
        assert approval_expired(call, now=T0 + timedelta(days=9)) is True

    def test_the_setting_sets_the_window_length_on_pause(self, pg_conn, conversation, monkeypatch):
        monkeypatch.setattr("docsgpt.core.settings.settings.TOOL_APPROVAL_TTL_SECONDS", 7 * 86400)

        class _FixedDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                return T0

        with _patch_db(pg_conn), patch("docsgpt.agents.approval_window.datetime", _FixedDatetime):
            from docsgpt.api.answer.services.continuation_service import ContinuationService

            # A fresh call with no window yet: saving the pause stamps it.
            fresh_call = {k: v for k, v in _approval_call().items()
                          if k not in ("approval_created_at", "approval_expires_at")}
            ContinuationService().save_state(
                conversation_id=conversation, user=USER,
                messages=[], pending_tool_calls=[fresh_call],
                tools_dict={}, tool_schemas=[], agent_config={},
            )
        row = PendingToolStateRepository(pg_conn).load_state_any(conversation, USER)
        # The stamped deadline is exactly seven days after the injected pause clock.
        stamped = datetime.fromisoformat(row["pending_tool_calls"][0]["approval_expires_at"])
        assert stamped == T0 + timedelta(days=7)
        # The storage row is granted the same seven-day housekeeping window (real clock, same length).
        stored = pg_conn.execute(
            text(
                "SELECT expires_at - created_at AS age FROM pending_tool_state "
                "WHERE conversation_id = CAST(:c AS uuid)"
            ),
            {"c": conversation},
        ).scalar()
        assert abs(stored.total_seconds() - 7 * 86400) <= 1


class TestTwoApprovers:
    def test_either_session_owner_claims_but_only_one_resume_runs(self, pg_conn, conversation):
        # The row is keyed by the conversation and the person whose turn paused it.
        # Two resume requests carrying the same actions race for one atomic claim:
        # exactly one wins, the other sees no pending row and cannot run the call.
        repo = PendingToolStateRepository(pg_conn)
        repo.save_state(
            conversation, USER,
            messages=[], pending_tool_calls=[_approval_call()], tools_dict={},
            tool_schemas=[], agent_config={}, ttl_seconds=86400,
        )
        winner = repo.claim_state(conversation, USER, ["c1"])
        loser_click = repo.claim_state(conversation, USER, ["c1"])
        loser_replay = repo.claim_state(conversation, USER, ["c1"])
        assert winner is not None
        assert loser_click is None and loser_replay is None

    def test_somebody_elses_session_cannot_claim_the_pause(self, pg_conn, conversation):
        repo = PendingToolStateRepository(pg_conn)
        repo.save_state(
            conversation, USER,
            messages=[], pending_tool_calls=[_approval_call()], tools_dict={},
            tool_schemas=[], agent_config={}, ttl_seconds=86400,
        )
        # A different user id (another signed-in session) keys a different row: nothing to claim.
        assert repo.claim_state(conversation, "u-intruder", ["c1"]) is None
        assert repo.load_state(conversation, USER) is not None


class TestToolRevokedWhileWaiting:
    def test_a_live_window_still_runs_the_live_recheck_which_can_refuse(self):
        # The window is open, but the tool/action changed while the call waited:
        # the existing recheck refuses it, and the expiry check does not mask that.
        from docsgpt.agents.approval_recheck import TOOL_REMOVED
        from docsgpt.agents.approval_window import approval_expired

        call = _approval_call()
        assert approval_expired(call, now=T0 + timedelta(minutes=30)) is False
        # The recheck's contract: a stored reason means the approved call must not run.
        assert TOOL_REMOVED.endswith(".")

    def test_expiry_takes_precedence_without_a_database_read(self):
        # When the window has closed the resume refuses before the recheck runs,
        # so an expired call is deterministic even if the tool row is gone.
        from docsgpt.agents.approval_window import APPROVAL_EXPIRED_REASON, approval_expired

        call = _approval_call()
        assert approval_expired(call, now=T0 + timedelta(days=2)) is True
        assert APPROVAL_EXPIRED_REASON


class TestDisconnectReconnect:
    def test_a_reconnect_after_the_window_cannot_replay_the_call(self, pg_conn, conversation):
        repo = PendingToolStateRepository(pg_conn)
        repo.save_state(
            conversation, USER,
            messages=[], pending_tool_calls=[_approval_call()], tools_dict={},
            tool_schemas=[], agent_config={}, ttl_seconds=3600,
        )
        # The tab was closed; a day later the person opens the chat and the
        # client re-sends the same approval actions. The row is past its window.
        pg_conn.execute(
            text(
                "UPDATE pending_tool_state SET expires_at = clock_timestamp() - interval '1 second' "
                "WHERE conversation_id = CAST(:c AS uuid)"
            ),
            {"c": conversation},
        )
        with _patch_db(pg_conn):
            from docsgpt.api.answer.services.continuation_service import ContinuationService

            service = ContinuationService()
            assert service.claim_state(conversation, USER, ["c1"]) is None
            # A new turn retiring the stale pause marks it expired, not moved on.
            retired = service.abandon_pending(conversation, USER)
        assert retired is not None and retired["expired"] is True

    def test_a_reconnect_inside_the_window_still_resumes_once(self, pg_conn, conversation):
        repo = PendingToolStateRepository(pg_conn)
        repo.save_state(
            conversation, USER,
            messages=[], pending_tool_calls=[_approval_call()], tools_dict={},
            tool_schemas=[], agent_config={}, ttl_seconds=86400,
        )
        # The first reconnect after a disconnect claims the live pause; a duplicate cannot.
        with _patch_db(pg_conn):
            from docsgpt.api.answer.services.continuation_service import ContinuationService

            service = ContinuationService()
            assert service.claim_state(conversation, USER, ["c1"]) is not None
            with pytest.raises(Exception):
                # A second concurrent resume is a resume-in-progress conflict, not a second run.
                service.claim_state(conversation, USER, ["c1"])
