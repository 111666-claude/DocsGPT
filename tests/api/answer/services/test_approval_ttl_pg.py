"""A paused approval keeps for a configurable, possibly multi-day window, end to end in Postgres.

The chat's continuation row used to live a fixed 30 minutes. The approval
window is a deployment setting and may span days: the storage row's expiry now
covers the window, and the window itself is stamped on every approval call when
the turn pauses. A resume still claims the row atomically (so two approvals
run the call at most once), and a row past its window can neither be loaded,
claimed nor replayed back to life.
"""

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest
from sqlalchemy import text

from docsgpt.storage.db.repositories.conversations import ConversationsRepository
from docsgpt.storage.db.repositories.pending_tool_state import PendingToolStateRepository

NOW = datetime(2026, 12, 4, 9, 0, tzinfo=timezone.utc)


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
    }


@pytest.fixture()
def conversation(pg_conn):
    conv = ConversationsRepository(pg_conn).create("u-ttl", name="paused")
    return str(conv["id"])


class TestConfigurableStorageTtl:
    def test_the_row_lives_as_long_as_the_configured_window(self, pg_conn, conversation, monkeypatch):
        monkeypatch.setattr("docsgpt.core.settings.settings.TOOL_APPROVAL_TTL_SECONDS", 3 * 86400)
        repo = PendingToolStateRepository(pg_conn)
        repo.save_state(
            conversation, "u-ttl",
            messages=[], pending_tool_calls=[_approval_call()], tools_dict={},
            tool_schemas=[], agent_config={},
        )
        stored = pg_conn.execute(
            text("SELECT expires_at, created_at FROM pending_tool_state WHERE conversation_id = CAST(:c AS uuid)"),
            {"c": conversation},
        ).fetchone()
        age = stored.expires_at - stored.created_at
        assert timedelta(days=3) - timedelta(seconds=1) <= age <= timedelta(days=3) + timedelta(seconds=1)

    def test_the_default_window_is_30_minutes(self, pg_conn, conversation):
        repo = PendingToolStateRepository(pg_conn)
        repo.save_state(
            conversation, "u-ttl",
            messages=[], pending_tool_calls=[_approval_call()], tools_dict={},
            tool_schemas=[], agent_config={},
        )
        stored = pg_conn.execute(
            text("SELECT expires_at, created_at FROM pending_tool_state WHERE conversation_id = CAST(:c AS uuid)"),
            {"c": conversation},
        ).fetchone()
        age = stored.expires_at - stored.created_at
        assert timedelta(minutes=30) - timedelta(seconds=1) <= age <= timedelta(minutes=30) + timedelta(seconds=1)

    def test_an_explicit_ttl_argument_wins_over_the_setting(self, pg_conn, conversation, monkeypatch):
        monkeypatch.setattr("docsgpt.core.settings.settings.TOOL_APPROVAL_TTL_SECONDS", 99999)
        repo = PendingToolStateRepository(pg_conn)
        repo.save_state(
            conversation, "u-ttl",
            messages=[], pending_tool_calls=[], tools_dict={},
            tool_schemas=[], agent_config={}, ttl_seconds=120,
        )
        stored = pg_conn.execute(
            text("SELECT expires_at, created_at FROM pending_tool_state WHERE conversation_id = CAST(:c AS uuid)"),
            {"c": conversation},
        ).fetchone()
        assert abs((stored.expires_at - stored.created_at).total_seconds() - 120) <= 1


class TestWindowStampedOnPause:
    def test_every_approval_call_carries_its_deadline(self, pg_conn, conversation, monkeypatch):
        monkeypatch.setattr("docsgpt.core.settings.settings.TOOL_APPROVAL_TTL_SECONDS", 86400)

        class _FixedDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                return NOW

        with _patch_db(pg_conn), patch("docsgpt.agents.approval_window.datetime", _FixedDatetime):
            from docsgpt.api.answer.services.continuation_service import ContinuationService

            ContinuationService().save_state(
                conversation_id=conversation, user="u-ttl",
                messages=[], pending_tool_calls=[_approval_call(), _approval_call("c2")],
                tools_dict={}, tool_schemas=[], agent_config={},
            )
        row = PendingToolStateRepository(pg_conn).load_state_any(conversation, "u-ttl")
        deadlines = {c["call_id"]: c["approval_expires_at"] for c in row["pending_tool_calls"]}
        assert deadlines == {
            "c1": (NOW + timedelta(days=1)).isoformat(),
            "c2": (NOW + timedelta(days=1)).isoformat(),
        }

    def test_a_non_approval_call_gets_no_window(self, pg_conn, conversation):
        repo = PendingToolStateRepository(pg_conn)
        client_call = {**_approval_call("c1"), "pause_type": "requires_client_execution"}
        repo.save_state(
            conversation, "u-ttl",
            messages=[], pending_tool_calls=[client_call], tools_dict={},
            tool_schemas=[], agent_config={},
        )
        row = repo.load_state_any(conversation, "u-ttl")
        assert "approval_expires_at" not in row["pending_tool_calls"][0]


class TestReplayAndIdempotency:
    def _paused(self, pg_conn, conversation, *, ttl):
        repo = PendingToolStateRepository(pg_conn)
        repo.save_state(
            conversation, "u-ttl",
            messages=[], pending_tool_calls=[_approval_call()], tools_dict={},
            tool_schemas=[], agent_config={}, ttl_seconds=ttl,
        )

    def test_two_concurrent_claims_release_the_call_at_most_once(self, pg_conn, conversation):
        self._paused(pg_conn, conversation, ttl=3600)
        repo = PendingToolStateRepository(pg_conn)
        first = repo.claim_state(conversation, "u-ttl", ["c1"])
        second = repo.claim_state(conversation, "u-ttl", ["c1"])
        assert first is not None and second is None

    def test_an_expired_row_is_not_revived_by_a_replayed_claim(self, pg_conn, conversation):
        self._paused(pg_conn, conversation, ttl=3600)
        pg_conn.execute(
            text(
                "UPDATE pending_tool_state SET expires_at = clock_timestamp() - interval '1 second' "
                "WHERE conversation_id = CAST(:c AS uuid)"
            ),
            {"c": conversation},
        )
        repo = PendingToolStateRepository(pg_conn)
        # A reconnect re-sends the same approval actions: the row is past its window.
        assert repo.load_state(conversation, "u-ttl") is None
        assert repo.claim_state(conversation, "u-ttl", ["c1"]) is None
        # And flipping it back for a crashed-resume retry must not hand back an expired row live.
        assert repo.mark_resuming(conversation, "u-ttl") is False

    def test_release_claim_never_shortens_a_long_window(self, pg_conn, conversation):
        self._paused(pg_conn, conversation, ttl=3 * 86400)
        repo = PendingToolStateRepository(pg_conn)
        assert repo.claim_state(conversation, "u-ttl", ["c1"]) is not None
        # The resume crashes almost immediately; its retry must keep the multi-day window.
        assert repo.release_claim(conversation, "u-ttl", ttl_extension_seconds=1800) is True
        row = repo.load_state_any(conversation, "u-ttl")
        assert row["status"] == "pending"
        expires_at = row["expires_at"]
        if isinstance(expires_at, str):
            expires_at = datetime.fromisoformat(expires_at)
        assert expires_at > datetime.now(timezone.utc) + timedelta(days=2, hours=23)
