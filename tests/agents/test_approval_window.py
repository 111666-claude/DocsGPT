"""The configurable validity window of a tool call waiting for approval.

A paused turn can wait days for an approval. The window is decided once, when
the call pauses (``stamp_approval_window``), and read again when the call is
resumed (``approval_expired``): an approval landing after the deadline is
refused even when the row that stored the pause is still around.

Time is injected everywhere so the tests run on a fake clock; nothing here
reads the wall clock itself.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone


from docsgpt.agents.approval_window import (
    APPROVAL_EXPIRED_REASON,
    DEFAULT_APPROVAL_TTL_SECONDS,
    MAX_APPROVAL_TTL_SECONDS,
    approval_expired,
    stamp_approval_window,
    ttl_seconds,
)

T0 = datetime(2026, 12, 4, 9, 0, tzinfo=timezone.utc)


class TestTtlSeconds:
    def test_default_when_unset(self):
        assert ttl_seconds(None) == DEFAULT_APPROVAL_TTL_SECONDS

    def test_explicit_value_passes_through(self, monkeypatch):
        monkeypatch.setattr("docsgpt.core.settings.settings.TOOL_APPROVAL_TTL_SECONDS", 900)
        assert ttl_seconds(900) == 900

    def test_setting_value_when_no_override(self, monkeypatch):
        monkeypatch.setattr("docsgpt.core.settings.settings.TOOL_APPROVAL_TTL_SECONDS", 7200)
        assert ttl_seconds(None) == 7200

    def test_negative_and_zero_fall_back_to_default(self):
        assert ttl_seconds(0) == DEFAULT_APPROVAL_TTL_SECONDS
        assert ttl_seconds(-5) == DEFAULT_APPROVAL_TTL_SECONDS

    def test_capped_at_the_maximum(self):
        assert ttl_seconds(MAX_APPROVAL_TTL_SECONDS + 10) == MAX_APPROVAL_TTL_SECONDS


class TestStampApprovalWindow:
    def test_stamps_creation_and_deadline_on_each_approval_call(self):
        pending = [
            {"call_id": "c1", "pause_type": "awaiting_approval"},
            {"call_id": "c2", "pause_type": "awaiting_approval"},
            # A client-side or question call waits too but is not an approval.
            {"call_id": "c3", "pause_type": "requires_client_execution"},
        ]
        stamped = stamp_approval_window(pending, now=T0, ttl_seconds_value=3600)
        approval = {c["call_id"]: c for c in stamped}
        assert approval["c1"]["approval_created_at"] == T0.isoformat()
        assert approval["c1"]["approval_expires_at"] == (T0 + timedelta(seconds=3600)).isoformat()
        assert approval["c2"]["approval_expires_at"] == approval["c1"]["approval_expires_at"]
        assert "approval_expires_at" not in approval["c3"]

    def test_does_not_mutate_other_pause_types(self):
        pending = [{"call_id": "q1", "pause_type": "awaiting_answer"}]
        assert stamp_approval_window(pending, now=T0) == pending

    def test_idempotent_an_existing_window_is_kept(self):
        existing = (T0 + timedelta(days=2)).isoformat()
        pending = [
            {"call_id": "c1", "pause_type": "awaiting_approval", "approval_expires_at": existing},
        ]
        stamped = stamp_approval_window(pending, now=T0, ttl_seconds_value=60)
        assert stamped[0]["approval_expires_at"] == existing


class TestApprovalExpired:
    def _call(self, **overrides):
        base = {
            "call_id": "c1",
            "pause_type": "awaiting_approval",
            "approval_created_at": T0.isoformat(),
            "approval_expires_at": (T0 + timedelta(seconds=3600)).isoformat(),
        }
        base.update(overrides)
        return base

    def test_alive_before_the_deadline(self):
        assert approval_expired(self._call(), now=T0 + timedelta(seconds=3599)) is False

    def test_expired_at_and_after_the_deadline(self):
        assert approval_expired(self._call(), now=T0 + timedelta(seconds=3600)) is True
        assert approval_expired(self._call(), now=T0 + timedelta(days=3)) is True

    def test_missing_window_is_left_to_the_storage_ttl(self):
        # A call saved before windows shipped has no window: it is not governed
        # here — the storage row's own TTL and the live recheck bound it — so a
        # present row is not treated as expired.
        call = self._call()
        del call["approval_expires_at"]
        assert approval_expired(call, now=T0 + timedelta(days=9)) is False

    def test_unreadable_deadline_counts_as_expired(self):
        assert approval_expired(self._call(approval_expires_at="not-a-date"), now=T0) is True
        assert approval_expired(self._call(approval_expires_at=12345), now=T0) is True

    def test_non_approval_calls_are_never_governed_by_the_window(self):
        client_call = {"call_id": "c2", "pause_type": "requires_client_execution"}
        assert approval_expired(client_call, now=T0 + timedelta(days=9)) is False

    def test_reason_constant_is_a_sentence(self):
        assert APPROVAL_EXPIRED_REASON.endswith(".")
