"""Acceptance for an unattended tool approval's configurable wait and one-shot claim.

The Activity path (a scheduled, webhook or key run with nobody in the chat)
stores its own deadline on the ``person_requests`` row, derived from the
agent's ``unattended_approvals.wait`` setting. These tests pin the acceptance
contract with a fake clock and real repositories:

* the configured ``wait`` becomes the row's deadline, and an answer at or past
  it is refused (an expired call can never be approved);
* two people the request asks may answer, concurrently or by repeated clicks,
  but exactly one answer settles it and the paused run resumes at most once;
* an outsider's answer is refused, so only a person the request asks can
  approve;
* a reconnect that re-delivers the resume after the request settled is a
  no-op, never a second run.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from unittest.mock import patch

import pytest

from docsgpt.person_requests import service, tool_pause, tool_resume
from docsgpt.storage.db.repositories.agents import AgentsRepository
from docsgpt.storage.db.repositories.person_requests import PersonRequestsRepository
from docsgpt.storage.db.repositories.team_members import TeamMembersRepository
from docsgpt.storage.db.repositories.teams import TeamsRepository
from docsgpt.workspaces.principal import principal_id

from tests.person_requests.test_tool_requests import (
    ADMIN,
    OWNER,
    SETTER,
    _call,
    _continuation,
    _fixed,
    _open_tool_requests,
    _paused_agent,
    _pauses,
    FakeHeadless,
    routed,
)


@pytest.fixture()
def headless():
    fake = FakeHeadless()
    with patch("docsgpt.agents.headless_runner.run_agent_headless", fake):
        yield fake


def _team(conn) -> str:
    team = TeamsRepository(conn).create("Approvals", f"appr-{uuid.uuid4().hex[:6]}", OWNER)
    tid = str(team["id"])
    members = TeamMembersRepository(conn)
    members.add_member(tid, OWNER, role="team_admin")
    members.add_member(tid, ADMIN, role="team_admin")
    members.add_member(tid, SETTER, role="team_editor")
    return tid


def _agent(conn, wait: str) -> dict:
    """A classic team agent whose unattended gated calls ask the team's Admins, waiting ``wait``."""
    owner = principal_id(_team(conn))
    setting = {"mode": "ask", "ask": {"mode": "roles", "role": "admin"}, "wait": wait}
    return AgentsRepository(conn).create(
        owner, "Approval Window", "published", agent_type="classic",
        config={"unattended_approvals": setting},
    )


def _pause(conn, agent):
    with routed(conn):
        tool_pause.pause_for_approval(
            _fixed(agent), agent=_paused_agent(), continuation=_continuation(_call())
        )


def _deadline(request) -> datetime:
    value = request["deadline"]
    return datetime.fromisoformat(value) if isinstance(value, str) else value


def _answer(conn, request_id, user, answer="approve", **kw):
    with routed(conn) as sent:
        outcome = service.answer_request(str(request_id), user, answer=answer, **kw)
    return outcome, sent


class TestConfigurableWaitAndFakeClock:
    def test_the_wait_choice_sets_the_request_deadline(self, pg_conn):
        # Both timestamps come through one create_request(now=...) call, so the
        # gap is the configured wait; a small tolerance absorbs the test box's
        # Python/Postgres clock skew (the row's two columns are stamped apart).
        agent = _agent(pg_conn, "7d")
        with routed(pg_conn, resume_now=False):
            tool_pause.pause_for_approval(
                _fixed(agent), agent=_paused_agent(), continuation=_continuation(_call())
            )
        [request] = _open_tool_requests(pg_conn)
        gap = (_deadline(request) - request["created_at"]).total_seconds()
        assert abs(gap - 7 * 86400) < 30

    def test_an_answer_at_the_deadline_is_refused_and_the_sweep_denies(self, pg_conn, headless):
        agent = _agent(pg_conn, "1h")
        _pause(pg_conn, agent)
        [request] = _open_tool_requests(pg_conn)
        deadline = _deadline(request)
        # The person clicks approve exactly at the deadline: refused, nothing runs.
        with routed(pg_conn):
            outcome = service.answer_request(str(request["id"]), ADMIN, answer="approve", now=deadline)
        assert outcome.error == service.EXPIRED
        assert headless.calls == []
        # The sweep then settles it expired and the run goes on with a denial.
        with routed(pg_conn):
            expired = service.expire_overdue_requests(now=deadline + timedelta(seconds=1))
        assert [str(r["id"]) for r in expired] == [str(request["id"])]
        resumed = headless.calls[0]["tool_resume"]
        assert resumed["actions"] == [{"call_id": "call-1", "decision": "denied"}]
        assert resumed["denials"] == {"call-1": tool_resume.NOT_ANSWERED}

    def test_an_answer_just_inside_the_window_is_accepted(self, pg_conn, headless):
        agent = _agent(pg_conn, "1h")
        _pause(pg_conn, agent)
        [request] = _open_tool_requests(pg_conn)
        outcome, _sent = _answer(
            pg_conn, request["id"], ADMIN, now=_deadline(request) - timedelta(seconds=1)
        )
        assert outcome.error is None
        assert headless.calls[0]["tool_resume"]["actions"] == [
            {"call_id": "call-1", "decision": "approved"}
        ]


class TestTwoApproversOneRelease:
    def test_either_admin_may_approve_and_the_second_click_loses(self, pg_conn, headless):
        agent = _agent(pg_conn, "1d")
        _pause(pg_conn, agent)
        [request] = _open_tool_requests(pg_conn)
        outcome, sent = _answer(pg_conn, request["id"], ADMIN)
        assert outcome.error is None
        assert sent["results"] == [{"resumed": True, "status": "completed"}]
        second, _ = _answer(pg_conn, request["id"], OWNER)
        assert second.error == service.ALREADY_ANSWERED
        # The call ran exactly once, attributed to the admin who answered first.
        assert len(headless.calls) == 1
        assert headless.calls[0]["tool_resume"]["deciders"]["call-1"].user_id == ADMIN

    def test_an_outsider_cannot_approve(self, pg_conn, headless):
        agent = _agent(pg_conn, "1d")
        _pause(pg_conn, agent)
        [request] = _open_tool_requests(pg_conn)
        outcome, _ = _answer(pg_conn, request["id"], "u-stranger")
        # A person who may not read it gets not_found, so the request's existence stays hidden.
        assert outcome.error == service.NOT_FOUND
        assert headless.calls == []
        assert _open_tool_requests(pg_conn)  # still open, still waiting

    def test_two_approvals_in_sequence_release_the_call_at_most_once(self, pg_conn, headless):
        # A repeated click (the same admin twice) loses the second time, mirroring the atomic
        # claim the concurrent race in test_answer_side proves under real threads.
        agent = _agent(pg_conn, "1d")
        _pause(pg_conn, agent)
        [request] = _open_tool_requests(pg_conn)
        first, _ = _answer(pg_conn, request["id"], ADMIN)
        second, _ = _answer(pg_conn, request["id"], ADMIN)
        assert first.error is None and second.error == service.ALREADY_ANSWERED
        assert len(headless.calls) == 1
        status = PersonRequestsRepository(pg_conn).get(str(request["id"]))["status"]
        assert status == "answered"


class TestReconnectDoesNotReplay:
    def test_a_resume_redelivered_after_settling_runs_nothing_twice(self, pg_conn, headless):
        agent = _agent(pg_conn, "1d")
        _pause(pg_conn, agent)
        [request] = _open_tool_requests(pg_conn)
        outcome, _ = _answer(pg_conn, request["id"], ADMIN)
        assert outcome.error is None
        assert len(headless.calls) == 1
        # A broker redelivery / reconnect re-runs the resume task with the same settled request id.
        with routed(pg_conn):
            again = tool_resume.resume_tool_run(str(request["id"]))
        assert again == {"resumed": False, "reason": "already_resumed"}
        assert len(headless.calls) == 1
        # The pause row is gone, so there is nothing left to revive.
        assert _pauses(pg_conn) == []
