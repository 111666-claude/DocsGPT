"""An approval that lands after the call's window closed is refused, not run.

The window is stamped when the turn pauses (``approval_window``) and read again
inside the resumed turn, ahead of the live tool/permission recheck: an expired
approval is refused with a sentence the model and the chat can read however it
arrived — a late click, a reconnect, a replayed resume. A live approval still
passes on to the existing recheck, which can refuse it because the tool was
switched off while the call waited.
"""

from datetime import datetime, timedelta, timezone
from unittest.mock import Mock, patch

import pytest

T0 = datetime(2026, 12, 4, 9, 0, tzinfo=timezone.utc)

AGENT = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"


def _pending(call_id="c1", *, expires_at=None, created_at=None):
    call = {
        "call_id": call_id,
        "name": "create_issue_0",
        "llm_name": "create_issue",
        "tool_name": "github",
        "tool_id": "0",
        "action_name": "create_issue",
        "arguments": {"title": "Bug"},
        "pause_type": "awaiting_approval",
    }
    if created_at is not None:
        call["approval_created_at"] = created_at.isoformat()
    if expires_at is not None:
        call["approval_expires_at"] = expires_at.isoformat()
    return call


def _agent():
    from docsgpt.agents.classic_agent import ClassicAgent

    llm = Mock()
    llm._supports_tools = True
    llm._supports_structured_output = Mock(return_value=False)
    llm.__class__.__name__ = "MockLLM"
    llm.gen_stream = Mock(side_effect=lambda *_a, **_k: iter(["Answer"]))
    llm.gen = Mock(side_effect=lambda *_a, **_k: iter(["Answer"]))
    handler = Mock()
    handler.process_message_flow = Mock(return_value=iter([]))
    handler.create_tool_message = Mock(
        side_effect=lambda call, content: {"role": "tool", "tool_call_id": call.id, "content": content}
    )
    executor = Mock()
    executor.tool_calls = []
    executor.approved_call_ids = set()
    executor.prepare_tools_for_llm = Mock(return_value=[])
    executor.get_truncated_tool_calls = Mock(return_value=[])

    def _execute(_tools, _call, _llm_class):
        yield {"type": "tool_call", "data": {"status": "completed"}}
        return "ran", _call.id

    executor.execute = Mock(side_effect=_execute)
    return ClassicAgent(
        endpoint="stream",
        llm_name="openai",
        model_id="gpt-4",
        api_key="test",
        agent_id=AGENT,
        decoded_token={"sub": "owner"},
        llm=llm,
        llm_handler=handler,
        tool_executor=executor,
    )


def _resume(agent, pending, actions, *, expired_ids):
    """Resume with a fake clock: only the call ids in ``expired_ids`` read as past their window."""
    messages = [{"role": "system", "content": "s"}]

    def _fake_expired(call, *, now=None):
        return str(call.get("call_id")) in set(expired_ids)

    with patch("docsgpt.agents.base.approval_expired", side_effect=_fake_expired), patch(
        "docsgpt.agents.base.record_tool_decision"
    ) as recorded, patch("docsgpt.agents.base.record_refused_call") as refused:
        # The journal write needs a database; unit tests assert the in-turn entry it returns.
        refused.side_effect = lambda _executor, pause_info, **kw: {
            "tool_name": pause_info.get("tool_name", "unknown"),
            "call_id": pause_info["call_id"],
            "action_name": pause_info.get("action_name"),
            "arguments": pause_info.get("arguments", {}),
            "result": kw.get("model_text"),
            "error": kw.get("reason"),
            "status": "error",
        }
        events = list(agent.gen_continuation(messages, {"0": {"name": "github"}}, pending, actions))
    tool_messages = [m for m in messages if m.get("role") == "tool"]
    return events, tool_messages, recorded


@pytest.mark.unit
class TestExpiredApprovalIsRefused:
    def test_an_approval_past_the_deadline_never_runs_the_tool(self):
        from docsgpt.agents.approval_window import APPROVAL_EXPIRED_REASON
        from docsgpt.agents.tool_decisions import APPROVED

        agent = _agent()
        pending = [_pending(expires_at=T0 + timedelta(hours=1), created_at=T0)]
        events, tool_messages, recorded = _resume(
            agent, pending, [{"call_id": "c1", "decision": "approved"}], expired_ids={"c1"}
        )

        agent.tool_executor.execute.assert_not_called()
        assert tool_messages and APPROVAL_EXPIRED_REASON in tool_messages[0]["content"]
        calls = [e["data"] for e in events if e.get("type") == "tool_call"]
        # A refused approval is kept as an errored, unexecuted call (the same
        # shape a tool revoked while waiting gets).
        assert calls and calls[0]["status"] == "error"
        assert calls[0]["error"] == APPROVAL_EXPIRED_REASON
        # Recorded as an approval that did not run (same shape as a tool revoked while waiting).
        decisions = [c.args[2] for c in recorded.call_args_list]
        assert any(d == APPROVED for d in decisions)
        not_run = [c.kwargs.get("not_run") for c in recorded.call_args_list]
        assert APPROVAL_EXPIRED_REASON in not_run

    def test_a_live_approval_runs_the_tool(self):
        agent = _agent()
        pending = [_pending(expires_at=T0 + timedelta(hours=1), created_at=T0)]
        with patch("docsgpt.agents.base.approved_call_refusal", return_value=None):
            _events, _messages, _recorded = _resume(
                agent, pending, [{"call_id": "c1", "decision": "approved"}], expired_ids=set()
            )
        agent.tool_executor.execute.assert_called_once()

    def test_expiry_is_checked_before_the_live_tool_recheck(self):
        # Both the window and the tool's current state would refuse the call;
        # the window wins, because it needs no database read.
        from docsgpt.agents.approval_recheck import TOOL_REMOVED

        agent = _agent()
        pending = [_pending(expires_at=T0 + timedelta(hours=1), created_at=T0)]
        with patch("docsgpt.agents.base.approved_call_refusal", return_value=TOOL_REMOVED) as recheck:
            _events, tool_messages, _recorded = _resume(
                agent, pending, [{"call_id": "c1", "decision": "approved"}], expired_ids={"c1"}
            )
        recheck.assert_not_called()
        from docsgpt.agents.approval_window import APPROVAL_EXPIRED_REASON

        assert APPROVAL_EXPIRED_REASON in tool_messages[0]["content"]

    def test_a_live_approval_still_fails_the_live_recheck_when_the_tool_was_revoked(self):
        from docsgpt.agents.approval_recheck import TOOL_SWITCHED_OFF

        agent = _agent()
        pending = [_pending(expires_at=T0 + timedelta(hours=1), created_at=T0)]
        with patch("docsgpt.agents.base.approved_call_refusal", return_value=TOOL_SWITCHED_OFF):
            _events, tool_messages, _recorded = _resume(
                agent, pending, [{"call_id": "c1", "decision": "approved"}], expired_ids=set()
            )
        agent.tool_executor.execute.assert_not_called()
        assert TOOL_SWITCHED_OFF in tool_messages[0]["content"]

    def test_a_denial_is_honoured_however_old_the_window(self):
        agent = _agent()
        pending = [_pending(expires_at=T0 + timedelta(hours=1), created_at=T0)]
        _events, tool_messages, recorded = _resume(
            agent, pending, [{"call_id": "c1", "decision": "denied", "comment": "no"}], expired_ids={"c1"}
        )
        agent.tool_executor.execute.assert_not_called()
        assert "denied" in tool_messages[0]["content"].lower()

    def test_two_calls_one_expired_one_live_are_decided_independently(self):
        # Two approvals in the same turn: the expired call is refused while
        # the live one still runs, so one stale window never blocks the turn.
        from docsgpt.agents.approval_window import APPROVAL_EXPIRED_REASON

        agent = _agent()
        pending = [
            _pending("c1", expires_at=T0 + timedelta(hours=1), created_at=T0),
            _pending("c2", expires_at=T0 + timedelta(days=2), created_at=T0),
        ]
        with patch("docsgpt.agents.base.approved_call_refusal", return_value=None):
            _events, tool_messages, _recorded = _resume(
                agent,
                pending,
                [
                    {"call_id": "c1", "decision": "approved"},
                    {"call_id": "c2", "decision": "approved"},
                ],
                expired_ids={"c1"},
            )
        executed = [c.args[1].id for c in agent.tool_executor.execute.call_args_list]
        assert executed == ["c2"]
        contents = " ".join(m["content"] for m in tool_messages)
        assert APPROVAL_EXPIRED_REASON in contents
