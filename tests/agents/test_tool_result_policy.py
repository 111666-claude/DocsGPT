"""Per-action result policy through the executor and the LLM handler.

The pure bounding rules live in ``test_tool_result_budget.py``; this file
pins the plumbing: a stored action's settings are read off either tool
shape, the executor records them on the call, the handler applies them, and
the storage helpers keep them across a re-discovery or an action edit.
"""

from unittest.mock import Mock

import pytest

from docsgpt.agents.tool_executor import ToolExecutor
from docsgpt.agents.tool_pins import carry_pins, merge_submitted_actions
from docsgpt.agents.tool_result_budget import TRUNCATION_KEY, validate_result_settings
from docsgpt.llm.handlers.base import (
    LLMHandler,
    LLMResponse,
    ToolCall,
    _bound_tool_response_for_llm,
    _result_policy_for_call,
)
from docsgpt.utils import num_tokens_from_string


def records(count=10):
    return [
        {
            "id": index,
            "name": f"record-{index}",
            "status": "active",
            "owner": f"owner{index}@example.com",
        }
        for index in range(count)
    ]


class Handler(LLMHandler):
    def parse_response(self, response):
        return LLMResponse(content="", tool_calls=[], finish_reason="stop", raw_response=None)

    def create_tool_message(self, tool_call, result):
        return {
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": result if isinstance(result, str) else str(result),
        }

    def _iterate_stream(self, response):
        yield from response


def executor():
    return ToolExecutor(user="alice")


@pytest.mark.unit
class TestPolicyResolution:
    def test_column_action_settings_are_read(self):
        tool = {
            "name": "mcp_tool",
            "actions": [{"name": "list_rows", "result_max_tokens": 500, "result_fields": ["id"]}],
        }
        assert executor()._action_result_policy(tool, "list_rows") == {
            "max_tokens": 500,
            "fields": ["id"],
        }

    def test_api_tool_settings_are_read_from_config(self):
        tool = {
            "name": "api_tool",
            "config": {"actions": {"list_rows": {"result_max_tokens": 300}}},
        }
        assert executor()._action_result_policy(tool, "list_rows") == {
            "max_tokens": 300,
            "fields": [],
        }

    def test_unconfigured_action_yields_none(self):
        tool = {"name": "mcp_tool", "actions": [{"name": "list_rows"}]}
        assert executor()._action_result_policy(tool, "list_rows") is None

    def test_name_resolution_uses_the_prepared_mapping(self):
        ex = executor()
        tool = {
            "name": "mcp_tool",
            "actions": [{"name": "list_rows", "result_fields": ["id"]}],
        }
        ex._actions_by_llm_name["list_rows"] = (tool, "list_rows")
        assert ex.result_policy_for_name("list_rows") == {
            "max_tokens": None,
            "fields": ["id"],
        }
        assert ex.result_policy_for_name("unknown") is None


@pytest.mark.unit
class TestHandlerAppliesPolicy:
    def test_action_budget_lowers_the_global_cap(self, monkeypatch):
        monkeypatch.setattr(
            "docsgpt.core.settings.settings.TOOL_RESULT_MAX_TOKENS", 20_000, raising=False
        )
        payload = {"data": records()}
        bounded = _bound_tool_response_for_llm(payload, {"max_tokens": 160, "fields": []})
        assert num_tokens_from_string(str(bounded)) <= 160
        assert bounded["data"]

    def test_action_fields_apply_even_without_a_cap(self):
        payload = {"data": records()}
        bounded = _bound_tool_response_for_llm(payload, {"max_tokens": None, "fields": ["id"]})
        assert bounded["data"] and all(set(row) == {"id"} for row in bounded["data"])

    def test_no_policy_keeps_the_global_behaviour(self, monkeypatch):
        monkeypatch.setattr(
            "docsgpt.core.settings.settings.TOOL_RESULT_MAX_TOKENS", 20_000, raising=False
        )
        payload = {"data": records()}
        assert _bound_tool_response_for_llm(payload, None) is payload

    def test_resume_path_reads_policy_by_call_id(self):
        ex = executor()
        ex._result_policies["c1"] = {"max_tokens": 100, "fields": ["id"]}
        agent = Mock()
        agent.tool_executor = ex
        policy = _result_policy_for_call(agent, ToolCall(id="c1", name="rows", arguments={}))
        assert policy == {"max_tokens": 100, "fields": ["id"]}

    def test_resume_path_matches_by_name_without_an_entry(self):
        ex = executor()
        ex.result_policy_for_name = Mock(return_value={"max_tokens": None, "fields": ["id"]})
        agent = Mock()
        agent.tool_executor = ex
        policy = _result_policy_for_call(agent, ToolCall(id="new", name="rows", arguments={}))
        assert policy == {"max_tokens": None, "fields": ["id"]}
        ex.result_policy_for_name.assert_called_once_with("rows")


@pytest.mark.unit
class TestStorageKeepsSettings:
    def test_submitted_action_settings_are_merged_and_validated(self):
        stored = [{"name": "list_rows", "active": True, "parameters": {"properties": {}}}]
        merged = merge_submitted_actions(
            stored,
            [{"name": "list_rows", "result_max_tokens": 400, "result_fields": ["id", "name"]}],
            may_change_pins=False,
        )
        assert merged[0]["result_max_tokens"] == 400
        assert merged[0]["result_fields"] == ["id", "name"]

    @pytest.mark.parametrize(
        "entry",
        [
            {"result_max_tokens": -1},
            {"result_max_tokens": "lots"},
            {"result_fields": []},
            {"result_fields": "id"},
            {"result_fields": ["id", "id"]},
        ],
    )
    def test_invalid_submitted_settings_are_refused(self, entry):
        stored = [{"name": "list_rows", "active": True, "parameters": {"properties": {}}}]
        with pytest.raises(ValueError):
            merge_submitted_actions(stored, [{"name": "list_rows", **entry}], may_change_pins=False)

    def test_zero_budget_is_allowed_and_means_inherit(self):
        from docsgpt.agents.tool_result_budget import result_policy

        validate_result_settings({"result_max_tokens": 0})
        assert result_policy({"result_max_tokens": 0}).max_tokens is None

    def test_carry_pins_keeps_result_settings_on_rediscovery(self):
        previous = {
            "name": "list_rows",
            "result_max_tokens": 250,
            "result_fields": ["id"],
            "parameters": {"properties": {}},
        }
        fresh = {"name": "list_rows", "parameters": {"properties": {}}}
        carried = carry_pins(previous, fresh)
        assert carried["result_max_tokens"] == 250
        assert carried["result_fields"] == ["id"]

    def test_default_permissions_keep_result_settings(self):
        from docsgpt.connectors.permissions import apply_default_permissions

        stamped = apply_default_permissions(
            "mcp_tool",
            [{"name": "list_rows"}],
            previous=[{"name": "list_rows", "result_max_tokens": 120}],
        )
        assert stamped[0]["result_max_tokens"] == 120


@pytest.mark.unit
class TestPortabilityKeepsSettings:
    def test_export_carries_result_settings_as_an_override(self):
        from docsgpt.api.user.agents.portability import _export_action_overrides

        overrides = _export_action_overrides(
            [{"name": "list_rows", "active": True, "result_max_tokens": 400, "result_fields": ["id"]}]
        )
        assert overrides == [
            {"name": "list_rows", "result_max_tokens": 400, "result_fields": ["id"]}
        ]

    def test_import_applies_result_settings(self):
        from docsgpt.api.user.agents.portability import _apply_action_overrides

        warnings = []
        actions = _apply_action_overrides(
            [{"name": "list_rows"}],
            [{"name": "list_rows", "result_max_tokens": 400, "result_fields": ["id"]}],
            "mcp_tool",
            warnings,
        )
        assert actions[0]["result_max_tokens"] == 400
        assert actions[0]["result_fields"] == ["id"]
        assert warnings == []

    def test_import_drops_an_invalid_budget_with_a_warning(self):
        from docsgpt.api.user.agents.portability import _apply_action_overrides

        warnings = []
        actions = _apply_action_overrides(
            [{"name": "list_rows"}],
            [{"name": "list_rows", "result_max_tokens": -5}],
            "mcp_tool",
            warnings,
        )
        assert "result_max_tokens" not in actions[0]
        assert any("result_max_tokens" in w for w in warnings)


@pytest.mark.unit
class TestHandlerLoopUsesTheExecutorPolicy:
    def test_handle_tool_calls_bounds_with_the_action_budget(self):
        handler = Handler()
        payload = {"data": records()}
        ex = executor()
        agent = Mock()
        agent._check_context_limit = Mock(return_value=False)
        agent.tool_executor = ex
        ex.check_pause = Mock(return_value=None)

        def fake_executor(tools_dict, call):
            # The executor records the policy for the call before returning.
            ex._result_policies["call_1"] = {"max_tokens": 140, "fields": []}
            yield {"type": "tool_call", "data": {}}
            return payload, "call_1"

        agent._execute_tool_action = Mock(side_effect=fake_executor)

        gen = handler.handle_tool_calls(
            agent, [ToolCall(id="call_1", name="rows", arguments="{}", index=0)], {}, []
        )
        while True:
            try:
                next(gen)
            except StopIteration as e:
                messages, _pending = e.value
                break

        tool_messages = [m for m in messages if m.get("role") == "tool"]
        assert len(tool_messages) == 1
        content = tool_messages[0]["content"]
        assert TRUNCATION_KEY in content
        assert num_tokens_from_string(content) <= 140
