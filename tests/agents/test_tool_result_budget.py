"""Tests for per-action tool result budgets and field selection.

Covers ``docsgpt.agents.tool_result_budget.bound_tool_result_for_llm``: the
fixed ten-record fixture is checked for parseability, the cap, record order
and the note that tells the model what it has not seen.
"""

import json

import pytest

from docsgpt.agents.tool_result_budget import (
    TRUNCATION_KEY,
    bound_tool_result_for_llm,
    result_policy,
)
from docsgpt.utils import num_tokens_from_string


def make_records(count=10):
    """Ten API records with a narrow field of interest and padding content."""
    return [
        {
            "id": index,
            "name": f"record-{index}",
            "status": "active" if index % 2 == 0 else "paused",
            "owner": {"email": f"owner{index}@example.com", "team": "platform"},
            "description": ("lorem ipsum dolor sit amet " * 6).strip(),
        }
        for index in range(count)
    ]


def wrap(records):
    """The shape an API tool returns: a wrapper with a ``data`` list."""
    return {"status_code": 200, "message": "API call successful.", "data": records}


def as_json(value):
    return json.loads(json.dumps(value))


@pytest.mark.unit
class TestJsonResultBudget:
    def test_within_budget_passes_through(self):
        payload = wrap(make_records())
        assert bound_tool_result_for_llm(payload, max_tokens=100_000) is payload

    def test_over_budget_stays_parseable_and_capped(self):
        payload = wrap(make_records())
        bounded = bound_tool_result_for_llm(payload, max_tokens=220)
        text = json.dumps(bounded)
        assert json.loads(text) == bounded
        assert num_tokens_from_string(text) <= 220

    def test_kept_records_are_whole_and_in_order(self):
        records = make_records()
        bounded = bound_tool_result_for_llm(wrap(records), max_tokens=260)
        data = bounded["data"]
        assert data, "the budget leaves room for at least one record"
        assert [record["id"] for record in data] == list(range(len(data)))
        for kept, original in zip(data, records):
            # Whole records: no shortened strings unless the report says so.
            if record_not_shortened(bounded, kept):
                assert kept == original
        assert bounded["status_code"] == 200
        assert bounded["message"] == "API call successful."

    def test_reports_omitted_count_and_total(self):
        bounded = bound_tool_result_for_llm(wrap(make_records()), max_tokens=260)
        meta = bounded[TRUNCATION_KEY]
        assert meta["total_items"] == 10
        assert meta["shown_items"] == len(bounded["data"])
        assert meta["omitted_items"] == 10 - meta["shown_items"]
        assert meta["omitted_items"] > 0
        assert "10 records" in meta["note"]

    def test_bare_list_keeps_records_and_reports(self):
        bounded = bound_tool_result_for_llm(make_records(), max_tokens=260)
        assert [record["id"] for record in bounded["items"]] == list(
            range(len(bounded["items"]))
        )
        assert bounded[TRUNCATION_KEY]["total_items"] == 10

    def test_json_text_comes_back_as_json_text(self):
        text = json.dumps(wrap(make_records()))
        bounded = bound_tool_result_for_llm(text, max_tokens=260)
        assert isinstance(bounded, str)
        parsed = json.loads(bounded)
        assert parsed[TRUNCATION_KEY]["total_items"] == 10

    def test_long_strings_are_shortened_and_reported(self):
        records = [{"id": 1, "body": "word " * 400}, {"id": 2, "body": "word " * 400}]
        bounded = bound_tool_result_for_llm(records, max_tokens=500)
        meta = bounded[TRUNCATION_KEY]
        assert meta["shown_items"] == 2
        assert "shortened_strings" in meta
        assert meta["shortened_strings"]
        assert meta["shortened_strings"][0]["path"].startswith("items[")
        assert meta["shortened_strings"][0]["kept_chars"] < meta["shortened_strings"][0]["original_chars"]
        assert "shortened" in meta["note"]

    def test_tiny_budget_still_reports_nothing_was_shown(self):
        bounded = bound_tool_result_for_llm(wrap(make_records()), max_tokens=8)
        meta = bounded[TRUNCATION_KEY]
        assert meta["shown_items"] == 0
        assert meta["omitted_items"] == 10


def record_not_shortened(bounded, record):
    """Whether the report lists no shortened string under this record."""
    for change in bounded[TRUNCATION_KEY].get("shortened_strings") or []:
        if change["path"].startswith("data["):
            return False
    return True


@pytest.mark.unit
class TestFieldSelection:
    def test_fields_narrow_each_record(self):
        bounded = bound_tool_result_for_llm(
            wrap(make_records()), max_tokens=100_000, fields=["id", "name"]
        )
        assert set(bounded["data"][0]) == {"id", "name"}
        assert bounded["status_code"] == 200

    def test_fields_shape_bare_list(self):
        bounded = bound_tool_result_for_llm(
            make_records(), max_tokens=100_000, fields=["status"]
        )
        assert all(set(record) == {"status"} for record in bounded)

    def test_field_selection_is_not_pretend_evidence_for_others(self):
        bounded = bound_tool_result_for_llm(
            wrap(make_records()),
            max_tokens=100_000,
            fields=["id"],
        )
        assert "owner" not in json.dumps(bounded)
        assert "description" not in json.dumps(bounded)

    def test_fields_apply_before_the_budget_is_measured(self):
        records = make_records()
        whole = bound_tool_result_for_llm(wrap(records), max_tokens=100_000)
        narrowed = bound_tool_result_for_llm(
            wrap(records), max_tokens=100_000, fields=["id", "name"]
        )
        assert len(json.dumps(narrowed)) < len(json.dumps(whole))

    def test_fields_with_tight_budget_keep_more_records(self):
        records = make_records()
        without = bound_tool_result_for_llm(wrap(records), max_tokens=300)
        with_fields = bound_tool_result_for_llm(
            wrap(records), max_tokens=300, fields=["id", "name"]
        )
        assert len(with_fields["data"]) > len(without["data"])

    def test_report_names_the_fields_included(self):
        bounded = bound_tool_result_for_llm(
            wrap(make_records()), max_tokens=150, fields=["id", "name"]
        )
        meta = bounded[TRUNCATION_KEY]
        assert meta["fields_included"] == ["id", "name"]
        assert "id, name" in meta["note"]

    def test_single_record_under_a_wrapper_keeps_the_wrapper(self):
        payload = {"status_code": 200, "message": "ok", "data": {"id": 7, "secret": "x"}}
        bounded = bound_tool_result_for_llm(payload, max_tokens=100_000, fields=["id"])
        assert bounded["status_code"] == 200 and bounded["message"] == "ok"
        assert bounded["data"] == {"id": 7}

    def test_a_plain_object_is_itself_the_record(self):
        bounded = bound_tool_result_for_llm(
            {"id": 7, "secret": "x"}, max_tokens=100_000, fields=["id"]
        )
        assert bounded == {"id": 7}


@pytest.mark.unit
class TestTenRecordsSmallBudgetAndWhitelist:
    """The acceptance case: ten records, a small budget, a field whitelist."""

    def _bounded(self):
        return bound_tool_result_for_llm(
            wrap(make_records()), max_tokens=150, fields=["id", "name"]
        )

    def test_result_is_parseable(self):
        bounded = self._bounded()
        assert json.loads(json.dumps(bounded)) == bounded

    def test_stays_within_the_budget(self):
        bounded = self._bounded()
        assert num_tokens_from_string(json.dumps(bounded)) <= 150

    def test_records_keep_their_original_order(self):
        bounded = self._bounded()
        ids = [record["id"] for record in bounded["data"]]
        assert ids == list(range(len(ids)))

    def test_every_shown_record_has_only_whitelisted_fields(self):
        bounded = self._bounded()
        for record in bounded["data"]:
            assert set(record) <= {"id", "name"}

    def test_note_states_what_was_left_out(self):
        bounded = self._bounded()
        meta = bounded[TRUNCATION_KEY]
        assert meta["total_items"] == 10
        assert meta["omitted_items"] == 10 - len(bounded["data"])
        assert meta["omitted_items"] > 0
        assert meta["fields_included"] == ["id", "name"]
        assert f"{meta['omitted_items']} of 10 records" in meta["note"]
        assert "evidence you have seen" in meta["note"]


@pytest.mark.unit
class TestNonJsonFallback:
    def test_plain_text_is_bounded(self):
        big = "word " * 2000
        bounded = bound_tool_result_for_llm(big, max_tokens=50)
        assert "tool result truncated" in bounded
        assert len(bounded) < len(big)

    def test_plain_text_within_budget_is_unchanged(self):
        text = "short result"
        assert bound_tool_result_for_llm(text, max_tokens=50) is text

    def test_text_resembling_json_is_not_rewritten(self):
        text = "not json {broken " + "word " * 2000
        bounded = bound_tool_result_for_llm(text, max_tokens=50)
        assert "tool result truncated" in bounded

    def test_fields_do_not_fabricate_structure_in_text(self):
        bounded = bound_tool_result_for_llm("word " * 2000, max_tokens=50, fields=["id"])
        assert "_truncation" not in str(bounded)


@pytest.mark.unit
class TestResultPolicy:
    def test_missing_settings_inherit(self):
        assert result_policy({}) == result_policy({"name": "x"})
        assert result_policy(None).max_tokens is None
        assert result_policy({}).fields == ()

    def test_reads_a_configured_policy(self):
        policy = result_policy({"result_max_tokens": 500, "result_fields": [" id ", "name", "id"]})
        assert policy.max_tokens == 500
        assert policy.fields == ("id", "name")

    @pytest.mark.parametrize("value", [0, -5, None, True, "nope", 2.5])
    def test_invalid_budgets_inherit(self, value):
        assert result_policy({"result_max_tokens": value}).max_tokens is None

    def test_numeric_string_budget_is_read(self):
        assert result_policy({"result_max_tokens": "750"}).max_tokens == 750
