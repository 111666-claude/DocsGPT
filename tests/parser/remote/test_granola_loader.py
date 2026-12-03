"""Granola meetings as Knowledge, read through Granola's MCP server (recorded answers).

The ``RECORDED_*`` payloads are two pages of ``list_meetings`` and one
``get_meetings`` answer as Granola's MCP server sends them; ``EDITED`` is the
same meeting after its owner edited it in Granola.
"""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest

from docsgpt.connectors import granola
from docsgpt.connectors.mcp import MCPToolError
from docsgpt.parser.remote.granola_loader import GranolaLoader

# Input schemas shaped like the ones Granola's MCP server publishes.
SCHEMAS = {
    "list_meetings": {"properties": {"limit": {"maximum": 50}, "cursor": {}}},
    "get_meetings": {"properties": {"meeting_ids": {}}},
    "get_meeting_transcript": {"properties": {"meeting_id": {}}},
}

# Recorded: page 1 of list_meetings. The first meeting's notes are clipped;
# the second is whole. Both carry their original Granola link.
RECORDED_PAGE_1 = {
    "meetings": [
        {
            "id": "mtg_01HW8KQ2",
            "title": "Weekly product sync",
            "date": "2026-11-24T15:00:00Z",
            "url": "https://app.granola.ai/notes/mtg_01HW8KQ2",
            "attendees": [{"name": "Amy"}, {"email": "ben@acme.com"}],
            "notes": "Launch checklist walked through. (truncated, use get_meetings to read the full notes)",
        },
        {
            "id": "mtg_02JX4RT9",
            "title": "Customer interview: Northwind",
            "date": "2026-11-25T10:00:00Z",
            "url": "https://app.granola.ai/notes/mtg_02JX4RT9",
            "attendees": ["sam@acme.com"],
            "notes": "Northwind wants audit logs before the pilot.",
        },
    ],
    "next_cursor": "cursor-page-2",
}

# Recorded: page 2 of list_meetings, the last one.
RECORDED_PAGE_2 = {
    "meetings": [
        {
            "id": "mtg_03KY7WM5",
            "title": "Roadmap review",
            "date": "2026-11-26T09:00:00Z",
            "url": "https://app.granola.ai/notes/mtg_03KY7WM5",
            "notes": "Q1 themes agreed; pricing experiment deferred.",
        },
    ],
    "next_cursor": None,
}

# Recorded: get_meetings answering the clipped meeting's full notes.
RECORDED_DETAILS = {
    "meetings": [
        {
            "id": "mtg_01HW8KQ2",
            "title": "Weekly product sync",
            "notes": "Launch checklist walked through. Every item now has an owner and a date.",
            "updated_at": "2026-11-24T16:05:00Z",
        },
    ],
}

# The Northwind meeting after its owner edited it in Granola: same id, new
# title and notes.
EDITED_MEETING = {
    "id": "mtg_02JX4RT9",
    "title": "Customer interview: Northwind (pilot)",
    "date": "2026-11-25T10:00:00Z",
    "url": "https://app.granola.ai/notes/mtg_02JX4RT9",
    "attendees": ["sam@acme.com"],
    "notes": "Northwind signed the pilot; audit logs due before onboarding.",
}


class FakeGranola:
    """Granola's MCP server, answering tool calls from handlers."""

    def __init__(self, handlers, schemas=None):
        self.handlers = handlers
        self.schemas = SCHEMAS if schemas is None else schemas
        self.calls: list[tuple[str, dict]] = []

    async def input_schema(self, name):
        return self.schemas.get(name)

    async def call(self, name, arguments):
        self.calls.append((name, dict(arguments)))
        return self.handlers[name](arguments)

    def called(self, name):
        return [args for tool, args in self.calls if tool == name]


def _recorded_session(page_2=None, details=None):
    """The recorded two pages, and the recorded detail answer for clipped notes."""
    pages = {None: RECORDED_PAGE_1, "cursor-page-2": page_2 if page_2 is not None else RECORDED_PAGE_2}
    return FakeGranola({
        "list_meetings": lambda args: pages[args.get("cursor")],
        "get_meetings": lambda args: details if details is not None else RECORDED_DETAILS,
    })


def _collect(session, **selection):
    selection = granola.normalize_selection(selection)
    return asyncio.run(GranolaLoader().collect(session, selection))


class TestRecordedSync:
    def test_two_pages_of_meetings_become_searchable_documents(self):
        session = _recorded_session()
        docs = _collect(session)
        assert [d.extra_info["granola_id"] for d in docs] == ["mtg_01HW8KQ2", "mtg_02JX4RT9", "mtg_03KY7WM5"]
        first, second = session.called("list_meetings")
        assert first == {"limit": 50}
        assert second == {"limit": 50, "cursor": "cursor-page-2"}
        sync = docs[0]
        # The text that gets embedded and searched: title, date, attendees, notes.
        assert sync.text.startswith("# Weekly product sync")
        for fragment in ("- Date: 2026-11-24", "- Attendees: Amy, ben@acme.com",
                         "Every item now has an owner and a date."):
            assert fragment in sync.text
        # The clipped notes were read in full, not kept truncated.
        assert "truncated" not in sync.text
        assert session.called("get_meetings") == [{"meeting_ids": ["mtg_01HW8KQ2"]}]

    def test_each_document_cites_the_meetings_granola_link(self):
        docs = _collect(_recorded_session())
        by_id = {d.extra_info["granola_id"]: d for d in docs}
        for meeting_id, url in (
            ("mtg_01HW8KQ2", "https://app.granola.ai/notes/mtg_01HW8KQ2"),
            ("mtg_02JX4RT9", "https://app.granola.ai/notes/mtg_02JX4RT9"),
            ("mtg_03KY7WM5", "https://app.granola.ai/notes/mtg_03KY7WM5"),
        ):
            doc = by_id[meeting_id]
            assert doc.extra_info["source"] == url
            assert f"- Link: {url}" in doc.text

    def test_a_meeting_listed_on_two_pages_is_synced_once(self):
        overlapping = {**RECORDED_PAGE_2, "meetings": [RECORDED_PAGE_1["meetings"][1], *RECORDED_PAGE_2["meetings"]]}
        docs = _collect(_recorded_session(page_2=overlapping))
        assert [d.extra_info["granola_id"] for d in docs] == ["mtg_01HW8KQ2", "mtg_02JX4RT9", "mtg_03KY7WM5"]

    def test_a_meeting_without_a_link_cites_nothing_but_still_syncs(self):
        page_2 = {"meetings": [{"id": "mtg_04ZZ", "title": "Ad hoc", "notes": "Quick chat."}]}
        docs = _collect(_recorded_session(page_2=page_2))
        ad_hoc = docs[-1]
        assert ad_hoc.extra_info["source"] == ""
        assert "- Link:" not in ad_hoc.text
        assert "Quick chat." in ad_hoc.text


class TestResync:
    """A re-sync updates an edited meeting's document instead of adding a copy."""

    def test_an_edited_meeting_keeps_its_file_and_is_the_only_change(self):
        from docsgpt.parser import incremental
        from docsgpt.worker import _content_files

        docs = _collect(_recorded_session())
        paths = {d.extra_info["file_path"] for d in docs}
        assert paths == {"Meetings/mtg_01HW8KQ2.md", "Meetings/mtg_02JX4RT9.md", "Meetings/mtg_03KY7WM5.md"}

        edited_page_1 = {**RECORDED_PAGE_1, "meetings": [RECORDED_PAGE_1["meetings"][0], EDITED_MEETING]}
        pages = {None: edited_page_1, "cursor-page-2": RECORDED_PAGE_2}
        session = FakeGranola({
            "list_meetings": lambda args: pages[args.get("cursor")],
            "get_meetings": lambda args: RECORDED_DETAILS,
        })
        again = _collect(session)

        # Same meetings, same files: nothing added, nothing duplicated.
        assert {d.extra_info["file_path"] for d in again} == paths
        edited = next(d for d in again if d.extra_info["granola_id"] == "mtg_02JX4RT9")
        assert edited.text.startswith("# Customer interview: Northwind (pilot)")
        assert "audit logs due before onboarding" in edited.text

        # Through the worker's incremental sync, only the edited meeting's
        # file is re-embedded; the rest of the index is left alone.
        def hashes(documents):
            files = _content_files([d.to_vector_format() for d in documents])
            return {path: group["sha256"] for path, group in files.items()}

        manifest = {path: {"sha256": digest} for path, digest in hashes(docs).items()}
        plan = incremental.plan_content_sync(manifest, hashes(again))
        assert plan.added == [] and plan.removed == []
        assert plan.changed == ["Meetings/mtg_02JX4RT9.md"]
        assert plan.unchanged == 2


class TestLimitsAndInterruptions:
    def test_stops_at_the_meeting_cap(self, monkeypatch):
        monkeypatch.setattr(granola, "MAX_MEETINGS", 2)
        session = _recorded_session()
        docs = _collect(session)
        assert [d.extra_info["granola_id"] for d in docs] == ["mtg_01HW8KQ2", "mtg_02JX4RT9"]
        # The cap hit on page 1: page 2 is never read.
        assert session.called("list_meetings") == [{"limit": 50}]

    def test_detail_calls_are_batched_by_the_per_call_limit(self, monkeypatch):
        monkeypatch.setattr(granola, "DETAILS_PER_CALL", 2)
        meetings = [{"id": f"mtg_{n}", "title": f"M{n}"} for n in range(5)]  # none carry notes
        session = FakeGranola({
            "list_meetings": lambda args: {"meetings": meetings},
            "get_meetings": lambda args: {"meetings": [
                {"id": meeting_id, "notes": f"Notes of {meeting_id}."} for meeting_id in args["meeting_ids"]
            ]},
        })
        docs = _collect(session)
        assert session.called("get_meetings") == [
            {"meeting_ids": ["mtg_0", "mtg_1"]},
            {"meeting_ids": ["mtg_2", "mtg_3"]},
            {"meeting_ids": ["mtg_4"]},
        ]
        assert all(f"Notes of {d.extra_info['granola_id']}." in d.text for d in docs)

    def test_page_size_follows_the_tools_own_maximum(self):
        schemas = {**SCHEMAS, "list_meetings": {"properties": {"limit": {"maximum": 25}, "cursor": {}}}}
        session = _recorded_session()
        session.schemas = schemas
        _collect(session)
        assert session.called("list_meetings")[0] == {"limit": 25}

    def test_a_repeated_cursor_ends_the_listing(self):
        page = {"meetings": [RECORDED_PAGE_2["meetings"][0]], "next_cursor": "same"}
        session = FakeGranola({
            "list_meetings": lambda args: page,
            "get_meetings": lambda args: {"meetings": []},
        })
        _collect(session)
        assert len(session.called("list_meetings")) == 2

    def test_a_page_that_cannot_be_read_fails_the_whole_sync(self):
        def interrupted(args):
            if args.get("cursor") == "cursor-page-2":
                raise MCPToolError("list_meetings: internal error")
            return RECORDED_PAGE_1

        session = FakeGranola({"list_meetings": interrupted})
        with pytest.raises(MCPToolError):
            _collect(session)

    def test_a_missing_list_tool_is_an_error(self):
        session = FakeGranola({}, schemas={})
        with pytest.raises(granola.GranolaSyncError, match="list_meetings"):
            _collect(session)


class TestDegradedReads:
    def test_a_missing_details_tool_keeps_the_listed_notes(self):
        schemas = {k: v for k, v in SCHEMAS.items() if k != "get_meetings"}
        session = _recorded_session()
        session.schemas = schemas
        docs = _collect(session)
        assert docs[0].extra_info["granola_id"] == "mtg_01HW8KQ2"
        assert "Launch checklist walked through." in docs[0].text
        assert session.called("get_meetings") == []

    def test_a_details_batch_that_fails_keeps_the_listed_notes(self):
        def refuse(args):
            raise MCPToolError("get_meetings: rate limited, try later")

        session = FakeGranola({
            "list_meetings": lambda args: RECORDED_PAGE_1 if args.get("cursor") is None else RECORDED_PAGE_2,
            "get_meetings": refuse,
        })
        docs = _collect(session)
        assert len(docs) == 3
        assert "Launch checklist walked through." in docs[0].text

    def test_transcripts_are_left_out_by_default(self):
        session = _recorded_session()
        session.handlers["get_meeting_transcript"] = lambda args: {"transcript": "Amy: hi."}
        _collect(session)
        assert session.called("get_meeting_transcript") == []

    def test_transcripts_come_along_when_wanted(self):
        session = _recorded_session()
        session.handlers["get_meeting_transcript"] = lambda args: (
            {"transcript": f"Transcript of {args['meeting_id']}."}
        )
        docs = _collect(session, include_transcripts=True)
        assert session.called("get_meeting_transcript") == [
            {"meeting_id": "mtg_01HW8KQ2"}, {"meeting_id": "mtg_02JX4RT9"}, {"meeting_id": "mtg_03KY7WM5"},
        ]
        assert "## Transcript\n\nTranscript of mtg_01HW8KQ2." in docs[0].text

    def test_a_transcript_granola_refuses_costs_only_that_transcript(self):
        session = _recorded_session()

        def refuse(args):
            raise MCPToolError("get_meeting_transcript: transcripts need a paid plan")

        session.handlers["get_meeting_transcript"] = refuse
        docs = _collect(session, include_transcripts=True)
        assert all("## Transcript" not in d.text for d in docs)
        assert "Every item now has an owner and a date." in docs[0].text

    def test_a_missing_transcript_tool_is_not_an_error(self):
        schemas = {k: v for k, v in SCHEMAS.items() if k != "get_meeting_transcript"}
        session = _recorded_session()
        session.schemas = schemas
        docs = _collect(session, include_transcripts=True)
        assert all("## Transcript" not in d.text for d in docs)


class TestSelection:
    def test_nothing_to_pick_syncs_everything_readable(self):
        assert granola.normalize_selection({}) == {"include_transcripts": False}
        assert granola.normalize_selection(None) == {"include_transcripts": False}

    def test_a_json_string_is_read(self):
        assert granola.normalize_selection('{"include_transcripts": true}') == {"include_transcripts": True}

    def test_transcripts_are_off_unless_turned_on(self):
        assert granola.normalize_selection({"include_transcripts": "yes"}) == {"include_transcripts": True}
        assert granola.normalize_selection({"include_transcripts": "off"}) == {"include_transcripts": False}

    def test_default_name(self):
        assert granola.selection_name(granola.normalize_selection({})) == "Granola"


class TestLoadData:
    def test_reads_with_the_sources_connection(self):
        connection = {"id": "c1", "user_id": "alice", "server_url": "https://mcp.granola.ai"}
        loader = GranolaLoader()
        with patch("docsgpt.parser.remote.granola_loader._connection", return_value=connection) as load, \
                patch("docsgpt.parser.remote.granola_loader.run_connection_session",
                      return_value=["doc"]) as run:
            result = loader.load_data({"connection_id": "c1"})
        assert result == ["doc"]
        load.assert_called_once_with("c1")
        assert run.call_args.args[:2] == (connection, "https://mcp.granola.ai/mcp")

    def test_needs_a_connection(self):
        with pytest.raises(ValueError):
            GranolaLoader().load_data({})

    def test_a_connection_that_is_gone_is_not_used(self):
        with patch("docsgpt.parser.remote.granola_loader._connection", return_value=None), \
                pytest.raises(ValueError):
            GranolaLoader().load_data({"connection_id": "gone"})
