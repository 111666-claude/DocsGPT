"""Load Granola meetings as Knowledge, through Granola's MCP server.

A Granola source syncs every meeting the connection's user can read (see
``docsgpt.connectors.granola.normalize_selection``). Each meeting becomes one
document: its title, date, attendees, notes body and original Granola link,
which answers cite. The document's ``file_path`` keys on the meeting's id,
not its title, so a re-sync updates the meeting's document in place — an
edited meeting never becomes a second file.

Each sync reads everything again (up to ``MAX_MEETINGS`` meetings, paged
``PAGE_SIZE`` at a time): the incremental sync then re-embeds only the
meetings whose content changed. A list page that cannot be read fails the
sync, which is retried whole later, rather than committing half the
meetings; a meeting whose details or transcript cannot be read keeps what
the list sent, so one unreadable meeting never stops the rest.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Optional

from docsgpt.connectors import granola
from docsgpt.connectors.mcp import MCPToolError, run_connection_session
from docsgpt.parser.remote.base import BaseRemote
from docsgpt.parser.schema.base import Document

logger = logging.getLogger(__name__)

_UNSAFE_PATH = re.compile(r"[\\/\x00-\x1f]+")


def _connection(connection_id: str) -> Optional[dict]:
    from docsgpt.storage.db.repositories.connector_sessions import ConnectorSessionsRepository
    from docsgpt.storage.db.session import db_readonly

    with db_readonly() as conn:
        return ConnectorSessionsRepository(conn).get(str(connection_id))


def _segment(value: str, fallback: str) -> str:
    """A file tree segment: no slashes or control characters, never empty."""
    cleaned = _UNSAFE_PATH.sub(" ", value or "").strip().strip(".")
    return cleaned[:120] or fallback


def _transcript_text(payload: Any) -> str:
    """The transcript of a ``get_meeting_transcript`` answer: a string, or under a ``transcript`` key."""
    value = payload.get("transcript") if isinstance(payload, dict) else payload
    if isinstance(value, dict):
        value = value.get("text") or value.get("content")
    if isinstance(value, list):
        value = "\n".join(str(seg.get("text") if isinstance(seg, dict) else seg) for seg in value)
    return str(value).strip() if isinstance(value, str) else ""


class GranolaLoader(BaseRemote):
    """Read a source's Granola meetings with its connection's sign-in."""

    def load_data(self, inputs: dict) -> list[Document]:
        """Read the meetings, signed in with ``inputs``' ``connection_id``.

        Args:
            inputs: The source's selection plus ``connection_id``, merged in
                by the worker from the source's connection.

        Raises:
            ValueError: No connection.
            docsgpt.connectors.service.ConnectionUnavailable: The connection
                needs reconnecting.
        """
        inputs = inputs if isinstance(inputs, dict) else {}
        connection_id = inputs.get("connection_id")
        connection = _connection(connection_id) if connection_id else None
        if connection is None:
            raise ValueError("A Granola source needs its Granola connection")
        selection = granola.normalize_selection(inputs)
        return run_connection_session(
            connection, granola.mcp_url(), lambda session: self.collect(session, selection),
        )

    async def collect(self, session: Any, selection: dict) -> list[Document]:
        """The documents for every meeting the connection can read, over an open MCP session."""
        meetings: dict[str, dict] = {}
        async for record in granola.paged(session, "list_meetings", limit=None):
            key = granola.meeting_id(record)
            if key:
                # A meeting listed twice (pages overlap) is synced once.
                meetings.setdefault(key, record)
                if len(meetings) >= granola.MAX_MEETINGS:
                    logger.info("Granola sync stopped at %d meetings", granola.MAX_MEETINGS)
                    break
        await self._fill_notes(session, meetings)
        transcripts = (
            await self._transcripts(session, list(meetings)) if selection["include_transcripts"] else {}
        )
        return [self._meeting_document(record, transcripts.get(key, "")) for key, record in meetings.items()]

    async def _fill_notes(self, session: Any, meetings: dict[str, dict]) -> None:
        """Read the full notes of every meeting the list clipped, in batches of ``DETAILS_PER_CALL``."""
        missing = [key for key, record in meetings.items() if granola.is_truncated(granola.notes_of(record))
                   or not granola.notes_of(record)]
        if not missing:
            return
        schema = await session.input_schema("get_meetings")
        if schema is None:
            logger.warning("Granola sync keeps the listed notes: get_meetings is gone")
            return
        ids_name = granola.argument(schema, "meeting_ids", "meetingIds", "ids", "id")
        if ids_name is None:
            logger.warning("Granola sync keeps the listed notes: get_meetings takes no meeting ids")
            return
        for start in range(0, len(missing), granola.DETAILS_PER_CALL):
            batch = missing[start:start + granola.DETAILS_PER_CALL]
            try:
                payload = await session.call("get_meetings", {ids_name: batch})
            except MCPToolError as exc:
                # A batch Granola will not read keeps its listed notes, not the whole sync.
                logger.warning("Granola sync keeps %d meetings as listed: %s", len(batch), exc)
                continue
            full = {granola.meeting_id(record): record for record in granola.unwrap(payload, "meetings")}
            for key in batch:
                record = full.get(key)
                if record:
                    meetings[key] = {**meetings[key], **{k: v for k, v in record.items() if v not in (None, "")}}

    async def _transcripts(self, session: Any, keys: list[str]) -> dict[str, str]:
        """``{meeting id: transcript}``; a meeting whose transcript cannot be read has none."""
        schema = await session.input_schema("get_meeting_transcript")
        if schema is None:
            logger.warning("Granola sync leaves out transcripts: get_meeting_transcript is gone")
            return {}
        id_name = granola.argument(schema, "meeting_id", "meetingId", "id")
        if id_name is None:
            logger.warning("Granola sync leaves out transcripts: get_meeting_transcript takes no meeting id")
            return {}
        transcripts: dict[str, str] = {}
        for key in keys:
            try:
                payload = await session.call("get_meeting_transcript", {id_name: key})
            except MCPToolError as exc:
                # Transcripts are a paid feature: a refused meeting loses its transcript, not its notes.
                logger.warning("Granola sync leaves out the transcript of %s: %s", key, exc)
                continue
            text = _transcript_text(payload)
            if text:
                transcripts[key] = text
        return transcripts

    def _meeting_document(self, record: dict, transcript: str) -> Document:
        meeting_id = granola.meeting_id(record)
        title = str(record.get("title") or "").strip() or "Untitled meeting"
        facts = [
            ("Date", granola.meeting_date(record)),
            ("Attendees", ", ".join(granola.attendees_of(record))),
            ("Link", granola.meeting_url(record)),
        ]
        lines = [f"# {title}", ""]
        lines += [f"- {label}: {value}" for label, value in facts if value]
        notes = granola.notes_of(record)
        if notes:
            lines += ["", notes]
        if transcript:
            lines += ["", "## Transcript", "", transcript]
        return Document(
            text="\n".join(lines).strip() + "\n",
            extra_info={
                "title": title,
                "source": granola.meeting_url(record),
                "file_path": f"Meetings/{_segment(meeting_id, 'meeting')}.md",
                "granola_id": meeting_id,
                "updated_at": granola.meeting_updated(record),
            },
        )
