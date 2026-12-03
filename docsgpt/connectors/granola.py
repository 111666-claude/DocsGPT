"""Granola through its MCP server: what a sync reads, and reading meetings.

Granola's MCP server (``mcp.granola.ai``) is its own OAuth issuer, and the
tokens it grants are for that server. Knowledge sync therefore reads meetings
through the same MCP tools the agents use (``list_meetings``,
``get_meetings``), signed in with the Granola connection, so one sign-in
powers both and nobody registers an OAuth app. The server answers as the
signed-in user: a sync never names a workspace or user filter, so it can
only ever read what that user can read. Granola publishes no output schema
for these tools, so records are read defensively: a meeting's notes may be
under ``notes``, ``body`` or ``content``, and a list may page with
``next_cursor`` or a GraphQL-style ``pageInfo``.
"""

from __future__ import annotations

import json
import re
from typing import Any, AsyncIterator, Optional

from docsgpt.connectors import catalog

GRANOLA_CONNECTOR = "mcp:granola"
GRANOLA_MCP_URL = "https://mcp.granola.ai/mcp"
# Enough for a meeting history; a sync is a full read, so it stays bounded.
MAX_MEETINGS = 500
PAGE_SIZE = 50
_MAX_PAGES = 50
# Most meeting ids one ``get_meetings`` call asks for.
DETAILS_PER_CALL = 25

_TRUNCATED = re.compile(r"\(truncated\b", re.IGNORECASE)
_LIST_KEYS = ("meetings", "notes", "items", "results", "data")
_ID_KEYS = ("id", "meeting_id", "meetingId", "note_id", "noteId")
_URL_KEYS = ("url", "link", "web_url", "webUrl", "html_url")
_DATE_KEYS = ("date", "created_at", "createdAt", "started_at", "startedAt")
_UPDATED_KEYS = ("updated_at", "updatedAt", "modified_at", "modifiedAt")
_NOTES_KEYS = ("notes", "body", "content", "summary", "text")
_ATTENDEE_KEYS = ("attendees", "participants", "people")


class GranolaSyncError(ValueError):
    """Granola's MCP server cannot do what the sync needs (a tool is gone)."""


def mcp_url() -> str:
    """The Granola preset's MCP endpoint."""
    definition = catalog.get_definition(GRANOLA_CONNECTOR)
    return (definition.mcp_url if definition and definition.mcp_url else None) or GRANOLA_MCP_URL


# ---------------------------------------------------------------------------
# What a source syncs
# ---------------------------------------------------------------------------


def _truthy(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() not in ("", "0", "false", "no", "off")
    return bool(value)


def normalize_selection(items: Any) -> dict:
    """What a Granola source syncs, as it is stored in ``sources.remote_data``.

    Every meeting the connection's user can read is synced; there is nothing
    to pick. ``include_transcripts`` (off unless turned on) adds each
    meeting's transcript, which Granola gates on a paid plan.

    Args:
        items: The wizard's choice (or a stored ``remote_data``, possibly as
            JSON).

    Returns:
        ``{"include_transcripts": bool}``.
    """
    if isinstance(items, str):
        try:
            items = json.loads(items)
        except ValueError:
            items = {}
    items = items if isinstance(items, dict) else {}
    return {"include_transcripts": _truthy(items.get("include_transcripts"), False)}


def selection_name(selection: dict) -> str:
    """``Granola``: a source's default name."""
    return "Granola"


# ---------------------------------------------------------------------------
# Reading tool answers
# ---------------------------------------------------------------------------


def meetings_of(payload: Any) -> list[dict]:
    """The meeting records in a list tool's answer: ``{meetings: [...]}``, a bare list or one lone list."""
    if isinstance(payload, list):
        found = payload
    elif isinstance(payload, dict):
        found = next((payload[k] for k in _LIST_KEYS if isinstance(payload.get(k), list)), None)
        if found is None:
            lists = [value for value in payload.values() if isinstance(value, list)]
            found = lists[0] if len(lists) == 1 else []
    else:
        found = []
    return [item for item in found if isinstance(item, dict)]


def next_cursor(payload: Any) -> Optional[str]:
    """The cursor of the next page, or None on the last one."""
    if not isinstance(payload, dict):
        return None
    info = payload.get("pageInfo") if isinstance(payload.get("pageInfo"), dict) else payload
    if info.get("hasNextPage") is False:
        return None
    cursor = info.get("next_cursor") or info.get("nextCursor") or info.get("cursor") or info.get("endCursor")
    return str(cursor) if cursor else None


def unwrap(payload: Any, key: str) -> list[dict]:
    """The records of a get tool's answer: ``{key: [...]}``, one bare record or a bare list."""
    if isinstance(payload, dict) and isinstance(payload.get(key), list):
        return [item for item in payload[key] if isinstance(item, dict)]
    if isinstance(payload, dict) and isinstance(payload.get(key), dict):
        return [payload[key]]
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict) and any(payload.get(k) for k in _ID_KEYS):
        return [payload]
    return []


def _first(record: dict, keys: tuple[str, ...]) -> Any:
    return next((record[k] for k in keys if record.get(k) not in (None, "")), None)


def meeting_id(record: dict) -> str:
    """A meeting's stable id, which a re-sync keys the meeting's document on."""
    return str(_first(record, _ID_KEYS) or "").strip()


def meeting_url(record: dict) -> str:
    """The meeting's original Granola link, which answers cite; empty when Granola sent none."""
    return str(_first(record, _URL_KEYS) or "").strip()


def meeting_date(record: dict) -> str:
    """``2026-11-24``: the day the meeting happened (or was recorded)."""
    return str(_first(record, _DATE_KEYS) or "")[:10]


def meeting_updated(record: dict) -> str:
    return str(_first(record, _UPDATED_KEYS) or "")


def notes_of(record: dict) -> str:
    """The meeting's notes body, whichever key Granola sent it under."""
    value = _first(record, _NOTES_KEYS)
    return str(value).strip() if value is not None else ""


def name_of(value: Any) -> str:
    """A person's name or address, whether Granola sent a string or an object."""
    if isinstance(value, dict):
        value = value.get("name") or value.get("email") or value.get("displayName")
    return str(value).strip() if value not in (None, "") else ""


def attendees_of(record: dict) -> list[str]:
    """The meeting's attendee names, from a list of strings or objects."""
    value = _first(record, _ATTENDEE_KEYS)
    if isinstance(value, str):
        value = [part.strip() for part in value.split(",")]
    if not isinstance(value, list):
        return []
    return [name for name in (name_of(item) for item in value) if name]


def is_truncated(text: Any) -> bool:
    """Whether Granola clipped a body in a list (it marks it ``(truncated…)``)."""
    return isinstance(text, str) and bool(_TRUNCATED.search(text))


# ---------------------------------------------------------------------------
# Calling the tools
# ---------------------------------------------------------------------------


async def _schema(session: Any, tool: str) -> dict:
    schema = await session.input_schema(tool)
    if schema is None:
        raise GranolaSyncError(f"Granola's MCP server no longer offers {tool}")
    return schema


def argument(schema: dict, *names: str) -> Optional[str]:
    """The first of ``names`` the tool takes; the first name when the schema lists no properties."""
    properties = schema.get("properties") if isinstance(schema, dict) else None
    if not isinstance(properties, dict) or not properties:
        return names[0]
    return next((name for name in names if name in properties), None)


def _page_size(schema: dict, name: str) -> int:
    """The page size to ask for: ours, or the tool's own maximum when it publishes a smaller one."""
    spec = (schema.get("properties") or {}).get(name) if isinstance(schema, dict) else None
    maximum = spec.get("maximum") if isinstance(spec, dict) else None
    return min(PAGE_SIZE, int(maximum)) if isinstance(maximum, (int, float)) and maximum > 0 else PAGE_SIZE


async def paged(
    session: Any,
    tool: str,
    *,
    limit: Optional[int],
    extra: Optional[dict] = None,
) -> AsyncIterator[dict]:
    """Yield meeting records one page at a time.

    Args:
        session: The open MCP session.
        tool: The list tool, ``list_meetings``.
        limit: Most records to yield, or None when the caller decides when to stop.
        extra: Optional arguments, sent only when the tool takes them.

    Raises:
        GranolaSyncError: The tool is gone.
    """
    schema = await _schema(session, tool)
    arguments: dict = {}
    size_name = argument(schema, "limit", "page_size", "pageSize", "first")
    if size_name:
        arguments[size_name] = _page_size(schema, size_name)
    properties = schema.get("properties") if isinstance(schema, dict) else None
    for name, value in (extra or {}).items():
        if isinstance(properties, dict) and name in properties:
            arguments[name] = value
    cursor_name = argument(schema, "cursor", "after", "page_token", "pageToken")
    cursor: Optional[str] = None
    seen: set[str] = set()
    yielded = 0
    for _ in range(_MAX_PAGES):
        payload = await session.call(tool, {**arguments, **({cursor_name: cursor} if cursor else {})})
        for record in meetings_of(payload):
            yield record
            yielded += 1
            if limit is not None and yielded >= limit:
                return
        cursor = next_cursor(payload)
        if not cursor or not cursor_name or cursor in seen:
            return
        seen.add(cursor)
