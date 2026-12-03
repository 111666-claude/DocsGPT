"""The validity window of a tool call that waits for approval in a chat.

A write action a model proposes can pause for someone's approval while the
person is away from the chat — the saved turn is read again days later, when
the tool's configuration and the outside world have moved on. Each call that
waits for an approval therefore carries its own window, stamped once when the
turn pauses (:func:`stamp_approval_window`) and checked again at the moment an
approval resumes the turn (:func:`approval_expired`): an approval at or past
the deadline is refused with a sentence the person and the model can read,
however the approval arrived (a live click, a reconnect, a replayed request).

A call saved before windows existed has no deadline; it is left to the storage
row's own housekeeping TTL and the live tool/permission recheck, while a row
whose deadline is present but corrupted is refused — the age of that call can
no longer be established.

The window's length is a deployment setting
(``TOOL_APPROVAL_TTL_SECONDS``), bounded to a maximum so a misconfiguration
can never leave a write waiting without end. The storage row of a paused turn
has its own, shorter housekeeping TTL: that bounds the table, this bounds how
long a stale approval may still act on the world.

Only calls that wait for a person's approval carry a window. A client-side
call and an ``ask_user`` question wait on the same person's client, not on a
decision that can age, so they are left alone.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, List, Mapping, Optional

logger = logging.getLogger(__name__)

#: How long an approval waits by default, when the setting is unset or unusable.
DEFAULT_APPROVAL_TTL_SECONDS = 30 * 60

#: The longest an approval may wait, whatever the setting says.
MAX_APPROVAL_TTL_SECONDS = 30 * 24 * 3600

#: The pause type a window governs; every other waiting call is left alone.
AWAITING_APPROVAL = "awaiting_approval"

#: What the model and the chat read for an approved call whose window has closed.
APPROVAL_EXPIRED_REASON = (
    "Not run: the approval window for this action closed before it was approved, so the call was refused."
)


def ttl_seconds(value: Optional[int]) -> int:
    """The approval window in seconds: an explicit usable value, else the setting, else the default.

    A non-positive value is unusable and falls back to the setting (or the
    default); a value past :data:`MAX_APPROVAL_TTL_SECONDS` is capped, so a
    misconfiguration can never grant an unbounded window.

    Args:
        value: A proposed TTL in seconds, or None to read the setting.

    Returns:
        A positive number of seconds, at most :data:`MAX_APPROVAL_TTL_SECONDS`.
    """
    if value is None or value <= 0:
        try:
            from docsgpt.core.settings import settings

            value = settings.TOOL_APPROVAL_TTL_SECONDS
        except Exception:  # pragma: no cover - settings always expose the field
            logger.exception("reading TOOL_APPROVAL_TTL_SECONDS failed; using the default approval window")
            value = DEFAULT_APPROVAL_TTL_SECONDS
    if value is None or value <= 0:
        value = DEFAULT_APPROVAL_TTL_SECONDS
    return min(int(value), MAX_APPROVAL_TTL_SECONDS)


def stamp_approval_window(
    pending_tool_calls: List[Mapping[str, Any]],
    *,
    now: Optional[datetime] = None,
    ttl_seconds_value: Optional[int] = None,
) -> List[Mapping[str, Any]]:
    """Give every approval call in a pausing turn its created-at and deadline.

    The window is stamped once, at the pause: a later resume reads the saved
    deadline rather than opening a fresh one, so reconnecting or replaying a
    resume can never extend or revive an expired call. A call that already
    carries a window keeps it (a turn paused again keeps the first pause's
    clock), and non-approval calls are returned untouched.

    Args:
        pending_tool_calls: The calls the turn is about to save as waiting.
        now: The pause time (tests); the current UTC time otherwise.
        ttl_seconds_value: The window length in seconds (tests); the setting otherwise.

    Returns:
        The same list, with ``approval_created_at`` and ``approval_expires_at``
        (ISO strings) on each ``awaiting_approval`` call that had neither.
    """
    moment = now or datetime.now(timezone.utc)
    window = ttl_seconds(ttl_seconds_value)
    deadline = (moment + timedelta(seconds=window)).isoformat()
    created = moment.isoformat()
    for call in pending_tool_calls:
        if not isinstance(call, Mapping) or call.get("pause_type") != AWAITING_APPROVAL:
            continue
        if call.get("approval_expires_at"):
            continue
        call["approval_created_at"] = created
        call["approval_expires_at"] = deadline
    return pending_tool_calls


def approval_expired(call: Mapping[str, Any], *, now: Optional[datetime] = None) -> bool:
    """Whether an approval call's window has closed by ``now``.

    Only an approval call is governed: a client-side call or a question has no
    window and never counts as expired here. A call saved before windows
    existed carries no deadline: it is not governed by a window — the storage
    row that holds it still expires on its own housekeeping TTL, and the live
    tool/permission recheck still runs — so it reads as not expired. A deadline
    that is present but unreadable is a corrupted row: the safe side is to
    refuse the approval rather than run a call whose age cannot be established.

    Args:
        call: A pending call as the pause saved it.
        now: The moment the approval is being applied (tests); now otherwise.

    Returns:
        True when the call must be refused instead of run.
    """
    if not isinstance(call, Mapping) or call.get("pause_type") != AWAITING_APPROVAL:
        return False
    raw = call.get("approval_expires_at")
    if raw is None:
        # Saved before windows existed: the row's own TTL bounds it, not this check.
        return False
    if not isinstance(raw, str):
        return True
    moment = now or datetime.now(timezone.utc)
    try:
        deadline = datetime.fromisoformat(raw)
    except ValueError:
        return True
    if deadline.tzinfo is None:
        deadline = deadline.replace(tzinfo=timezone.utc)
    return deadline <= moment
