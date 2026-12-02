"""Per-action budgets for the copy of a tool result handed to the model.

A tool action may carry two settings:

* ``result_max_tokens`` — the token budget for its result as the model sees
  it. Absent (or ``None``/``0``) inherits
  :data:`docsgpt.core.settings.agents.TOOL_RESULT_MAX_TOKENS`, the global cap.
* ``result_fields`` — an optional whitelist of fields. It is applied to each
  record of a structured result before the budget is measured, so the model
  is never shown (or told it has seen) fields the action did not select.

The bounding itself is structural for JSON: the output stays a parseable
document, records are kept whole and in their original order, and when the
budget forces records out (or a string has to be shortened) the result says
so explicitly. Only text that is not JSON falls back to the head/tail trim
that predates this module.

The journal and the persisted conversation keep the full result; this module
only shapes the copy that enters the LLM message array.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

#: Key under which a bounded JSON result reports what it left out. Chosen to
#: read as metadata rather than as a record of the tool's own data.
TRUNCATION_KEY = "_truncation"

#: Dict keys that commonly hold a tool's list of records. The first one whose
#: value is a list is the record list; the wrapper's other keys (an API
#: tool's ``status_code`` / ``message``) are preserved around it.
RECORD_KEYS = (
    "data",
    "results",
    "items",
    "records",
    "rows",
    "documents",
    "hits",
    "entries",
    "values",
    "events",
)

#: Tokens a shortened string keeps at minimum; below this a "shortened" string
#: is unreadable and the record is better reported as omitted.
MIN_STRING_TOKENS = 8

#: Tokens held back for the truncation metadata (the note, counts, and the
#: shortened-string list) while records are fitted into the budget.
METADATA_RESERVE_TOKENS = 220

#: How many shortened strings a report names. The count is always exact; the
#: list is capped because it is itself part of the payload the model reads.
MAX_REPORTED_STRINGS = 20


@dataclass(frozen=True)
class ResultPolicy:
    """What one action allows its LLM copy to look like.

    Attributes:
        max_tokens: The action's own cap, or ``None`` to inherit the global
            ``TOOL_RESULT_MAX_TOKENS``.
        fields: Fields to keep on each record; empty means "everything".
    """

    max_tokens: Optional[int] = None
    fields: Tuple[str, ...] = ()


def _clean_fields(value: Any) -> Tuple[str, ...]:
    """Validate a ``result_fields`` value into a tuple of names.

    Args:
        value: A list/tuple of field names, or anything else.

    Returns:
        The non-empty, stripped names in their original order (duplicates
        dropped); empty for a missing or malformed value.
    """
    if not isinstance(value, (list, tuple)):
        return ()
    seen: List[str] = []
    for item in value:
        if not isinstance(item, str):
            continue
        name = item.strip()
        if name and name not in seen:
            seen.append(name)
    return tuple(seen)


def _clean_max_tokens(value: Any) -> Optional[int]:
    """Validate a ``result_max_tokens`` value.

    Args:
        value: An integer, a numeric string, or None.

    Returns:
        A positive integer, or ``None`` for an unset / non-positive / invalid
        value (an action can only lower the global cap, never disable it).
    """
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, float) and not value.is_integer():
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def result_policy(action: Optional[Mapping]) -> ResultPolicy:
    """Read the per-action result settings off a stored action.

    Args:
        action: One stored action (a tool's ``actions[]`` entry or an
            ``api_tool``'s ``config["actions"][name]``).

    Returns:
        The action's policy; an empty policy when nothing is configured.
    """
    if not isinstance(action, Mapping):
        return ResultPolicy()
    return ResultPolicy(
        max_tokens=_clean_max_tokens(action.get("result_max_tokens")),
        fields=_clean_fields(action.get("result_fields")),
    )


def validate_result_settings(action: Any) -> None:
    """Check an action's result settings before they are stored.

    ``result_max_tokens`` is a non-negative integer (``0``/``None`` inherit
    the global cap); ``result_fields`` is a non-empty list of non-empty,
    unique field names. An empty whitelist is refused rather than stored,
    because at run time it would read as "keep every field".

    Args:
        action: One action from a request or a stored row.

    Raises:
        ValueError: A setting has the wrong type or value.
    """
    if not isinstance(action, Mapping):
        return
    if "result_max_tokens" in action:
        budget = action["result_max_tokens"]
        if budget is not None:
            if isinstance(budget, bool) or (isinstance(budget, float) and not budget.is_integer()):
                raise ValueError("result_max_tokens must be a non-negative integer")
            try:
                number = int(budget)
            except (TypeError, ValueError):
                raise ValueError("result_max_tokens must be a non-negative integer") from None
            if number < 0:
                raise ValueError("result_max_tokens must be a non-negative integer")
    if "result_fields" not in action or action["result_fields"] is None:
        return
    fields = action["result_fields"]
    if not isinstance(fields, (list, tuple)):
        raise ValueError("result_fields must be a list of field names")
    names = _clean_fields(fields)
    if not names:
        raise ValueError("result_fields must name at least one field")
    if len(names) != len(fields):
        raise ValueError("result_fields must hold non-empty, unique field names")


def _tokens(text: str) -> int:
    from docsgpt.utils import num_tokens_from_string

    return num_tokens_from_string(text)


def _json_text(value: Any) -> str:
    """Serialize ``value`` the way the tool message will be serialized.

    Args:
        value: A JSON-shaped value.

    Returns:
        The compact-ish JSON text (default separators, non-ASCII kept), or
        ``str(value)`` when the value cannot be JSON-encoded.
    """
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(value)


def _measure(value: Any) -> int:
    """Token count of ``value`` as it would be sent to the model."""
    return _tokens(_json_text(value))


def _parse_json_text(value: str) -> Optional[Any]:
    """Parse ``value`` as JSON when it plausibly is one.

    Only strings that start with ``{`` or ``[`` are attempted: plain prose
    that happens to contain braces should take the bounded text fallback.

    Args:
        value: The tool result string.

    Returns:
        The parsed document, or None when it is not JSON.
    """
    stripped = value.lstrip()
    if not stripped or stripped[:1] not in ("{", "["):
        return None
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return None


def _find_records(value: Any) -> Tuple[Optional[List[Any]], Optional[str]]:
    """Locate the list of records inside a JSON document.

    Args:
        value: A parsed JSON document.

    Returns:
        ``(records, wrapper_key)``: the list and the key that holds it
        (``None`` when ``value`` itself is the list), or ``(None, None)``
        when the document is a single object or scalar.
    """
    if isinstance(value, list):
        return value, None
    if isinstance(value, dict):
        for key in RECORD_KEYS:
            candidate = value.get(key)
            if isinstance(candidate, list):
                return candidate, key
    return None, None


def _select_record(record: Any, fields: Sequence[str]) -> Any:
    """Keep only ``fields`` on one record, preserving the record's key order."""
    if not isinstance(record, dict):
        return record
    wanted = set(fields)
    return {key: item for key, item in record.items() if key in wanted}


def _select_fields(value: Any, fields: Sequence[str]) -> Any:
    """Apply a field whitelist to the records of a JSON document.

    The document's shape is preserved: an API tool's wrapper keeps its
    ``status_code``/``message`` and only its record list is narrowed.

    Args:
        value: A parsed JSON document.
        fields: The field names to keep.

    Returns:
        A copy with every record narrowed to ``fields``.
    """
    if not fields:
        return value
    records, wrapper = _find_records(value)
    if records is not None:
        narrowed = [_select_record(record, fields) for record in records]
        if wrapper is None:
            return narrowed
        out = dict(value)
        out[wrapper] = narrowed
        return out
    if isinstance(value, dict):
        # A single-record API answer: narrow the record under its wrapper key
        # (``data``) so the wrapper's ``status_code``/``message`` survive. A
        # plain object with no wrapper key is itself the record.
        for key in RECORD_KEYS:
            if isinstance(value.get(key), dict):
                out = dict(value)
                out[key] = _select_record(value[key], fields)
                return out
        return _select_record(value, fields)
    return value


def _walk_strings(value: Any, path: str, leaves: List[Tuple[str, str]]) -> None:
    """Collect ``(path, text)`` for every string leaf, in document order."""
    if isinstance(value, str):
        leaves.append((path, value))
    elif isinstance(value, dict):
        for key, item in value.items():
            child = f"{path}.{key}" if path else str(key)
            _walk_strings(item, child, leaves)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _walk_strings(item, f"{path}[{index}]", leaves)


def _blank_strings(value: Any) -> Any:
    """A copy of ``value`` with every string leaf emptied, for costing keys."""
    if isinstance(value, str):
        return ""
    if isinstance(value, dict):
        return {key: _blank_strings(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_blank_strings(item) for item in value]
    return value


def _shorten_text(text: str, max_tokens: int) -> str:
    """Trim ``text`` to about ``max_tokens`` tokens, head-first with a marker."""
    tokens = _tokens(text)
    if tokens <= max_tokens:
        return text
    chars_per_token = len(text) / tokens if tokens else 4
    keep = max(1, int(max_tokens * chars_per_token * 0.85))
    return text[:keep] + "…"


def _shorten_strings(
    value: Any, per_string_tokens: int, path: str, changes: List[Dict[str, Any]]
) -> Any:
    """Rebuild ``value`` with every over-long string shortened.

    Args:
        value: A record (or any JSON value).
        per_string_tokens: The most tokens each string may keep.
        path: The record's path in the output, for the report.
        changes: Appended with one entry per shortened string.

    Returns:
        The rebuilt value.
    """
    if isinstance(value, str):
        shortened = _shorten_text(value, per_string_tokens)
        if shortened != value:
            changes.append(
                {
                    "path": path,
                    "original_chars": len(value),
                    "kept_chars": len(shortened),
                }
            )
        return shortened
    if isinstance(value, dict):
        return {
            key: _shorten_strings(item, per_string_tokens, f"{path}.{key}" if path else str(key), changes)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _shorten_strings(item, per_string_tokens, f"{path}[{index}]", changes)
            for index, item in enumerate(value)
        ]
    return value


def _shrink_record(
    record: Any, available_tokens: int, path: str
) -> Tuple[Optional[Any], List[Dict[str, Any]]]:
    """Try to make ``record`` fit ``available_tokens`` by shortening strings.

    The record itself stays whole: no field is dropped and no record is
    partially included, only over-long string values are trimmed (and
    reported).

    Args:
        record: One record from the result.
        available_tokens: Tokens the record may take.
        path: The record's path in the output.

    Returns:
        ``(record, changes)`` when it fits, else ``(None, [])``.
    """
    if available_tokens <= 0:
        return None, []
    leaves: List[Tuple[str, str]] = []
    _walk_strings(record, path, leaves)
    if not leaves:
        return None, []
    skeleton_tokens = _measure(_blank_strings(record))
    # Leave room for the comma/bracket the list adds and a little headroom so
    # the shortened record is not just under the edge on re-measure.
    remaining = available_tokens - skeleton_tokens - 2 - 6
    if remaining <= 0:
        return None, []
    per_string = max(MIN_STRING_TOKENS, remaining // len(leaves))
    changes: List[Dict[str, Any]] = []
    shrunk = _shorten_strings(record, per_string, path, changes)
    if not changes:
        return None, []
    if _measure(shrunk) > available_tokens:
        return None, []
    return shrunk, changes


def _record_cost(record: Any) -> int:
    """Tokens a record adds to a comma-separated JSON list.

    Measuring each record on its own undercounts the separators and brackets
    between them, which let a budgeted list come out a few tokens over its cap.
    The 2-token allowance per record covers the comma and bracket average.
    """
    return _measure(record) + 2


def _note(
    omitted: int,
    total: int,
    shown: int,
    max_tokens: int,
    fields: Sequence[str],
    shortened: int,
) -> str:
    """The sentence that tells the model exactly what it has not seen."""
    records = "record" if total == 1 else "records"
    shown_records = "record" if shown == 1 else "records"
    parts = [
        f"{omitted} of {total} {records} were omitted to fit this action's "
        f"{max_tokens:,}-token result budget; only the {shown} shown "
        f"{shown_records} are evidence you have seen."
    ]
    if fields:
        parts.append("Only these fields were included: " + ", ".join(fields) + ".")
    if shortened:
        parts.append(
            f"{shortened} string value{'s were' if shortened != 1 else ' was'} shortened; "
            "see shortened_strings."
        )
    parts.append("Do not assume anything about omitted records or shortened text.")
    return " ".join(parts)


def _metadata(
    *,
    omitted: int,
    total: int,
    shown: int,
    max_tokens: int,
    fields: Sequence[str],
    shortened: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """The ``_truncation`` block appended to a bounded JSON result."""
    meta: Dict[str, Any] = {
        "omitted_items": omitted,
        "shown_items": shown,
        "total_items": total,
        "budget_tokens": max_tokens,
        "note": _note(omitted, total, shown, max_tokens, fields, len(shortened)),
    }
    if fields:
        meta["fields_included"] = list(fields)
    if shortened:
        meta["shortened_strings"] = shortened[:MAX_REPORTED_STRINGS]
        if len(shortened) > MAX_REPORTED_STRINGS:
            meta["shortened_strings_total"] = len(shortened)
    return meta


def _assemble_list(
    records: List[Any],
    kept: List[Tuple[Any, List[Dict[str, Any]]]],
    wrapper: Optional[str],
    base: Any,
    metadata: Dict[str, Any],
) -> Any:
    """Build the output document around the kept records."""
    values = [record for record, _changes in kept]
    if wrapper is None:
        return {TRUNCATION_KEY: metadata, "items": values}
    out = dict(base)
    out[wrapper] = values
    out[TRUNCATION_KEY] = metadata
    return out


def _minimal_report(max_tokens: int, total: int, fields: Sequence[str]) -> Dict[str, Any]:
    """The smallest document that still reports what was omitted.

    Used only when even the standard note would exceed a very small budget;
    the model still learns that records exist and that it has seen none.

    Args:
        max_tokens: The action's budget.
        total: How many records the result held.
        fields: The field whitelist, if any.

    Returns:
        A one-key document carrying the reason and the count.
    """
    note = (
        f"Result omitted: {total} record{'s' if total != 1 else ''} did not fit "
        f"this action's {max_tokens:,}-token budget. None are shown."
    )
    doc: Dict[str, Any] = {
        TRUNCATION_KEY: {
            "omitted_items": total,
            "shown_items": 0,
            "total_items": total,
            "budget_tokens": max_tokens,
            "note": note,
        }
    }
    if fields:
        doc[TRUNCATION_KEY]["fields_included"] = list(fields)
    return doc


def _truncate_records(
    document: Any,
    records: List[Any],
    wrapper: Optional[str],
    max_tokens: int,
    fields: Sequence[str],
    path_prefix: str,
) -> Any:
    """Fit as many whole records as the budget allows and report the rest."""
    reserve = min(METADATA_RESERVE_TOKENS, max(24, max_tokens // 3))
    record_budget = max(max_tokens - reserve, 0)
    kept: List[Tuple[Any, List[Dict[str, Any]]]] = []
    used = 0

    for index, record in enumerate(records):
        path = f"{path_prefix}[{index}]"
        cost = _record_cost(record)
        if used + cost <= record_budget:
            kept.append((record, []))
            used += cost
            continue
        shrunk, changes = _shrink_record(record, record_budget - used, path)
        if shrunk is not None:
            kept.append((shrunk, changes))
            used += _record_cost(shrunk)
            continue
        # This record cannot be made to fit: it and every later one are
        # omitted, so order is preserved and no partial record is shown.
        break

    total = len(records)
    while True:
        omitted = total - len(kept)
        metadata = _metadata(
            omitted=omitted,
            total=total,
            shown=len(kept),
            max_tokens=max_tokens,
            fields=fields,
            shortened=[change for _record, changes in kept for change in changes],
        )
        output = _assemble_list(records, kept, wrapper, document, metadata)
        if _measure(output) <= max_tokens:
            return output
        if not kept:
            # The note alone is past the budget: fall back to its smallest form.
            return _minimal_report(max_tokens, total, fields)
        kept.pop()
    # Unreachable: the loop either returns or empties ``kept`` and returns.


def _truncate_single(
    document: Any, max_tokens: int, fields: Sequence[str]
) -> Any:
    """Bound a JSON document that does not hold a record list."""
    base = dict(document) if isinstance(document, dict) else {}
    reserve = min(METADATA_RESERVE_TOKENS, max(24, max_tokens // 3))
    available = max(max_tokens - reserve, 0)
    shrunk, changes = _shrink_record(document, available, "")
    if shrunk is not None:
        output = dict(shrunk) if isinstance(shrunk, dict) else shrunk
        if isinstance(output, dict):
            output[TRUNCATION_KEY] = _metadata(
                omitted=0,
                total=1,
                shown=1,
                max_tokens=max_tokens,
                fields=fields,
                shortened=changes,
            )
        return output
    metadata = _metadata(
        omitted=1,
        total=1,
        shown=0,
        max_tokens=max_tokens,
        fields=fields,
        shortened=[],
    )
    output = {**base, TRUNCATION_KEY: metadata}
    if _measure(output) <= max_tokens:
        return output
    return _minimal_report(max_tokens, 1, fields)


def _truncate_json(
    document: Any, max_tokens: int, fields: Sequence[str]
) -> Any:
    """Bound a parsed JSON document, keeping its structure parseable."""
    records, wrapper = _find_records(document)
    if records is not None:
        return _truncate_records(
            document,
            records,
            wrapper,
            max_tokens,
            fields,
            path_prefix=wrapper or "items",
        )
    return _truncate_single(document, max_tokens, fields)


def _bound_text(text: str, max_tokens: int) -> str:
    """The bounded fallback for a result that is not JSON.

    Args:
        text: The tool result as text.
        max_tokens: The cap it must fit.

    Returns:
        The text unchanged when it fits, else a head/tail trim with a marker
        naming the original token count.
    """
    tokens = _tokens(text)
    if tokens <= max_tokens:
        return text
    chars_per_token = len(text) / tokens if tokens > 0 else 4
    target_chars = int(max_tokens * chars_per_token * 0.95)
    keep = int(target_chars * 0.4)
    marker = (
        f"\n\n[... tool result truncated: {tokens:,} tokens exceeded the "
        f"{max_tokens:,}-token per-result limit ...]\n\n"
    )
    if keep <= 0:
        # ``text[-0:]`` would return the WHOLE string, not nothing.
        return marker.strip()
    return text[:keep] + marker + text[-keep:]


def bound_tool_result_for_llm(
    value: Any,
    *,
    max_tokens: int = 0,
    fields: Sequence[str] = (),
) -> Any:
    """Bound one tool result for the model, structurally when it is JSON.

    JSON results keep a valid shape: whole records in their original order,
    narrowed to ``fields`` when configured, and a ``_truncation`` block that
    states how many records were left out and which strings were shortened.
    Non-JSON results use a bounded head/tail trim.

    The input type is preserved: a JSON string returns JSON text, a dict or
    list returns the equivalent structure. A value that already fits (and has
    no field whitelist) is returned unchanged, identity included.

    Args:
        value: The tool result to hand to the model.
        max_tokens: The token cap; ``0`` or less disables the cap (field
            selection, if any, still applies).
        fields: Field names to keep on each record; empty keeps everything.

    Returns:
        The bounded result.
    """
    fields = _clean_fields(fields)
    parsed: Any = None
    was_text = False
    is_json = False
    if isinstance(value, str):
        parsed = _parse_json_text(value)
        was_text = True
        is_json = parsed is not None
    elif isinstance(value, (dict, list)):
        parsed = value
        is_json = True

    if not is_json:
        if max_tokens <= 0 or not isinstance(value, str):
            return value
        return _bound_text(value, max_tokens)

    selected = _select_fields(parsed, fields) if fields else parsed
    fits = max_tokens <= 0 or _measure(selected) <= max_tokens
    if fits:
        if not fields:
            return value
        return json.dumps(selected, ensure_ascii=False, default=str) if was_text else selected

    bounded = _truncate_json(selected, max_tokens, fields)
    if was_text:
        return json.dumps(bounded, ensure_ascii=False, default=str)
    return bounded
