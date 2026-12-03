"""Custom request headers for an MCP server: validation, sealing and masking.

A server such as one behind an ``X-Workspace-Key`` gate authenticates with a
header the connection form does not model. Those values are secrets, so they
are never stored or returned in clear text:

* :func:`validate_header_entries` applies the wire rules (RFC 9110 token names,
  no control characters in values) and the rules that protect the auth the form
  already configures (``Authorization`` and the transport/framing headers are
  reserved, and an api-key auth's own header can't be set twice).
* :func:`seal_custom_headers` moves every value into an owner-bound v2
  envelope and leaves only the names in the stored config.
* :func:`mask_stored_headers` is the shape the API returns: names plus
  ``has_value``, never values.
* :func:`decrypt_custom_headers` opens the envelope again, only when a request
  is about to be sent.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from docsgpt.security.encryption import decrypt_json, encrypt_json

# At most this many custom headers per server: enough for real gates, small
# enough that a row can't smuggle an oversized header block.
HEADER_LIMIT = 20

# RFC 9110 tchar: the only characters a field name may be made of.
_TOKEN_CHARS = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")

# A value is field-content without any control character: visible / obs-text
# characters and spaces only. Tabs are refused too, along with newlines, CR and
# NUL, so a value can never inject another header or split the request.
_VALUE_CHARS = re.compile(r"^[\x20-\x7e\x80-\xff]+$")

# Headers the HTTP machinery and the configured auth own. All compared
# case-insensitively. ``Authorization`` / ``Proxy-Authorization`` protect every
# OAuth and bearer/basic/api-key sign-in; the rest are the hop-by-hop and
# framing headers a client must not set by hand.
_RESERVED_HEADER_NAMES = frozenset((
    "authorization",
    "proxy-authorization",
    "host",
    "content-type",
    "content-length",
    "transfer-encoding",
    "connection",
    "keep-alive",
    "te",
    "trailer",
    "upgrade",
))

CONFIG_CUSTOM_HEADERS = "custom_headers"
CONFIG_ENCRYPTED_HEADERS = "encrypted_headers"


class InvalidHeader(ValueError):
    """A custom header entry breaks a wire rule or names a reserved header."""


def _as_entry(entry: Any) -> tuple[str, str, bool]:
    """Validate one raw entry's shape and return its ``(name, value, has_value)``."""
    if not isinstance(entry, dict):
        raise InvalidHeader("Each custom header must be an object with a name")
    name = entry.get("name")
    if not isinstance(name, str):
        raise InvalidHeader("A custom header name must be text")
    value = entry.get("value", "")
    if value is None:
        value = ""
    if not isinstance(value, str):
        raise InvalidHeader("A custom header value must be text")
    has_value = bool(entry.get("has_value"))
    return name, value, has_value


def validate_header_entries(
    entries: Any,
    *,
    auth_type: Optional[str] = None,
    api_key_header: Optional[str] = None,
) -> list[tuple[str, str]]:
    """Validate the custom header entries a client sent.

    Args:
        entries: A list of ``{"name", "value", "has_value"?}`` objects.
        auth_type: The server's configured auth type. With ``api_key``, the
            header that carries the key is reserved so it can't be set twice.
        api_key_header: The api-key auth's header name (default ``X-API-Key``).

    Returns:
        The accepted ``(name, value)`` pairs, trimmed and in the client's order.

    Raises:
        InvalidHeader: An entry is malformed, a name is not an RFC token, a
            value contains a control character, a reserved header is named, or
            the limit / duplicate rules are broken.
    """
    if not isinstance(entries, list):
        raise InvalidHeader("Custom headers must be a list of name/value entries")
    if len(entries) > HEADER_LIMIT:
        raise InvalidHeader(f"An MCP server accepts at most {HEADER_LIMIT} custom headers")

    reserved = set(_RESERVED_HEADER_NAMES)
    if auth_type == "api_key":
        reserved.add((api_key_header or "X-API-Key").strip().lower())

    accepted: list[tuple[str, str]] = []
    seen: set[str] = set()
    for entry in entries:
        name, value, _has_value = _as_entry(entry)
        name = name.strip()
        if not name or not _TOKEN_CHARS.match(name):
            raise InvalidHeader(
                f"Invalid header name {name!r}: use letters, digits and - _ . only, no spaces or ':'"
            )
        lowered = name.lower()
        if lowered in reserved:
            raise InvalidHeader(
                f"The {name} header is reserved by the configured authentication or the HTTP transport"
            )
        if lowered in seen:
            raise InvalidHeader(f"Duplicate custom header name: {name}")
        seen.add(lowered)
        value = value.strip()
        if not value or not _VALUE_CHARS.match(value):
            raise InvalidHeader(
                f"The {name} header needs a value without line breaks or other control characters"
            )
        accepted.append((name, value))
    return accepted


def _stored_pairs(existing_config: Optional[dict], owner_id: str) -> dict[str, str]:
    """The sealed header values a stored config still holds, keyed by name."""
    if not isinstance(existing_config, dict):
        return {}
    blob = existing_config.get(CONFIG_ENCRYPTED_HEADERS)
    if not blob:
        return {}
    opened = decrypt_json(blob, owner_id)
    return {str(name): str(value) for name, value in opened.items() if isinstance(value, str)}


def seal_custom_headers(
    entries: list[dict],
    existing_config: Optional[dict],
    owner_id: str,
    *,
    origin_changed: bool = False,
    auth_type: Optional[str] = None,
    api_key_header: Optional[str] = None,
) -> dict:
    """Build the config fields that store custom headers, sealing every value.

    An entry whose ``value`` is blank but whose ``has_value`` is true keeps the
    stored secret (the form only ever shows a masked field); a blank value
    without the flag clears it. A server whose origin changed inherits nothing,
    so a secret can never follow a tool to another host or plain http.

    Args:
        entries: The entries the client sent.
        existing_config: The tool's stored config, or ``{}`` on create.
        owner_id: The owner the envelope is bound to.
        origin_changed: Whether the server URL's origin changed since the save.
        auth_type: The configured auth type (reserved-header check).
        api_key_header: The api-key auth's header name.

    Returns:
        ``{"custom_headers": [{"name"}], "encrypted_headers": blob}``; the blob
        is ``""`` when no value remains.

    Raises:
        InvalidHeader: An entry fails :func:`validate_header_entries`.
    """
    if not isinstance(entries, list):
        raise InvalidHeader("Custom headers must be a list of name/value entries")
    stored = {} if origin_changed else _stored_pairs(existing_config, owner_id)

    # Resolve every row the form sent to either a concrete value or nothing,
    # preserving the form's order. A blank masked field keeps its stored value;
    # a blank ordinary field clears it.
    requested: list[tuple[str, str]] = []
    for raw in entries:
        name, value, has_value = _as_entry(raw)
        name = name.strip()
        value = value.strip()
        if not value and has_value:
            kept = stored.get(name)
            if kept is not None:
                value = kept
        if value:
            requested.append((name, value))

    # One validation pass for the resolved rows: token names, no control
    # characters, no reserved or duplicated names.
    validated = validate_header_entries(
        [{"name": name, "value": value} for name, value in requested],
        auth_type=auth_type,
        api_key_header=api_key_header,
    )

    if not validated:
        return {CONFIG_CUSTOM_HEADERS: [], CONFIG_ENCRYPTED_HEADERS: ""}
    ordered = dict(validated)
    listed = [{"name": name} for name in ordered]
    blob = encrypt_json(ordered, owner_id)
    return {CONFIG_CUSTOM_HEADERS: listed, CONFIG_ENCRYPTED_HEADERS: blob}


def mask_stored_headers(config: Optional[dict]) -> list[dict]:
    """The custom-header shape safe to return to any client.

    Args:
        config: The stored tool config.

    Returns:
        ``[{"name", "has_value"}]`` for every listed header. The value is never
        included; ``has_value`` says whether a sealed secret backs the row.
    """
    if not isinstance(config, dict):
        return []
    masked: list[dict] = []
    sealed = bool(config.get(CONFIG_ENCRYPTED_HEADERS))
    for entry in config.get(CONFIG_CUSTOM_HEADERS) or []:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
            continue
        masked.append({"name": entry["name"], "has_value": sealed})
    return masked


def decrypt_custom_headers(blob: Optional[str], owner_id: str) -> dict[str, str]:
    """Decrypt a sealed custom-header envelope for an outbound request.

    Args:
        blob: The ``encrypted_headers`` envelope, or empty/None.
        owner_id: The owner the envelope is bound to.

    Returns:
        The header map, or ``{}`` when there is no envelope.

    Raises:
        CredentialDecryptionError: The envelope is malformed, belongs to another
            owner or was tampered with. Callers treat that as a configuration
            error rather than sending a request without the gate's header.
    """
    if not blob:
        return {}
    opened = decrypt_json(blob, owner_id)
    return {str(name): str(value) for name, value in opened.items() if isinstance(value, str)}
