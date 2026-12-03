"""Validation, encryption and masking of an MCP server's custom request headers.

Custom header values are secrets: they are sealed with the owner-bound v2
envelope before they reach the database, never returned in clear text, and
decrypted only when a test or a tool call is about to leave the process.
"""

from __future__ import annotations

import pytest

from docsgpt.security.encryption import CredentialDecryptionError, decrypt_json
from docsgpt.security.mcp_headers import (
    HEADER_LIMIT,
    InvalidHeader,
    decrypt_custom_headers,
    mask_stored_headers,
    seal_custom_headers,
    validate_header_entries,
)

OWNER = "user-headers"


def _entry(name: str, value: str = "", has_value: bool = False) -> dict:
    return {"name": name, "value": value, "has_value": has_value}


class TestHeaderValidation:
    def test_accepts_a_token_name_and_a_value(self):
        entries = validate_header_entries([_entry("X-Workspace-Key", "workspace-42")])
        assert entries == [("X-Workspace-Key", "workspace-42")]

    def test_strips_surrounding_whitespace(self):
        entries = validate_header_entries([_entry("  X-Team ", "  value  ")])
        assert entries == [("X-Team", "value")]

    @pytest.mark.parametrize("name", ["", "   ", "X Header", "X:Header", "héllo", "X@Header", "Header/1"])
    def test_rejects_an_illegal_name(self, name):
        with pytest.raises(InvalidHeader, match="name"):
            validate_header_entries([_entry(name, "v")])

    @pytest.mark.parametrize("name", [12, None, object()])
    def test_rejects_a_non_string_name(self, name):
        with pytest.raises(InvalidHeader):
            validate_header_entries([_entry(name, "v")])

    @pytest.mark.parametrize("value", ["line\nbreak", "carriage\rreturn", "tab\there", "nul\0here", "ctrl\x01"])
    def test_rejects_control_characters_in_values(self, value):
        with pytest.raises(InvalidHeader, match="newline|control"):
            validate_header_entries([_entry("X-Test", value)])

    def test_rejects_an_empty_value(self):
        with pytest.raises(InvalidHeader, match="value"):
            validate_header_entries([_entry("X-Test", "   ")])

    def test_rejects_a_non_string_value(self):
        with pytest.raises(InvalidHeader):
            validate_header_entries([{"name": "X-Test", "value": 5}])

    @pytest.mark.parametrize("name", ["Authorization", "authorization", "PROXY-AUTHORIZATION"])
    def test_authorization_can_never_be_overridden(self, name):
        with pytest.raises(InvalidHeader, match="[Aa]uthorization|reserved"):
            validate_header_entries([_entry(name, "Bearer abc")])

    @pytest.mark.parametrize(
        "name",
        [
            "Host",
            "Content-Length",
            "Transfer-Encoding",
            "Connection",
            "Keep-Alive",
            "Te",
            "Trailer",
            "Upgrade",
            "Content-Type",
        ],
    )
    def test_transport_and_framing_headers_are_reserved(self, name):
        with pytest.raises(InvalidHeader):
            validate_header_entries([_entry(name, "v")])

    def test_an_api_key_header_cannot_be_set_twice_through_custom_headers(self):
        with pytest.raises(InvalidHeader):
            validate_header_entries(
                [_entry("X-API-Key", "other")],
                auth_type="api_key",
                api_key_header="X-API-Key",
            )

    def test_the_same_api_key_header_is_allowed_for_other_auth_types(self):
        entries = validate_header_entries(
            [_entry("X-API-Key", "other")], auth_type="none", api_key_header="X-API-Key",
        )
        assert entries == [("X-API-Key", "other")]

    def test_duplicate_names_are_rejected_case_insensitively(self):
        with pytest.raises(InvalidHeader, match="(?i)duplicate"):
            validate_header_entries([_entry("X-Team", "a"), _entry("x-team", "b")])

    def test_the_number_of_headers_is_limited(self):
        entries = [_entry(f"X-Header-{i}", "v") for i in range(HEADER_LIMIT + 1)]
        with pytest.raises(InvalidHeader, match="(?i)at most"):
            validate_header_entries(entries)

    def test_non_list_payload_is_rejected(self):
        with pytest.raises(InvalidHeader):
            validate_header_entries({"X-Team": "v"})

    def test_an_entry_that_is_not_an_object_is_rejected(self):
        with pytest.raises(InvalidHeader):
            validate_header_entries([("X-Team", "v")])


class TestSealAndMask:
    def test_seals_values_and_keeps_only_names_in_clear(self):
        fields = seal_custom_headers(
            [_entry("X-Workspace-Key", "super-secret")], {}, OWNER,
        )
        assert fields["custom_headers"] == [{"name": "X-Workspace-Key"}]
        blob = fields["encrypted_headers"]
        assert blob
        assert "super-secret" not in blob
        assert decrypt_json(blob, OWNER) == {"X-Workspace-Key": "super-secret"}

    def test_no_headers_produces_empty_fields_and_no_blob(self):
        fields = seal_custom_headers([], {}, OWNER)
        assert fields == {"custom_headers": [], "encrypted_headers": ""}

    def test_masking_returns_names_and_presence_but_never_values(self):
        fields = seal_custom_headers(
            [_entry("X-Workspace-Key", "super-secret"), _entry("X-Team", "t-1")], {}, OWNER,
        )
        masked = mask_stored_headers(fields)
        assert masked == [
            {"name": "X-Workspace-Key", "has_value": True},
            {"name": "X-Team", "has_value": True},
        ]
        assert "super-secret" not in str(masked)

    def test_a_blank_value_with_has_value_keeps_the_stored_secret(self):
        stored = seal_custom_headers([_entry("X-Workspace-Key", "old-secret")], {}, OWNER)
        fields = seal_custom_headers(
            [_entry("X-Workspace-Key", "", has_value=True)], stored, OWNER,
        )
        assert decrypt_json(fields["encrypted_headers"], OWNER) == {"X-Workspace-Key": "old-secret"}

    def test_a_new_value_replaces_the_stored_secret(self):
        stored = seal_custom_headers([_entry("X-Workspace-Key", "old-secret")], {}, OWNER)
        fields = seal_custom_headers(
            [_entry("X-Workspace-Key", "new-secret")], stored, OWNER,
        )
        assert decrypt_json(fields["encrypted_headers"], OWNER) == {"X-Workspace-Key": "new-secret"}

    def test_removing_the_row_deletes_the_secret(self):
        stored = seal_custom_headers([_entry("X-Workspace-Key", "old-secret")], {}, OWNER)
        fields = seal_custom_headers([], stored, OWNER)
        assert fields == {"custom_headers": [], "encrypted_headers": ""}

    def test_a_blank_value_without_has_value_clears_the_secret(self):
        stored = seal_custom_headers([_entry("X-Workspace-Key", "old-secret")], {}, OWNER)
        fields = seal_custom_headers(
            [_entry("X-Workspace-Key", "", has_value=False)], stored, OWNER,
        )
        assert fields["encrypted_headers"] == ""
        assert fields["custom_headers"] == []

    def test_a_changed_origin_never_inherits_stored_secrets(self):
        stored = seal_custom_headers([_entry("X-Workspace-Key", "old-secret")], {}, OWNER)
        fields = seal_custom_headers(
            [_entry("X-Workspace-Key", "", has_value=True)], stored, OWNER, origin_changed=True,
        )
        assert fields["encrypted_headers"] == ""

    def test_validation_runs_before_anything_is_sealed(self):
        with pytest.raises(InvalidHeader):
            seal_custom_headers([_entry("Authorization", "Bearer x")], {}, OWNER)


class TestDecrypt:
    def test_decrypts_the_sealed_headers(self):
        stored = seal_custom_headers([_entry("X-Workspace-Key", "secret")], {}, OWNER)
        assert decrypt_custom_headers(stored["encrypted_headers"], OWNER) == {"X-Workspace-Key": "secret"}

    def test_an_empty_blob_is_an_empty_dict(self):
        assert decrypt_custom_headers("", OWNER) == {}

    def test_a_blob_written_for_another_owner_is_not_opened(self):
        stored = seal_custom_headers([_entry("X-Workspace-Key", "secret")], {}, OWNER)
        with pytest.raises(CredentialDecryptionError):
            decrypt_custom_headers(stored["encrypted_headers"], "someone-else")
