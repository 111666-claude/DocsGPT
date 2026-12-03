"""Custom request headers on an MCP server: save/test route behaviour on real PG.

Covers sealing before the value reaches the database, masked reads, the
write-only keep/clear edit rules, refusal of reserved names and control
characters, and that a discovery/test call gets the decrypted headers while a
failure log never carries the value.
"""

from contextlib import ExitStack, contextmanager
from unittest.mock import MagicMock, patch

import pytest
from flask import Flask

from docsgpt.security.mcp_headers import CONFIG_CUSTOM_HEADERS


@pytest.fixture(autouse=True)
def _mcp_servers_allowed():
    with patch("docsgpt.api.user.tools.mcp._mcp_policy_error", return_value=None), patch(
        "docsgpt.api.user.tools.mcp.validate_url"
    ):
        yield


@pytest.fixture
def app():
    return Flask(__name__)


# Every module the save/get route opens a DB session through, including the
# workspace resolver, must see the test connection.
_DB_MODULES = (
    "docsgpt.api.user.tools.mcp",
    "docsgpt.api.user.tools.routes",
    "docsgpt.workspaces.context",
)


@contextmanager
def _patch_db(conn):
    @contextmanager
    def _yield():
        yield conn

    with ExitStack() as stack:
        for module in _DB_MODULES:
            for name in ("db_session", "db_readonly"):
                target = __import__(module, fromlist=[name])
                if hasattr(target, name):
                    stack.enter_context(patch(f"{module}.{name}", _yield))
        yield


def _discovering_tool():
    fake = MagicMock()
    fake.discover_tools.return_value = None
    fake.get_actions_metadata.return_value = [{"name": "t1"}]
    return fake


def _save_payload(**config_overrides):
    config = {
        "transport_type": "http",
        "server_url": "https://mcp.example.com/mcp",
        "auth_type": "none",
    }
    config.update(config_overrides)
    return {"displayName": "Headered MCP", "config": config, "status": True}


def _post_save(app, body, user="u-headers"):
    from docsgpt.api.user.tools.mcp import MCPServerSave

    with app.test_request_context("/api/mcp_server/save", method="POST", json=body):
        from flask import request

        request.decoded_token = {"sub": user}
        return MCPServerSave().post()


def _stored_tool(pg_conn, tool_id, user="u-headers"):
    from docsgpt.storage.db.repositories.user_tools import UserToolsRepository

    return UserToolsRepository(pg_conn).get_any(tool_id, user)


class TestSaveSealsHeaders:
    def test_values_are_encrypted_and_never_stored_in_clear(self, app, pg_conn):
        fake = _discovering_tool()
        body = _save_payload(custom_headers=[{"name": "X-Workspace-Key", "value": "ws-secret"}])
        with _patch_db(pg_conn), patch(
            "docsgpt.api.user.tools.mcp.MCPTool", return_value=fake
        ) as mock_cls:
            response = _post_save(app, body)
        assert response.status_code in (200, 201), response.get_json()
        tool = _stored_tool(pg_conn, response.get_json()["id"])
        config = tool["config"]
        assert config["custom_headers"] == [{"name": "X-Workspace-Key"}]
        assert config["encrypted_headers"].startswith("v2:")
        assert "ws-secret" not in str(config)
        # The discovery call got the decrypted value as the plain ``headers``
        # dict MCPTool reads (the list form is for storage/masking only).
        built = mock_cls.call_args.kwargs.get("config") or mock_cls.call_args.args[0]
        assert built["headers"] == {"X-Workspace-Key": "ws-secret"}
        assert CONFIG_CUSTOM_HEADERS not in built

    def test_a_newline_in_a_value_is_rejected(self, app, pg_conn):
        body = _save_payload(custom_headers=[{"name": "X-Team", "value": "a\r\nX-Injected: yes"}])
        with _patch_db(pg_conn), patch(
            "docsgpt.api.user.tools.mcp.MCPTool", return_value=_discovering_tool()
        ):
            response = _post_save(app, body)
        assert response.status_code == 400
        from docsgpt.storage.db.repositories.user_tools import UserToolsRepository

        assert UserToolsRepository(pg_conn).list_for_user("u-headers") == []

    def test_an_illegal_name_is_rejected(self, app, pg_conn):
        body = _save_payload(custom_headers=[{"name": "X Header", "value": "v"}])
        with _patch_db(pg_conn), patch(
            "docsgpt.api.user.tools.mcp.MCPTool", return_value=_discovering_tool()
        ):
            response = _post_save(app, body)
        assert response.status_code == 400

    def test_authorization_cannot_be_overridden(self, app, pg_conn):
        body = _save_payload(custom_headers=[{"name": "Authorization", "value": "Bearer attacker"}])
        with _patch_db(pg_conn), patch(
            "docsgpt.api.user.tools.mcp.MCPTool", return_value=_discovering_tool()
        ):
            response = _post_save(app, body)
        assert response.status_code == 400

    def test_the_api_key_header_cannot_be_set_twice(self, app, pg_conn):
        body = _save_payload(
            auth_type="api_key",
            api_key="key-123",
            api_key_header="X-API-Key",
            custom_headers=[{"name": "X-API-Key", "value": "other"}],
        )
        with _patch_db(pg_conn), patch(
            "docsgpt.api.user.tools.mcp.MCPTool", return_value=_discovering_tool()
        ):
            response = _post_save(app, body)
        assert response.status_code == 400

    def test_no_headers_leaves_no_blob(self, app, pg_conn):
        with _patch_db(pg_conn), patch(
            "docsgpt.api.user.tools.mcp.MCPTool", return_value=_discovering_tool()
        ):
            response = _post_save(app, _save_payload())
        assert response.status_code in (200, 201)
        config = _stored_tool(pg_conn, response.get_json()["id"])["config"]
        assert config.get("encrypted_headers") in (None, "")
        assert config.get("custom_headers") in (None, [])


class TestReopenAndEdit:
    def _saved(self, app, pg_conn):
        body = _save_payload(custom_headers=[{"name": "X-Workspace-Key", "value": "ws-secret"}])
        with _patch_db(pg_conn), patch(
            "docsgpt.api.user.tools.mcp.MCPTool", return_value=_discovering_tool()
        ):
            response = _post_save(app, body)
        assert response.status_code in (200, 201)
        return response.get_json()["id"]

    def test_get_tools_masks_the_value_but_reports_presence(self, app, pg_conn):
        from docsgpt.api.user.tools.routes import GetTools

        tool_id = self._saved(app, pg_conn)
        with _patch_db(pg_conn), app.test_request_context("/api/tools/get_tools", method="GET"):
            from flask import request

            request.decoded_token = {"sub": "u-headers"}
            response = GetTools().get()
        rows = response.get_json()["tools"]
        row = next(r for r in rows if r["id"] == tool_id)
        headers = row["config"]["custom_headers"]
        assert headers == [{"name": "X-Workspace-Key", "has_value": True}]
        assert "ws-secret" not in response.get_data(as_text=True)

    def test_get_tools_strips_a_legacy_plain_headers_dict(self, app, pg_conn):
        from docsgpt.api.user.tools.routes import GetTools
        from docsgpt.storage.db.repositories.user_tools import UserToolsRepository

        # A row written before header sealing kept a plain ``headers`` map.
        created = UserToolsRepository(pg_conn).create(
            "u-headers", "mcp_tool",
            config={
                "server_url": "https://mcp.example.com/mcp",
                "auth_type": "none",
                "headers": {"X-Legacy": "plain-secret"},
            },
            display_name="Legacy",
        )
        tool_id = str(created["id"])
        with _patch_db(pg_conn), app.test_request_context("/api/tools/get_tools", method="GET"):
            from flask import request

            request.decoded_token = {"sub": "u-headers"}
            response = GetTools().get()
        row = next(r for r in response.get_json()["tools"] if r["id"] == tool_id)
        assert "headers" not in row["config"]
        assert "plain-secret" not in response.get_data(as_text=True)

    def test_a_blank_masked_field_keeps_the_stored_secret(self, app, pg_conn):
        from docsgpt.security.encryption import decrypt_json

        tool_id = self._saved(app, pg_conn)
        body = _save_payload(custom_headers=[{"name": "X-Workspace-Key", "value": "", "has_value": True}])
        body["id"] = tool_id
        with _patch_db(pg_conn), patch(
            "docsgpt.api.user.tools.mcp.MCPTool", return_value=_discovering_tool()
        ):
            response = _post_save(app, body)
        assert response.status_code == 200
        config = _stored_tool(pg_conn, tool_id)["config"]
        assert decrypt_json(config["encrypted_headers"], "u-headers") == {"X-Workspace-Key": "ws-secret"}

    def test_removing_the_row_deletes_the_secret(self, app, pg_conn):
        tool_id = self._saved(app, pg_conn)
        body = _save_payload(custom_headers=[])
        body["id"] = tool_id
        with _patch_db(pg_conn), patch(
            "docsgpt.api.user.tools.mcp.MCPTool", return_value=_discovering_tool()
        ):
            response = _post_save(app, body)
        assert response.status_code == 200
        config = _stored_tool(pg_conn, tool_id)["config"]
        assert config.get("encrypted_headers") in (None, "")
        assert config.get("custom_headers") in (None, [])

    def test_replacing_a_value_reseals_it(self, app, pg_conn):
        from docsgpt.security.encryption import decrypt_json

        tool_id = self._saved(app, pg_conn)
        body = _save_payload(custom_headers=[{"name": "X-Workspace-Key", "value": "rotated"}])
        body["id"] = tool_id
        with _patch_db(pg_conn), patch(
            "docsgpt.api.user.tools.mcp.MCPTool", return_value=_discovering_tool()
        ):
            response = _post_save(app, body)
        assert response.status_code == 200
        config = _stored_tool(pg_conn, tool_id)["config"]
        assert decrypt_json(config["encrypted_headers"], "u-headers") == {"X-Workspace-Key": "rotated"}
        assert "rotated" not in str(config)

    def test_a_moved_origin_does_not_inherit_the_stored_secret(self, app, pg_conn):
        tool_id = self._saved(app, pg_conn)
        body = _save_payload(
            server_url="https://other.example.net/mcp",
            custom_headers=[{"name": "X-Workspace-Key", "value": "", "has_value": True}],
        )
        body["id"] = tool_id
        with _patch_db(pg_conn), patch(
            "docsgpt.api.user.tools.mcp.MCPTool", return_value=_discovering_tool()
        ):
            response = _post_save(app, body)
        assert response.status_code == 200
        config = _stored_tool(pg_conn, tool_id)["config"]
        assert config.get("encrypted_headers") in (None, "")


class TestTestRoute:
    def _post_test(self, app, body, user="u-headers"):
        from docsgpt.api.user.tools.mcp import TestMCPServerConfig

        with app.test_request_context("/api/mcp_server/test", method="POST", json=body):
            from flask import request

            request.decoded_token = {"sub": user}
            return TestMCPServerConfig().post()

    def test_the_test_call_gets_decrypted_headers(self, app, pg_conn):
        fake = MagicMock()
        fake.test_connection.return_value = {"success": True, "tools_count": 0, "tools": []}
        body = {"config": {
            "transport_type": "http",
            "server_url": "https://mcp.example.com/mcp",
            "auth_type": "none",
            "custom_headers": [{"name": "X-Workspace-Key", "value": "ws-secret"}],
        }}
        with _patch_db(pg_conn), patch(
            "docsgpt.api.user.tools.mcp.MCPTool", return_value=fake
        ) as mock_cls:
            response = self._post_test(app, body)
        assert response.status_code == 200 and response.get_json()["success"] is True
        built = mock_cls.call_args.kwargs.get("config") or mock_cls.call_args.args[0]
        assert built["headers"] == {"X-Workspace-Key": "ws-secret"}
        assert CONFIG_CUSTOM_HEADERS not in built

    def test_a_blank_masked_field_on_test_keeps_the_stored_secret(self, app, pg_conn):
        # Save a sealed header first, then test with the value left blank and
        # has_value set, the way a reopened dialog submits it.
        save_body = _save_payload(custom_headers=[{"name": "X-Workspace-Key", "value": "ws-secret"}])
        with _patch_db(pg_conn), patch(
            "docsgpt.api.user.tools.mcp.MCPTool", return_value=_discovering_tool()
        ):
            saved = _post_save(app, save_body)
        tool_id = saved.get_json()["id"]

        fake = MagicMock()
        fake.test_connection.return_value = {"success": True, "tools_count": 0, "tools": []}
        test_body = {
            "id": tool_id,
            "config": {
                "transport_type": "http",
                "server_url": "https://mcp.example.com/mcp",
                "auth_type": "none",
                "custom_headers": [{"name": "X-Workspace-Key", "value": "", "has_value": True}],
            },
        }
        with _patch_db(pg_conn), patch(
            "docsgpt.api.user.tools.mcp.MCPTool", return_value=fake
        ) as mock_cls:
            response = self._post_test(app, test_body)
        assert response.status_code == 200 and response.get_json()["success"] is True
        built = mock_cls.call_args.kwargs.get("config") or mock_cls.call_args.args[0]
        assert built["headers"] == {"X-Workspace-Key": "ws-secret"}

    def test_a_reserved_header_is_refused_before_any_client_is_built(self, app, pg_conn):
        body = {"config": {
            "transport_type": "http",
            "server_url": "https://mcp.example.com/mcp",
            "custom_headers": [{"name": "Authorization", "value": "Bearer x"}],
        }}
        with _patch_db(pg_conn), patch(
            "docsgpt.api.user.tools.mcp.MCPTool", side_effect=AssertionError("must not build a client")
        ):
            response = self._post_test(app, body)
        assert response.status_code == 400


class TestEarlyHeaderValidation:
    def test_a_blank_masked_row_passes_the_early_check(self):
        from docsgpt.api.user.tools.mcp import _validate_request_headers

        # No exception: a write-only keep marker is resolved later at seal time.
        _validate_request_headers({
            "auth_type": "none",
            "custom_headers": [{"name": "X-Workspace-Key", "value": "", "has_value": True}],
        })

    def test_a_reserved_header_fails_even_without_a_value_check_branch(self):
        from docsgpt.api.user.tools.mcp import _validate_request_headers
        from docsgpt.security.mcp_headers import InvalidHeader

        with pytest.raises(InvalidHeader):
            _validate_request_headers({
                "auth_type": "oauth",
                "custom_headers": [{"name": "Host", "value": "evil.example"}],
            })

    def test_the_api_key_header_is_reserved_for_api_key_auth(self):
        from docsgpt.api.user.tools.mcp import _validate_request_headers
        from docsgpt.security.mcp_headers import InvalidHeader

        with pytest.raises(InvalidHeader):
            _validate_request_headers({
                "auth_type": "api_key",
                "api_key_header": "X-API-Key",
                "custom_headers": [{"name": "X-API-Key", "value": "duplicate"}],
            })

    def test_a_control_character_fails_the_early_check(self):
        from docsgpt.api.user.tools.mcp import _validate_request_headers
        from docsgpt.security.mcp_headers import InvalidHeader

        with pytest.raises(InvalidHeader):
            _validate_request_headers({
                "auth_type": "none",
                "custom_headers": [{"name": "X-Team", "value": "line\nbreak"}],
            })
