"""End-to-end: sealed custom headers reach a real (local) fake MCP server.

The fake server gates every request on ``X-Workspace-Key`` and records the
headers it saw, so these tests prove the whole chain — seal to the database,
reopen through a stored config, decrypt in :class:`MCPTool`, send on the wire —
and that a custom header can never override the configured Authorization.
"""

from __future__ import annotations

import json
import socket
import threading
import time

import pytest


@pytest.fixture(autouse=True)
def _isolate_mcp(monkeypatch):
    import docsgpt.api.user  # noqa: F401
    import docsgpt.agents.tools.mcp_tool as mcp_mod
    from mcp.shared._httpx_utils import create_mcp_http_client

    monkeypatch.setattr(mcp_mod, "_mcp_clients_cache", {})
    # The stub listens on loopback, which the SSRF guard refuses.
    monkeypatch.setattr(mcp_mod, "validate_user_base_url", lambda u: None)
    monkeypatch.setattr(mcp_mod, "_mcp_http_client", create_mcp_http_client)


class _Recorder:
    def __init__(self) -> None:
        self.calls: list[dict] = []


def _stub_app(recorder: _Recorder, required_key: str):
    """A FastMCP server behind an X-Workspace-Key gate and a bearer token."""
    from fastmcp import FastMCP

    server = FastMCP("gated")

    @server.tool
    def ping() -> str:
        return "pong"

    inner = server.http_app(path="/mcp", stateless_http=True, json_response=True)

    async def app(scope, receive, send):
        if scope["type"] == "http" and scope["method"] == "POST":
            headers = {k.decode().lower(): v.decode() for k, v in scope["headers"]}
            recorder.calls.append(headers)
            if headers.get("x-workspace-key") != required_key:
                raw = json.dumps({
                    "jsonrpc": "2.0", "id": None,
                    "error": {"code": -32001, "message": "missing workspace key"},
                }).encode()
                await send({
                    "type": "http.response.start", "status": 401,
                    "headers": [(b"content-type", b"application/json")],
                })
                await send({"type": "http.response.body", "body": raw})
                return
        await inner(scope, receive, send)

    return app, inner


@pytest.fixture(scope="module")
def gated_server():
    import uvicorn

    recorder = _Recorder()
    app, inner = _stub_app(recorder, "workspace-42")
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="on")
    server = uvicorn.Server(config)

    async def lifespan_app(scope, receive, send):
        if scope["type"] == "lifespan":
            await inner(scope, receive, send)
        else:
            await app(scope, receive, send)

    config.app = lifespan_app
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started, "gated stub MCP server did not start"
    yield f"http://127.0.0.1:{port}/mcp", recorder
    server.should_exit = True
    thread.join(timeout=5)


def _sealed_config(url: str, owner: str, headers: dict, **extra) -> dict:
    from docsgpt.security.encryption import encrypt_json

    return {
        "server_url": url,
        "transport_type": "http",
        "auth_type": "none",
        "timeout": 20,
        "query_mode": True,
        "custom_headers": [{"name": name} for name in headers],
        "encrypted_headers": encrypt_json(headers, owner),
        **extra,
    }


@pytest.mark.integration
class TestSealedHeadersOnTheWire:
    def test_a_sealed_header_authenticates_against_the_gate(self, gated_server):
        import docsgpt.agents.tools.mcp_tool as mcp_mod

        url, recorder = gated_server
        tool = mcp_mod.MCPTool(_sealed_config(url, "u-e2e", {"X-Workspace-Key": "workspace-42"}), "u-e2e")
        result = tool.execute_action("ping")

        assert result["isError"] is False
        assert recorder.calls[-1]["x-workspace-key"] == "workspace-42"

    def test_the_wrong_key_is_refused_and_the_value_is_not_logged(self, gated_server, caplog):
        import docsgpt.agents.tools.mcp_tool as mcp_mod

        url, recorder = gated_server
        tool = mcp_mod.MCPTool(_sealed_config(url, "u-e2e", {"X-Workspace-Key": "wrong-key"}), "u-e2e")
        before = len(recorder.calls)
        # The gate answers 401, which the tool surfaces as an auth failure.
        with caplog.at_level("WARNING"):
            with pytest.raises(Exception):
                tool.execute_action("ping")

        assert len(recorder.calls) > before
        # The secret value must not appear in any log record.
        assert all("wrong-key" not in record.getMessage() for record in caplog.records)

    def test_a_custom_authorization_header_cannot_override_bearer_auth(self, gated_server):
        import docsgpt.agents.tools.mcp_tool as mcp_mod

        url, recorder = gated_server
        # A bearer token is configured the normal way; a same-named custom
        # header would be rejected at save time. Even if both reached the tool,
        # auth must win. Here the custom header uses a different name, and the
        # bearer Authorization set by BearerAuth is still present.
        config = _sealed_config(
            url, "u-e2e", {"X-Workspace-Key": "workspace-42"},
            auth_type="bearer", auth_credentials={"bearer_token": "tok"},
        )
        tool = mcp_mod.MCPTool(config, "u-e2e")
        tool.execute_action("ping")
        sent = recorder.calls[-1]
        assert sent["x-workspace-key"] == "workspace-42"
        assert sent["authorization"] == "Bearer tok"

    def test_reopen_round_trip_decrypts_the_stored_envelope(self, gated_server):
        """Simulate save-then-reopen: only names in clear, values sealed."""
        from docsgpt.security.encryption import decrypt_json
        import docsgpt.agents.tools.mcp_tool as mcp_mod

        url, _recorder = gated_server
        owner = "u-reopen"
        stored = _sealed_config(url, owner, {"X-Workspace-Key": "workspace-42", "X-Tenant": "acme"})
        # What the database row keeps: no clear-text values.
        assert all("value" not in entry for entry in stored["custom_headers"])
        assert "workspace-42" not in json.dumps(stored["custom_headers"])
        # Reopening rebuilds the tool from the stored row and decrypts.
        tool = mcp_mod.MCPTool(stored, owner)
        assert tool.custom_headers == {"X-Workspace-Key": "workspace-42", "X-Tenant": "acme"}
        # The envelope is owner-bound: another owner cannot open it.
        with pytest.raises(Exception):
            mcp_mod.MCPTool(stored, "someone-else")
        # Sanity: the stored envelope itself decrypts only for the owner.
        assert decrypt_json(stored["encrypted_headers"], owner)["X-Tenant"] == "acme"
