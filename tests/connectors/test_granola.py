"""Granola as Knowledge: the same MCP sign-in that gives agents Granola's read tools syncs its meetings."""

from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest
from flask import Flask
from sqlalchemy import text

import docsgpt.api.user  # noqa: F401  (loads mcp_tool without the circular import)
from docsgpt.connectors import catalog
from docsgpt.security.encryption import encrypt_json


@pytest.fixture
def app():
    return Flask(__name__)


@contextmanager
def _db(conn):
    @contextmanager
    def _yield():
        yield conn

    with patch.multiple("docsgpt.api.connector.connections", db_session=_yield, db_readonly=_yield), \
            patch.multiple("docsgpt.connectors.service", db_session=_yield, db_readonly=_yield):
        yield


def _call(app, resource, method, path, user="alice", body=None, args=()):
    with app.test_request_context(path, method=method.upper(), json=body):
        from flask import request

        request.decoded_token = {"sub": user} if user else None
        return getattr(resource(), method)(*args)


def _granola(conn, user="alice", status="connected") -> str:
    tokens = {"tokens": {"access_token": "gra-mcp", "token_type": "Bearer", "refresh_token": "r"}}
    return str(conn.execute(
        text(
            "INSERT INTO connector_sessions (user_id, provider, connector_key, auth_kind, status, account_label, "
            "server_url, encrypted_credentials) VALUES (:u, 'mcp:https://mcp.granola.ai', 'mcp:granola', "
            "'mcp_oauth', :s, 'amy@acme.com', 'https://mcp.granola.ai', :e) RETURNING id"
        ),
        {"u": user, "s": status, "e": encrypt_json(tokens, user)},
    ).scalar())


class TestCatalog:
    @pytest.fixture(autouse=True)
    def _fresh_registry(self):
        catalog.reset_registry_for_tests()
        yield
        catalog.reset_registry_for_tests()

    def test_one_granola_sign_in_syncs_and_gives_read_tools(self):
        definition = catalog.get_definition("mcp:granola")
        assert definition.capabilities == ("sync", "read")
        assert definition.sync_ingestor == "granola"
        assert definition.setup == {"tools": "auto", "sync": "ask"}
        assert definition.tool_templates == ("mcp_tool",)
        assert definition.auth_kind == "mcp_oauth"
        # The tools that start on are reads; Granola's edit tools start off.
        assert definition.default_actions
        assert all(not name.startswith(("update_", "create_", "add_", "remove_"))
                   for name in definition.default_actions)

    def test_granola_sources_have_a_loader(self):
        from docsgpt.parser.remote.granola_loader import GranolaLoader
        from docsgpt.parser.remote.remote_creator import RemoteCreator, normalize_remote_data

        assert isinstance(RemoteCreator.create_loader("granola"), GranolaLoader)
        stored = {"include_transcripts": False}
        assert normalize_remote_data("granola", stored) == stored

    def test_granola_is_a_connection_only_loader(self):
        from docsgpt import worker
        from docsgpt.activity import syncs

        assert "granola" in worker._CONNECTION_ONLY_LOADERS
        assert syncs.CONNECTION_ONLY_LOADERS == worker._CONNECTION_ONLY_LOADERS


class TestSetup:
    def test_sync_queues_the_meetings_with_the_connection(self, app, pg_conn):
        from docsgpt.api.connector.connections import ConnectionSetup

        cid = _granola(pg_conn)
        with _db(pg_conn), patch("docsgpt.api.user.tasks.ingest_remote.apply_async",
                                 return_value=MagicMock(id="t")) as apply:
            resp = _call(app, ConnectionSetup, "post", f"/api/connections/{cid}/setup", body={
                "create_tools": False,
                "sync": {"items": {}, "frequency": "daily"},
            }, args=[cid])
        assert resp.status_code == 200
        kwargs = apply.call_args.kwargs["kwargs"]
        assert kwargs["loader"] == "granola"
        assert kwargs["connection_id"] == cid
        assert kwargs["sync_frequency"] == "daily"
        assert kwargs["source_data"] == {"include_transcripts": False}
        assert resp.get_json()["sources"][0]["name"] == "Granola"

    def test_sync_options_are_kept(self, app, pg_conn):
        from docsgpt.api.connector.connections import ConnectionSetup

        cid = _granola(pg_conn)
        with _db(pg_conn), patch("docsgpt.api.user.tasks.ingest_remote.apply_async",
                                 return_value=MagicMock(id="t")) as apply:
            resp = _call(app, ConnectionSetup, "post", f"/api/connections/{cid}/setup", body={
                "create_tools": False,
                "sync": {"items": {"include_transcripts": True}, "frequency": "weekly"},
            }, args=[cid])
        assert resp.status_code == 200
        assert apply.call_args.kwargs["kwargs"]["source_data"] == {"include_transcripts": True}

    def test_another_users_connection_cannot_be_synced(self, app, pg_conn):
        from docsgpt.api.connector.connections import ConnectionSetup

        theirs = _granola(pg_conn, user="bob")
        with _db(pg_conn), patch("docsgpt.api.user.tasks.ingest_remote.apply_async") as apply:
            resp = _call(app, ConnectionSetup, "post", f"/api/connections/{theirs}/setup", body={
                "create_tools": False,
                "sync": {"items": {}, "frequency": "daily"},
            }, args=[theirs])
        assert resp.status_code == 404
        apply.assert_not_called()


class TestWorker:
    @staticmethod
    @contextmanager
    def _readonly(conn):
        from docsgpt import worker

        @contextmanager
        def _yield():
            yield conn

        with patch.object(worker, "db_readonly", _yield):
            yield worker

    def test_the_loader_gets_the_connection_not_its_tokens(self, pg_conn):
        cid = _granola(pg_conn)
        with self._readonly(pg_conn) as worker:
            data = worker._with_connection_credentials({"include_transcripts": False}, cid)
        assert data == {"include_transcripts": False, "connection_id": cid}
        assert "gra-mcp" not in str(data)

    def test_a_connection_that_needs_reconnecting_gives_nothing(self, pg_conn):
        cid = _granola(pg_conn, status="reconnect_needed")
        with self._readonly(pg_conn) as worker:
            assert worker._with_connection_credentials({"include_transcripts": False}, cid) is None

    def test_another_users_connection_gives_nothing(self, pg_conn):
        theirs = _granola(pg_conn, user="bob")
        with self._readonly(pg_conn) as worker:
            assert worker._with_connection_credentials({"include_transcripts": False}, theirs, owner="alice") is None

    def test_scheduled_sync_reads_with_the_connection(self, pg_conn):
        cid = _granola(pg_conn)
        pg_conn.execute(text(
            "INSERT INTO sources (user_id, name, type, sync_frequency, connection_id, remote_data) "
            "VALUES ('alice', 'Granola', 'granola', 'daily', CAST(:c AS uuid), "
            "'{\"include_transcripts\": false}')"
        ), {"c": cid})
        with self._readonly(pg_conn) as worker, patch.object(worker, "db_session", worker.db_readonly), patch(
            "docsgpt.api.user.tasks.sync_source.apply_async"
        ) as apply_async:
            counts = worker.sync_worker(MagicMock(), "daily")
        assert counts["sync_dispatched"] == 1
        queued = apply_async.call_args.kwargs["kwargs"]
        assert queued["source_data"] == {"include_transcripts": False}
        assert queued["loader"] == "granola"
        assert queued["connection_id"] == cid

    def test_scheduled_sync_skips_a_source_paused_for_reconnect(self, pg_conn):
        cid = _granola(pg_conn, status="reconnect_needed")
        pg_conn.execute(text(
            "INSERT INTO sources (user_id, name, type, sync_frequency, connection_id, remote_data, metadata) "
            "VALUES ('alice', 'Granola', 'granola', 'daily', CAST(:c AS uuid), "
            "'{\"include_transcripts\": false}', '{\"sync_state\": \"paused_reconnect\"}')"
        ), {"c": cid})
        with self._readonly(pg_conn) as worker, patch.object(worker, "sync") as sync:
            counts = worker.sync_worker(MagicMock(), "daily")
        sync.assert_not_called()
        assert counts["sync_skipped"] == 1

    def test_scheduled_sync_skips_a_source_whose_connection_was_removed(self, pg_conn):
        pg_conn.execute(text(
            "INSERT INTO sources (user_id, name, type, sync_frequency, remote_data) "
            "VALUES ('alice', 'Granola', 'granola', 'daily', '{\"include_transcripts\": false}')"
        ))
        with self._readonly(pg_conn) as worker, patch.object(worker, "sync") as sync:
            counts = worker.sync_worker(MagicMock(), "daily")
        sync.assert_not_called()
        assert counts["sync_skipped"] == 1
