"""Acceptance tests for the two-phase chat-stream error contract.

The ``/stream`` route must classify failures by *when* they happen:

* Before the first SSE byte leaves the route (request setup / agent build):
  an unhandled server fault is HTTP 5xx with a traceable error id — never
  the old 400 "Unknown error occurred" that made clients blame their params.
  Legitimate validation refusals keep their 4xx/409/403 statuses.
* After the first SSE event: the HTTP status is already 200 and cannot change;
  the stream emits exactly one terminal ``error`` frame, finalizes the session
  row once (``failed`` with a code), writes the turn log once, and stops its
  heartbeat/background state.
* A client disconnect (or the in-stream ``client_disconnected`` signal) runs
  the abort path: the partial answer is saved once, the row is terminal with
  ``client_disconnect``/``stopped`` metadata, a terminal journal event is
  recorded, and the generator returns instead of hanging.

The route-level cases use the same bare-Flask + namespace client as
``tests/api/answer/routes/test_stream.py`` (no database). The session-record
cases additionally run against the throwaway PostgreSQL cluster via
``pg_engine`` (``@pytest.mark.fresh_db``).
"""

from __future__ import annotations

import json
import logging
import threading
import uuid
from contextlib import contextmanager
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import pytest
from flask import Flask
from sqlalchemy import text

from docsgpt.storage.db.repositories.conversations import HeartbeatState, MessageUpdateOutcome

_CONV_ID = "507f1f77bcf86cd799439011"
_AGENT_ID = "507f1f77bcf86cd799439012"
_MSG_ID = "11111111-1111-1111-1111-111111111111"


# ---------------------------------------------------------------------------
# Shared route-client / processor fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def stream_client():
    """A test client with only the answer namespace registered (as in test_stream.py)."""
    from flask_restx import Api

    from docsgpt.api.answer.routes.stream import answer_ns

    app = Flask(__name__)
    api = Api(app)
    api.add_namespace(answer_ns)
    app.config["TESTING"] = True
    return app.test_client()


@pytest.fixture
def mock_processor():
    """A StreamProcessor stand-in whose build returns a MagicMock agent."""
    with patch("docsgpt.api.answer.routes.stream.StreamProcessor") as mock_cls:
        processor = MagicMock()
        processor.decoded_token = {"sub": "test_user"}
        processor.conversation_id = _CONV_ID
        processor.agent_config = {}
        processor.agent_id = _AGENT_ID
        processor.is_shared_usage = False
        processor.shared_token = None
        processor.model_id = "gpt-4"
        processor.model_user_id = None
        processor.passthrough = None
        processor.workspace_team_id = None
        processor.request_id = "req-" + uuid.uuid4().hex
        processor.setup_gate_passed = True
        processor.handoff_trace.return_value = None
        processor.build_agent.return_value = MagicMock(name="agent")
        mock_cls.return_value = processor
        yield processor


def _data_frames(body: str) -> List[Dict[str, Any]]:
    """Parse every ``data:`` JSON payload out of an SSE body (id lines ignored)."""
    events: List[Dict[str, Any]] = []
    for record in body.split("\n\n"):
        data_lines = [
            line[len("data:") :].lstrip()
            for line in record.splitlines()
            if line.startswith("data:")
        ]
        if not data_lines:
            continue
        try:
            events.append(json.loads("\n".join(data_lines)))
        except json.JSONDecodeError:
            continue
    return events


# ---------------------------------------------------------------------------
# Scenario 1 + 4: pre-first-byte server errors -> 5xx/trace id; bad params 4xx
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestPreFirstByteFailureClassification:
    def test_unhandled_build_exception_is_500_with_traceable_id(
        self, stream_client, mock_processor, caplog
    ):
        """A server fault while building the agent (before any byte) is a 500."""
        mock_processor.build_agent.side_effect = RuntimeError("connection pool exhausted")
        with patch(
            "docsgpt.api.answer.routes.stream.StreamResource.validate_request",
            return_value=None,
        ), patch(
            "docsgpt.api.answer.routes.stream.StreamResource.complete_stream",
        ) as complete, caplog.at_level(
            logging.ERROR, logger="docsgpt.api.answer.routes.stream"
        ):
            resp = stream_client.post(
                "/stream",
                data=json.dumps({"question": "hi"}),
                content_type="application/json",
            )

        assert resp.status_code == 500, resp.get_data(as_text=True)
        assert "text/event-stream" in resp.content_type
        body = resp.get_data(as_text=True)
        events = _data_frames(body)
        assert len(events) == 1
        event = events[0]
        assert event["type"] == "error"
        assert event["code"] == "server_error"
        # The client is never shown the raw exception (it could echo payloads).
        assert "pool exhausted" not in event["error"]
        error_id = event["error_id"]
        assert isinstance(error_id, str) and len(error_id) >= 8
        # The same id is returned as a header and written to the ERROR log.
        assert resp.headers.get("X-Error-Id") == error_id
        assert error_id in caplog.text
        assert "RuntimeError" in caplog.text
        # The stream was never constructed: nothing ran after setup failed.
        complete.assert_not_called()

    def test_processor_construction_failure_is_also_500(self, stream_client, caplog):
        """The processor is built inside the guarded region now."""
        with patch(
            "docsgpt.api.answer.routes.stream.StreamProcessor",
            side_effect=RuntimeError("processor init blew up"),
        ), caplog.at_level(logging.ERROR, logger="docsgpt.api.answer.routes.stream"):
            resp = stream_client.post(
                "/stream",
                data=json.dumps({"question": "hi"}),
                content_type="application/json",
            )

        assert resp.status_code == 500
        event = _data_frames(resp.get_data(as_text=True))[0]
        assert event["code"] == "server_error"
        assert event["error_id"] in caplog.text

    def test_malformed_json_remains_a_client_400(self, stream_client, mock_processor):
        """Unparseable request bodies are bad parameters, not server faults."""
        resp = stream_client.post(
            "/stream",
            data="{not valid json",
            content_type="application/json",
        )
        assert resp.status_code == 400
        assert resp.is_json
        payload = resp.get_json()
        assert payload["success"] is False
        assert "message" in payload

    @pytest.mark.parametrize(
        ("payload", "expected_status", "expected_substring"),
        [
            ({}, 400, "Missing required fields"),
            (
                {"question": "hi", "conversation_id": _CONV_ID, "index": -1},
                400,
                "non-negative integer",
            ),
            (
                {"question": "hi", "conversation_id": _CONV_ID, "index": "0"},
                400,
                "non-negative integer",
            ),
            (
                {"question": "hi", "conversation_id": _CONV_ID, "index": True},
                400,
                "non-negative integer",
            ),
        ],
    )
    def test_bad_parameters_keep_their_4xx(
        self, stream_client, mock_processor, payload, expected_status, expected_substring
    ):
        resp = stream_client.post(
            "/stream", data=json.dumps(payload), content_type="application/json"
        )
        assert resp.status_code == expected_status
        body = resp.get_data(as_text=True)
        assert expected_substring in body
        if payload.get("index") is not None:
            mock_processor.build_agent.assert_not_called()

    def test_value_error_from_request_setup_stays_a_400(self, stream_client, mock_processor):
        """The existing malformed-body bucket is unchanged: ValueError is a client fault."""
        mock_processor.build_agent.side_effect = ValueError("bad prompt id")
        with patch(
            "docsgpt.api.answer.routes.stream.StreamResource.validate_request",
            return_value=None,
        ):
            resp = stream_client.post(
                "/stream",
                data=json.dumps({"question": "hi"}),
                content_type="application/json",
            )
        assert resp.status_code == 400
        assert "Malformed request body" in resp.get_data(as_text=True)

    def test_disconnect_callback_is_wired_to_the_agent_event(
        self, stream_client, mock_processor
    ):
        """The route arms the keepalive disconnect callback and stamps the agent.

        Mirrors the /v1 path: when the WSGI iterator is closed because the client
        went away, ``on_disconnect`` sets the event the emit loop polls, so the
        abort/save cleanup in ``complete_stream`` actually runs.
        """
        captured: Dict[str, Any] = {}

        def fake_keepalive(inner, interval_seconds=None, on_disconnect=None):
            captured["on_disconnect"] = on_disconnect

            def _gen():
                yield from inner

            return _gen()

        def fake_stream(*args, **kwargs):
            yield f'data: {json.dumps({"type": "end"})}\n\n'

        agent = mock_processor.build_agent.return_value
        with patch(
            "docsgpt.api.answer.routes.stream.StreamResource.validate_request",
            return_value=None,
        ), patch(
            "docsgpt.api.answer.routes.stream.StreamResource.check_usage",
            return_value=None,
        ), patch(
            "docsgpt.api.answer.routes.stream.with_sse_keepalive",
            side_effect=fake_keepalive,
        ), patch(
            "docsgpt.api.answer.routes.stream.StreamResource.complete_stream",
            side_effect=fake_stream,
        ):
            resp = stream_client.post(
                "/stream",
                data=json.dumps({"question": "hi"}),
                content_type="application/json",
            )
            assert resp.status_code == 200
            resp.get_data()

        assert callable(captured["on_disconnect"])
        # The same event object was stamped on the built agent.
        assert isinstance(agent.client_disconnected, threading.Event)
        assert not agent.client_disconnected.is_set()
        captured["on_disconnect"]()
        assert agent.client_disconnected.is_set()


# ---------------------------------------------------------------------------
# Scenario 2 + 3: generator-level session records (fast, service mocked)
# ---------------------------------------------------------------------------


class _RecordingService:
    """Records the ConversationService calls that write the session record."""

    def __init__(self) -> None:
        self.saved_questions: List[Dict[str, Any]] = []
        self.status_updates: List[tuple] = []
        self.finalizes: List[Dict[str, Any]] = []
        self.cleared_stops: List[str] = []
        self.published: List[tuple] = []

    def save_user_question(self, **kwargs: Any) -> Dict[str, str]:
        self.saved_questions.append(kwargs)
        return {"conversation_id": _CONV_ID, "message_id": _MSG_ID}

    def update_message_status(self, message_id: str, status: str) -> None:
        self.status_updates.append((message_id, status))

    def heartbeat_message(self, message_id: str) -> bool:
        return True

    def heartbeat_message_state(self, message_id: str) -> HeartbeatState:
        return HeartbeatState.STAMPED

    def finalize_message(self, message_id: str, response: str, **kwargs: Any):
        self.finalizes.append({"message_id": message_id, "response": response, **kwargs})
        return MessageUpdateOutcome.UPDATED


def _run_generator(
    flask_app,
    gen,
    *,
    service: Optional[_RecordingService] = None,
    client_gone: Optional[threading.Event] = None,
    patch_journal_terminal: bool = True,
):
    """Drive the real ``BaseAnswerResource.complete_stream`` with a mock agent."""
    from docsgpt.api.answer.routes import base as base_mod
    from docsgpt.api.answer.routes.base import BaseAnswerResource

    service = service or _RecordingService()
    terminal_journal: List[tuple] = []
    persist_log = MagicMock()

    agent = MagicMock(name="agent")
    agent.gen.side_effect = gen
    agent.gen_continuation.side_effect = gen
    agent.apply_input_guardrails = None
    agent._get_truncated_tool_calls.return_value = []
    agent.client_disconnected = client_gone if client_gone is not None else None

    with flask_app.app_context():
        resource = BaseAnswerResource()
        resource.conversation_service = service
        with patch.object(base_mod, "BatchedJournalWriter") as journal_cls, patch.object(
            base_mod, "bind_background_turn", return_value=None
        ), patch.object(base_mod, "stop_requested", return_value=False), patch.object(
            base_mod, "clear_stop", side_effect=lambda mid: service.cleared_stops.append(mid)
        ), patch.object(
            base_mod,
            "publish_user_event",
            side_effect=lambda user, kind, payload, **kw: service.published.append((user, kind, payload)),
        ), patch.object(
            base_mod,
            "record_event",
            side_effect=lambda mid, seq, event_type, payload: terminal_journal.append(
                (mid, seq, event_type, payload)
            ),
        ), patch.object(
            BaseAnswerResource, "_persist_turn_log", persist_log
        ):
            journal_cls.return_value.record = MagicMock()
            journal_cls.return_value.close = MagicMock()
            journal_cls.return_value.flush = MagicMock()
            frames = list(
                resource.complete_stream(
                    question="q",
                    agent=agent,
                    conversation_id=None,
                    user_api_key=None,
                    decoded_token={"sub": "u"},
                    should_persist=True,
                    visibility="hidden",
                    request_id="req-accept",
                )
            )
    return service, frames, terminal_journal, persist_log


@pytest.mark.unit
class TestPostEventExceptionContract:
    def test_one_terminal_error_frame_and_one_failed_session_record(self, flask_app):
        """An exception after the first answer chunk: one error event, row failed once."""

        def gen(*_args, **_kwargs):
            yield {"answer": "Half of the answer"}
            raise RuntimeError("provider exploded mid-stream")

        service, frames, _journal, persist_log = _run_generator(flask_app, gen)
        events = _data_frames("".join(frames))
        types = [e.get("type") for e in events]

        assert types[0] == "message_id"
        assert "answer" in types
        assert types[-1] == "error"
        assert types.count("error") == 1
        # No normal terminal ``end`` after the failure.
        assert "end" not in types

        error = events[-1]
        assert error["code"] == "server_error"
        assert "exploded" not in error["error"]

        # The WAL row was finalized exactly once, as failed, keeping the partial text.
        assert len(service.finalizes) == 1
        finalize = service.finalizes[0]
        assert finalize["message_id"] == _MSG_ID
        assert finalize["status"] == "failed"
        assert finalize["response"] == "Half of the answer"
        assert finalize["metadata"]["error_code"] == "server_error"
        assert isinstance(finalize["error"], RuntimeError)

        # The turn Logs row is written exactly once, at error level.
        assert persist_log.call_count == 1
        assert persist_log.call_args.kwargs["error"]
        assert "RuntimeError" in persist_log.call_args.kwargs["error"]

        # Cleanup ran: the stop flag for the row is cleared in ``finally``.
        assert service.cleared_stops == [_MSG_ID]

    def test_a_failure_after_partial_output_does_not_save_twice(self, flask_app):
        """The error handler finalizes; the normal completion path must not also run."""

        def gen(*_args, **_kwargs):
            yield {"answer": "partial one "}
            yield {"answer": "partial two"}
            raise ValueError("second-stage failure")

        service, frames, _journal, _log = _run_generator(flask_app, gen)
        assert len(service.finalizes) == 1
        assert service.finalizes[0]["status"] == "failed"
        assert "partial one partial two" in service.finalizes[0]["response"]
        assert _data_frames("".join(frames))[-1]["type"] == "error"


@pytest.mark.unit
class TestEscapedStreamExceptionTermination:
    def test_an_exception_escaping_after_the_first_frame_gets_one_terminal_error(
        self, stream_client, mock_processor
    ):
        """An escapee after the first frame (bypassing the generator's own handler) is still terminated."""

        def failing_stream(*_args, **_kwargs):
            yield f'data: {json.dumps({"type": "answer", "answer": "first chunk"})}\n\n'
            raise RuntimeError("escaped after the first byte")

        with patch(
            "docsgpt.api.answer.routes.stream.StreamResource.validate_request",
            return_value=None,
        ), patch(
            "docsgpt.api.answer.routes.stream.StreamResource.check_usage",
            return_value=None,
        ), patch(
            "docsgpt.api.answer.routes.stream.StreamResource.complete_stream",
            side_effect=failing_stream,
        ):
            resp = stream_client.post(
                "/stream",
                data=json.dumps({"question": "hi"}),
                content_type="application/json",
            )

        # Status is already 200 (the first frame was emitted); the guard turns
        # the escaped exception into exactly one curated terminal error frame.
        assert resp.status_code == 200
        events = _data_frames(resp.get_data(as_text=True))
        assert [event.get("type") for event in events] == ["answer", "error"]
        assert events[1]["code"] == "server_error"
        assert "escaped" not in events[1]["error"]


@pytest.mark.unit
class TestClientDisconnectContract:
    def test_disconnect_before_text_marks_the_row_aborted_and_journals_error(self, flask_app):
        """A gone client with no output: failed row + client_disconnect terminal journal."""
        gone = threading.Event()

        def gen(*_args, **_kwargs):
            yield {"metadata": {}}
            gone.set()
            yield {"metadata": {}}

        service, frames, terminal_journal, persist_log = _run_generator(
            flask_app, gen, client_gone=gone
        )

        assert gone.is_set()
        assert len(service.finalizes) == 1
        finalize = service.finalizes[0]
        assert finalize["status"] == "failed"
        assert finalize["metadata"]["error_code"] == "client_disconnect"

        # One terminal journal event so a reconnecting client stops tailing.
        assert len(terminal_journal) == 1
        _mid, _seq, event_type, payload = terminal_journal[0]
        assert event_type == "error"
        assert payload["code"] == "client_disconnect"

        # A dropped connection writes no Logs entry (the user's own Stop does).
        assert persist_log.call_count == 0
        # The generator returned: the driving loop finished instead of hanging.
        assert isinstance(frames, list)

    def test_disconnect_after_partial_text_keeps_and_finalizes_it_once(self, flask_app):
        """Partial answer on disconnect is saved complete, exactly once, with an end journal."""
        gone = threading.Event()

        def gen(*_args, **_kwargs):
            yield {"answer": "answer before drop"}
            gone.set()
            yield {"answer": "never rendered"}

        service, _frames, terminal_journal, _log = _run_generator(
            flask_app, gen, client_gone=gone
        )

        assert len(service.finalizes) == 1
        finalize = service.finalizes[0]
        assert finalize["status"] == "complete"
        assert finalize["response"] == "answer before drop"
        assert [(et, p.get("type")) for _m, _s, et, p in terminal_journal] == [("end", "end")]
        assert service.cleared_stops == [_MSG_ID]


# ---------------------------------------------------------------------------
# Real Postgres session records for the two stream phases
# ---------------------------------------------------------------------------


@contextmanager
def _pg_engine_patch(pg_engine, monkeypatch):
    """Point the app's session layer at the test engine (fresh cloned DB)."""
    monkeypatch.setattr("docsgpt.storage.db.session.get_engine", lambda: pg_engine)
    yield


def _pg_stream_client():
    from flask_restx import Api

    from docsgpt.api.answer.routes.stream import answer_ns

    app = Flask(__name__)
    api = Api(app)
    api.add_namespace(answer_ns)
    app.config["TESTING"] = True
    return app.test_client()


def _configure_pg_processor(processor: MagicMock, request_id: str) -> MagicMock:
    processor.decoded_token = {"sub": "acceptance-user"}
    processor.conversation_id = None
    processor.agent_config = {}
    processor.agent_id = None
    processor.is_shared_usage = False
    processor.shared_token = None
    processor.model_id = "gpt-4"
    processor.model_user_id = None
    processor.passthrough = None
    processor.workspace_team_id = None
    processor.request_id = request_id
    processor.setup_gate_passed = True
    processor.handoff_trace.return_value = None
    return processor


@pytest.mark.fresh_db
@pytest.mark.unit
class TestSessionRecordsInPostgres:
    def test_post_event_exception_persists_failed_message_and_journal(
        self, pg_engine, monkeypatch
    ):
        """End-to-end through ``/stream`` with real ConversationService + journal tables."""
        request_id = "req-pg-error-" + uuid.uuid4().hex
        client = _pg_stream_client()
        agent = MagicMock(name="pg-agent")
        agent.apply_input_guardrails = None
        agent.client_disconnected = None
        agent._get_truncated_tool_calls.return_value = []

        def gen(*_args, **_kwargs):
            yield {"answer": "Real partial answer"}
            raise RuntimeError("postgres-phase provider failure")

        agent.gen.side_effect = gen

        processor = MagicMock()
        _configure_pg_processor(processor, request_id)
        processor.build_agent.return_value = agent

        with _pg_engine_patch(pg_engine, monkeypatch), patch(
            "docsgpt.api.answer.routes.stream.StreamProcessor", return_value=processor
        ), patch(
            "docsgpt.api.answer.routes.stream.StreamResource.check_usage", return_value=None
        ), patch(
            "docsgpt.api.answer.routes.base.bind_background_turn", return_value=None
        ):
            resp = client.post(
                "/stream",
                data=json.dumps({"question": "What happened?", "visibility": "hidden"}),
                content_type="application/json",
            )

        # Post-event failure cannot change the committed 200/SSE status.
        assert resp.status_code == 200
        assert "text/event-stream" in resp.content_type
        body = resp.get_data(as_text=True)
        events = _data_frames(body)
        assert [e.get("type") for e in events][-1] == "error"
        assert sum(1 for e in events if e.get("type") == "error") == 1
        assert events[-1]["code"] == "server_error"

        message_id = next(
            e["message_id"] for e in events if e.get("type") == "message_id"
        )

        with pg_engine.connect() as conn:
            row = conn.execute(
                text(
                    "SELECT status, response, message_metadata, request_id "
                    "FROM conversation_messages WHERE id = CAST(:id AS uuid)"
                ),
                {"id": message_id},
            ).mappings().one()
            assert row["status"] == "failed"
            assert row["response"] == "Real partial answer"
            assert row["request_id"] == request_id
            metadata = row["message_metadata"]
            assert metadata["error_code"] == "server_error"
            # Raw provider exception text is not persisted as the user-facing error.
            assert "postgres-phase provider failure" not in metadata.get("error", "")

            journal_types = [
                r[0]
                for r in conn.execute(
                    text(
                        "SELECT event_type FROM message_events "
                        "WHERE message_id = CAST(:id AS uuid) ORDER BY sequence_no"
                    ),
                    {"id": message_id},
                ).all()
            ]
            assert journal_types[0] == "message_id"
            assert journal_types[-1] == "error"
            assert journal_types.count("error") == 1
            assert "end" not in journal_types

            logs = conn.execute(
                text(
                    "SELECT data->>'level' AS level, "
                    "data->>'request_id' AS request_id, data->>'error' AS error "
                    "FROM user_logs WHERE data->>'message_id' = :mid"
                ),
                {"mid": message_id},
            ).all()
            assert len(logs) == 1
            assert logs[0].level == "error"
            assert logs[0].request_id == request_id
            assert "RuntimeError" in (logs[0].error or "")

    def test_client_disconnect_persists_aborted_row_with_client_disconnect_code(
        self, pg_engine, monkeypatch, flask_app
    ):
        """Real DB row for the disconnect path: failed + client_disconnect metadata + journal."""
        from docsgpt.api.answer.routes.base import BaseAnswerResource

        request_id = "req-pg-disc-" + uuid.uuid4().hex
        gone = threading.Event()
        agent = MagicMock(name="pg-disc-agent")
        agent.apply_input_guardrails = None
        agent.client_disconnected = gone
        agent._get_truncated_tool_calls.return_value = []

        def gen(*_args, **_kwargs):
            yield {"metadata": {}}
            gone.set()
            yield {"metadata": {}}

        agent.gen.side_effect = gen

        with _pg_engine_patch(pg_engine, monkeypatch), flask_app.app_context(), patch(
            "docsgpt.api.answer.routes.base.bind_background_turn", return_value=None
        ), patch(
            "docsgpt.api.answer.routes.base.publish_user_event"
        ):
            resource = BaseAnswerResource()
            frames = list(
                resource.complete_stream(
                    question="q",
                    agent=agent,
                    conversation_id=None,
                    user_api_key=None,
                    decoded_token={"sub": "acceptance-user"},
                    should_persist=True,
                    visibility="hidden",
                    request_id=request_id,
                )
            )

        message_id = None
        for frame in frames:
            for event in _data_frames(frame):
                if event.get("type") == "message_id":
                    message_id = event["message_id"]
        assert message_id is not None

        with pg_engine.connect() as conn:
            row = conn.execute(
                text(
                    "SELECT status, message_metadata FROM conversation_messages "
                    "WHERE id = CAST(:id AS uuid)"
                ),
                {"id": message_id},
            ).mappings().one()
            assert row["status"] == "failed"
            assert row["message_metadata"]["error_code"] == "client_disconnect"

            terminal = conn.execute(
                text(
                    "SELECT event_type, payload->>'code' AS code FROM message_events "
                    "WHERE message_id = CAST(:id AS uuid) "
                    "ORDER BY sequence_no DESC LIMIT 1"
                ),
                {"id": message_id},
            ).mappings().one()
            assert terminal["event_type"] == "error"
            assert terminal["code"] == "client_disconnect"
