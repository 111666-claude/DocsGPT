import logging
import threading
import traceback
import uuid
from typing import Any, Dict, Generator, List, Optional

from flask import jsonify, make_response, request, Response
from flask_restx import fields, Resource
from werkzeug.exceptions import HTTPException

from docsgpt.agents.context_overflow import ContextOverflowError
from docsgpt.api import api

from docsgpt.api.answer.routes.base import answer_ns, BaseAnswerResource, UsageRefused

from docsgpt.api.answer.services.continuation_service import (
    NOT_PENDING_CODE,
    NOT_PENDING_MESSAGE,
    RESUME_IN_PROGRESS_MESSAGE,
    ContinuationNotPendingError,
    InvalidToolActionsError,
    ResumeInProgressError,
)
from docsgpt.api.answer.services.persistence_policy import resolve_persistence
from docsgpt.api.owner_pause import AgentPausedError
from docsgpt.api.answer.services.stream_processor import (
    ChatWorkspaceError,
    StreamProcessor,
    UnfinishedWorkflowError,
    flush_trace_after_request,
)
from docsgpt.error import bounded_error_text, user_facing_error
from docsgpt.streaming.event_replay import sse_json
from docsgpt.storage.db.repositories.conversations import ConversationsRepository
from docsgpt.storage.db.repositories.person_requests import PersonRequestsRepository
from docsgpt.storage.db.session import db_readonly
from docsgpt.streaming.sse_keepalive import with_sse_keepalive

logger = logging.getLogger(__name__)

#: The code of a refused edit or retry that would delete a turn waiting for a person.
REQUEST_OPEN_CODE = "request_open"
#: The code of an edit or retry refused because its open requests could not be checked; it may be sent again.
REQUEST_CHECK_FAILED_CODE = "request_check_failed"
#: Machine-readable code for an unhandled server fault before the first SSE byte.
PRE_FIRST_BYTE_SERVER_CODE = "server_error"


class OpenRequestCheckError(Exception):
    """The open requests an edit would delete could not be looked up, so the edit may not go ahead."""


def pre_first_byte_server_error_response(
    error: BaseException, *, request_id: Optional[str] = None
) -> Response:
    """Build the 5xx response for an unhandled fault before the stream's first byte.

    While the route is still setting the request up, the HTTP status is still
    ours to choose. Request-parsing failures and every known refusal have their
    own handlers (4xx/409/403/503); anything reaching this helper is an
    unexpected server fault. The old generic handler answered it with HTTP 400
    and a bare "Unknown error occurred", which made clients and operators read
    a server bug as a bad request parameter.

    The body is one terminal SSE ``error`` frame with a curated message (never
    the raw exception, which can echo request payloads) and a fresh
    ``error_id``. The same id goes on the ``X-Error-Id`` header and the ERROR
    log with the full traceback, so a support report ties the client-visible
    failure to the exact server record; ``request_id`` links the trace/WAL row
    when the processor already minted one.

    Args:
        error: The unhandled exception.
        request_id: The turn's request id once the processor minted one.

    Returns:
        A 500 ``text/event-stream`` response carrying one error frame.
    """
    error_id = uuid.uuid4().hex
    logger.exception(
        "/stream unhandled server error before the first SSE byte: "
        "error_id=%s request_id=%s error=%s",
        error_id,
        request_id or "-",
        bounded_error_text(error),
        extra={"error_id": error_id, "request_id": request_id, "error": str(error)},
    )
    public = user_facing_error(error, surface="chat")
    payload: Dict[str, Any] = {
        "type": "error",
        "error": public.message,
        "code": public.code or PRE_FIRST_BYTE_SERVER_CODE,
        "error_id": error_id,
    }
    if request_id:
        payload["request_id"] = request_id
    return Response(
        f"data: {sse_json(payload)}\n\n",
        status=500,
        mimetype="text/event-stream",
        headers={"X-Error-Id": error_id, "Cache-Control": "no-cache"},
    )


def terminate_stream_on_error(
    stream: Generator[str, None, None],
) -> Generator[str, None, None]:
    """Guarantee one terminal SSE error frame if a stream fails after its status is committed.

    The route's 200 + ``text/event-stream`` status and headers are sent before
    the generator is iterated, so an exception escaping the inner stream (or the
    keepalive pump) can no longer change the HTTP status. Without this wrapper
    such an escape would abort the WSGI iterator and leave the client with a
    truncated connection and no terminal event. The normal ``complete_stream``
    failure path already emits its own curated ``error`` frame and returns, so
    this only catches what escapes that handling; it never emits a second error
    for a handled turn.

    ``GeneratorExit`` (the server/client closing the iterator on disconnect)
    is re-raised without emitting anything: yielding during close is illegal and
    the abort/save cleanup inside ``complete_stream`` owns that path.

    Args:
        stream: The framed SSE generator (typically the keepalive-wrapped
            ``complete_stream``).

    Yields:
        The upstream frames, followed by one terminal ``error`` frame when the
        stream raises.
    """
    try:
        yield from stream
    except GeneratorExit:
        raise
    except Exception as error:
        logger.exception(
            "/stream: unhandled exception escaped the stream after the first byte; "
            "emitting a terminal error frame"
        )
        public = user_facing_error(error, surface="chat")
        payload: Dict[str, Any] = {
            "type": "error",
            "error": public.message,
            "code": public.code or PRE_FIRST_BYTE_SERVER_CODE,
        }
        yield f"data: {sse_json(payload)}\n\n"


def is_message_position(index: Any) -> bool:
    """Whether ``index`` names a message position: a non-negative int, and not a bool.

    Args:
        index: The request's ``index`` value.

    Returns:
        True for a position an edit or retry may start at.
    """
    return isinstance(index, int) and not isinstance(index, bool) and index >= 0


def open_requests_an_edit_deletes(conversation_id: Optional[str], user_id: Optional[str], index: Any) -> List[str]:
    """The open person requests an edit or retry at ``index`` would delete the turns of.

    Such a request would stay open in Activity while its turn is gone, and its answer would land in a
    rewritten chat. Nothing else refuses the deletion, so a lookup that fails refuses the edit too.

    Args:
        conversation_id: The chat edited.
        user_id: The caller; a chat they can't read finds nothing.
        index: The first message position the edit replaces.

    Returns:
        The open requests' ids; empty when the edit may go ahead.

    Raises:
        OpenRequestCheckError: The lookup failed.
    """
    if not conversation_id or not user_id or not is_message_position(index):
        return []
    try:
        with db_readonly() as conn:
            conversation = ConversationsRepository(conn).get_any(str(conversation_id), user_id)
            if conversation is None:
                return []
            return PersonRequestsRepository(conn).open_in_conversation_from(str(conversation["id"]), index)
    except Exception as error:
        logger.warning("Could not check chat %s for open requests before an edit", conversation_id, exc_info=True)
        raise OpenRequestCheckError() from error


@answer_ns.route("/stream")
class StreamResource(Resource, BaseAnswerResource):
    def __init__(self, *args, **kwargs):
        Resource.__init__(self, *args, **kwargs)
        BaseAnswerResource.__init__(self)

    stream_model = answer_ns.model(
        "StreamModel",
        {
            "question": fields.String(
                required=True, description="Question to be asked"
            ),
            "history": fields.List(
                fields.String,
                required=False,
                description="Conversation history (only for new conversations)",
            ),
            "conversation_id": fields.String(
                required=False,
                description="Existing conversation ID (loads history)",
            ),
            "prompt_id": fields.String(
                required=False, default="default", description="Prompt ID"
            ),
            "chunks": fields.Integer(
                required=False, default=6, description="Number of chunks"
            ),
            "retriever": fields.String(required=False, description="Retriever type"),
            "api_key": fields.String(required=False, description="API key"),
            "agent_id": fields.String(required=False, description="Agent ID"),
            "active_docs": fields.String(
                required=False, description="Active documents"
            ),
            "active_folders": fields.List(
                fields.String,
                required=False,
                description=(
                    "Agentless chats only: the caller's own source folders to search as a whole, every source "
                    "filed in them (subfolders included), unioned with active_docs. Ignored when an agent answers"
                ),
            ),
            "isNoneDoc": fields.Boolean(
                required=False, description="Flag indicating if no document is used"
            ),
            "index": fields.Integer(
                required=False, description="Index of the query to update"
            ),
            "save_conversation": fields.Boolean(
                required=False,
                description=(
                    "Deprecated, no effect: conversations always persist. "
                    "Use `visibility` to control sidebar listing."
                ),
            ),
            "visibility": fields.String(
                required=False,
                default="hidden",
                description=(
                    "'listed' shows the conversation in the owner's sidebar; "
                    "any other value (or omitting it) persists it hidden."
                ),
            ),
            "model_id": fields.String(
                required=False,
                description="Model ID to use for this request",
            ),
            "attachments": fields.List(
                fields.String, required=False, description="List of attachment IDs"
            ),
            "passthrough": fields.Raw(
                required=False,
                description="Dynamic parameters to inject into prompt template",
            ),
            "capabilities": fields.List(
                fields.String,
                required=False,
                description=(
                    "What this client can render. 'forms': the assistant may ask clarifying questions "
                    "(ask_user), which pause the turn on an awaiting_answer tool call carrying `message` and "
                    "`questions`; resume it with tool_actions [{call_id, answer}] or [{call_id, skipped: true}]. "
                    "Optional and not enforced: unknown values are ignored, and without 'forms' the assistant "
                    "never asks and answers as usual."
                ),
            ),
        },
    )

    @api.expect(stream_model)
    @api.doc(description="Stream a response based on the question and retriever")
    def post(self):
        # The processor is created inside the guarded region so a failure while
        # constructing it is also classified by phase (5xx before any byte).
        processor: Optional[StreamProcessor] = None
        # Set by the keepalive wrapper when the WSGI consumer goes away before
        # the stream ends; the emit loop polls the agent's event and runs the
        # abort/save cleanup instead of draining into a dead socket.
        client_gone = threading.Event()
        try:
            data = request.get_json()
            if error := self.validate_request(data, "index" in data):
                return error
            # An edit or retry deletes the messages from ``index`` on: a value that is no position (``true``
            # would truncate after message 0) is refused before anything reads or writes the chat.
            if data.get("index") is not None and not is_message_position(data["index"]):
                return make_response(
                    jsonify({"success": False, "message": "index must be a non-negative integer"}), 400
                )
            decoded_token = getattr(request, "decoded_token", None)
            processor = StreamProcessor(data, decoded_token, trace_source="stream")
            flush_trace_after_request(processor)

            # ---- Continuation mode ----
            if data.get("tool_actions"):
                (
                    agent,
                    messages,
                    tools_dict,
                    pending_tool_calls,
                    tool_actions,
                    reasoning_content,
                ) = processor.resume_from_tool_actions(
                    data["tool_actions"], data["conversation_id"]
                )
                if not processor.decoded_token:
                    return Response(
                        self.error_stream_generate("Unauthorized"),
                        status=401,
                        mimetype="text/event-stream",
                    )
                if agent is not None:
                    agent.client_disconnected = client_gone
                if error := self.check_usage_on_resume(
                    processor, data["conversation_id"]
                ):
                    return error
                return Response(
                    terminate_stream_on_error(
                        with_sse_keepalive(
                            self.complete_stream(
                                question="",
                                agent=agent,
                                conversation_id=processor.conversation_id,
                                user_api_key=processor.agent_config.get("user_api_key"),
                                decoded_token=processor.decoded_token,
                                agent_id=processor.agent_id,
                                model_id=processor.model_id,
                                model_user_id=processor.model_user_id,
                                trace=processor.handoff_trace(),
                                passthrough=processor.passthrough,
                                _continuation={
                                    "messages": messages,
                                    "tools_dict": tools_dict,
                                    "pending_tool_calls": pending_tool_calls,
                                    "tool_actions": tool_actions,
                                    "reserved_message_id": processor.reserved_message_id,
                                    "request_id": processor.request_id,
                                    "reasoning_content": reasoning_content,
                                    "prior_tool_calls": processor.prior_tool_calls,
                                    "prior_turn": processor.prior_turn,
                                },
                            ),
                            on_disconnect=client_gone.set,
                        )
                    ),
                    mimetype="text/event-stream",
                )

            # ---- Normal mode ----
            # Limits are checked as soon as the caller and agent are known,
            # before setup reaches a model.
            processor.setup_gate = self.setup_gate
            agent = processor.build_agent(data["question"])
            if not processor.decoded_token:
                return Response(
                    self.error_stream_generate("Unauthorized"),
                    status=401,
                    mimetype="text/event-stream",
                )
            if agent is not None:
                agent.client_disconnected = client_gone
            try:
                open_requests = open_requests_an_edit_deletes(
                    processor.conversation_id, processor.decoded_token.get("sub"), data.get("index")
                )
            except OpenRequestCheckError:
                return Response(
                    self.error_stream_generate(
                        "Could not check this chat for requests waiting for a person. Try again.",
                        code=REQUEST_CHECK_FAILED_CODE,
                    ),
                    status=503,
                    mimetype="text/event-stream",
                )
            if open_requests:
                return Response(
                    self.error_stream_generate(
                        "This chat waits for a person's answer. Earlier messages can be edited once the "
                        "request is answered or cancelled.",
                        code=REQUEST_OPEN_CODE,
                    ),
                    status=409,
                    mimetype="text/event-stream",
                )

            if processor.setup_gate_passed is not True and (
                error := self.check_usage(
                    processor.agent_config,
                    processor.decoded_token,
                    agent_id=processor.agent_id,
                )
            ):
                return error
            should_persist, visibility = resolve_persistence(
                visibility_flag=data.get("visibility"),
                persist_flag=data.get("persist"),
            )
            return Response(
                terminate_stream_on_error(
                    with_sse_keepalive(
                        self.complete_stream(
                            question=data["question"],
                            agent=agent,
                            conversation_id=processor.conversation_id,
                            user_api_key=processor.agent_config.get("user_api_key"),
                            decoded_token=processor.decoded_token,
                            isNoneDoc=data.get("isNoneDoc"),
                            index=data.get("index"),
                            should_persist=should_persist,
                            visibility=visibility,
                            attachment_ids=data.get("attachments", []),
                            agent_id=processor.agent_id,
                            is_shared_usage=processor.is_shared_usage,
                            shared_token=processor.shared_token,
                            model_id=processor.model_id,
                            model_user_id=processor.model_user_id,
                            request_id=processor.request_id,
                            trace=processor.handoff_trace(),
                            passthrough=processor.passthrough,
                            workspace_team_id=processor.workspace_team_id,
                        ),
                        on_disconnect=client_gone.set,
                    )
                ),
                mimetype="text/event-stream",
            )
        except HTTPException as http_error:
            # Request parsing / framework client errors (malformed JSON, wrong
            # content type): the request itself is wrong, so keep the HTTP status
            # the framework assigned (400/415/...) instead of turning it into a
            # server fault or the old generic 400 "Unknown error".
            logger.info("/stream rejected a request the framework could not parse: %s", http_error)
            return make_response(
                jsonify(
                    {
                        "success": False,
                        "message": http_error.description or http_error.name,
                    }
                ),
                http_error.code or 400,
            )
        except UsageRefused as refused:
            # A limit used up, found before setup reached a model.
            return refused.response
        except ContextOverflowError as e:
            # Caught ahead of ``ValueError`` (its base class): a turn too big
            # for the window is not a malformed body.
            logger.info("/stream - turn does not fit the context window: %s", bounded_error_text(e))
            return Response(
                self.curated_error_stream_generate(e),
                status=400,
                mimetype="text/event-stream",
            )
        except UnfinishedWorkflowError as e:
            # A draft workflow agent whose stored graph isn't finished. Nothing ran.
            return Response(
                self.error_stream_generate(e.message, code=e.code),
                status=400,
                mimetype="text/event-stream",
            )
        except AgentPausedError as e:
            # The agent's owner is deactivated: its link and key are paused. Nothing ran.
            return Response(
                self.error_stream_generate(e.message, code=e.code),
                status=403,
                mimetype="text/event-stream",
            )
        except ChatWorkspaceError as e:
            # A team the caller is not in, or an agent from another workspace. Nothing ran.
            return Response(
                self.error_stream_generate(e.message, code=e.code),
                status=e.status,
                mimetype="text/event-stream",
            )
        except ContinuationNotPendingError:
            # A decision for a pause that is over: decided already, moved past
            # by a new turn, or expired (a stale tab). Nothing ran; the code
            # lets the chat reload the turn instead of showing a failure.
            logger.info(
                "/stream - tool actions for a pause no longer pending in conversation %s",
                data.get("conversation_id"),
            )
            return Response(
                self.error_stream_generate(NOT_PENDING_MESSAGE, code=NOT_PENDING_CODE),
                status=409,
                mimetype="text/event-stream",
            )
        except InvalidToolActionsError as e:
            # Actions that don't fit the calls the pause waits on (a decision
            # for a question, say). Nothing ran and the pause still waits.
            # Caught ahead of ``ValueError`` (its base class), so the client
            # reads what is wrong instead of "Malformed request body".
            logger.info(
                "/stream - tool actions refused for conversation %s: %s",
                data.get("conversation_id"),
                e.message,
            )
            return Response(
                self.error_stream_generate(e.message, code=e.code),
                status=400,
                mimetype="text/event-stream",
            )
        except ResumeInProgressError as e:
            # Another request already owns this conversation's continuation
            # claim — an expected concurrency outcome, not a bad request. It
            # must be caught ahead of ``ValueError`` (its base class), or it
            # lands in the handler below and is reported to the user as a
            # malformed body while filling the ERROR channel with tracebacks.
            # ``/v1/chat/completions`` has answered 409 for this since
            # 2026-07-13; this is the same contract on the primary route.
            logger.warning(
                "/stream - resume already in progress for conversation %s",
                data.get("conversation_id"),
                extra={"error": str(e)},
            )
            return Response(
                self.error_stream_generate(RESUME_IN_PROGRESS_MESSAGE),
                status=409,
                mimetype="text/event-stream",
            )
        except ValueError as e:
            message = "Malformed request body"
            logger.error(
                f"/stream - error: {message} - specific error: {str(e)} - traceback: {traceback.format_exc()}",
                extra={"error": str(e), "traceback": traceback.format_exc()},
            )
            return Response(
                self.error_stream_generate(message),
                status=400,
                mimetype="text/event-stream",
            )
        except Exception as e:
            # Every handler above is a known, classified refusal. What remains is
            # an unhandled server fault in the route's setup phase — before the
            # Response (and its first SSE byte) is returned — so it is a 5xx with
            # a traceable id, not the 400 the old generic bucket returned.
            # Exceptions raised inside the streaming generator after the first
            # event are handled by ``complete_stream``'s own terminal-error
            # path; the HTTP status is already 200 by then and cannot change.
            return pre_first_byte_server_error_response(
                e, request_id=getattr(processor, "request_id", None)
            )
