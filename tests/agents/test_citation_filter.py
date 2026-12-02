"""The answer output layer marks citations to sources the model never saw.

A ``[7]`` written when the turn authorized two sources must not reach the
client as a linkable citation: the chat would render a pill that opens a
source the model never read, or none at all. The output layer rewrites such a
number to ``[7](#cite-unverified-7)`` — the original text stays visible, the
marker says it could not be verified, and nothing is remapped to another
source. Numbers inside code, links and escapes are not citations and pass
through untouched, as do plain numbered lists (``1.`` never matched).
"""

from unittest.mock import Mock

import pytest

from docsgpt.agents.citation_filter import CitationStreamValidator
from docsgpt.agents.classic_agent import ClassicAgent


def _validator(count):
    """A validator plus the mutable box its authorized count reads."""
    box = {"count": count}
    return CitationStreamValidator(lambda: box["count"]), box


def _run(validator, *chunks):
    out = "".join(validator.feed(c) for c in chunks)
    return out + validator.flush()


@pytest.mark.unit
class TestCitationStreamValidator:
    def test_valid_citations_pass_through_unchanged(self):
        v, _ = _validator(2)
        assert _run(v, "See [1] and [2].") == "See [1] and [2]."

    def test_an_out_of_range_number_is_marked_unverified(self):
        v, _ = _validator(2)
        assert _run(v, "See [7].") == "See [7](#cite-unverified-7)."

    def test_zero_is_not_a_valid_citation(self):
        v, _ = _validator(2)
        assert _run(v, "See [0].") == "See [0](#cite-unverified-0)."

    def test_with_no_authorized_sources_every_number_is_unverified(self):
        v, _ = _validator(0)
        assert _run(v, "See [1].") == "See [1](#cite-unverified-1)."

    def test_a_fully_valid_group_is_left_alone(self):
        v, _ = _validator(3)
        assert _run(v, "See [1, 3].") == "See [1, 3]."

    def test_a_mixed_group_marks_only_the_invalid_number(self):
        v, _ = _validator(2)
        assert _run(v, "See [1, 7].") == "See [1], [7](#cite-unverified-7)."

    def test_an_invalid_number_is_never_remapped(self):
        # [7] must not silently become a link to source 2, the last one.
        v, _ = _validator(2)
        out = _run(v, "See [7].")
        assert "#cite-7" not in out
        assert "[2]" not in out

    def test_a_chunk_split_mid_bracket_validates_the_whole_token(self):
        v, _ = _validator(2)
        assert _run(v, "See [", "7", "] done.") == "See [7](#cite-unverified-7) done."

    def test_a_chunk_split_mid_number_joins_the_digits(self):
        v, _ = _validator(2)
        assert _run(v, "See [1", "2].") == "See [12](#cite-unverified-12)."

    def test_a_chunk_split_inside_a_group(self):
        v, _ = _validator(3)
        assert _run(v, "See [1,", " 3].") == "See [1, 3]."

    def test_a_source_added_mid_stream_counts_from_then_on(self):
        # A search tool appends to the registry between two rounds: the [3]
        # written before it ran had nothing to point at, the one after does.
        v, box = _validator(2)
        first = v.feed("[3] ")
        box["count"] = 3
        second = v.feed("[3]")
        second += v.flush()
        assert first == "[3](#cite-unverified-3) "
        assert second == "[3]"

    def test_a_complete_group_at_a_chunk_end_waits_for_the_next_character(self):
        # ``[1](`` would be a link, so a group at the buffer end is held.
        v, _ = _validator(1)
        assert v.feed("see [5]") == "see "
        assert v.flush() == "[5](#cite-unverified-5)"

    def test_an_unclosed_bracket_is_emitted_literally_on_flush(self):
        v, _ = _validator(2)
        assert _run(v, "trailing [7") == "trailing [7"

    def test_a_bracket_that_turns_out_not_to_be_a_citation_is_literal(self):
        v, _ = _validator(2)
        assert _run(v, "a [1,", " note] b") == "a [1, note] b"

    def test_a_fenced_code_block_is_not_scanned(self):
        v, _ = _validator(2)
        assert _run(v, "```python\nrow[7]\n[7]\n```") == "```python\nrow[7]\n[7]\n```"

    def test_a_fence_split_across_chunks_is_still_a_fence(self):
        v, _ = _validator(2)
        assert _run(v, "``", "`\n[7]\n`", "``") == "```\n[7]\n```"

    def test_a_tilde_fence_is_not_scanned(self):
        v, _ = _validator(2)
        assert _run(v, "~~~\n[7]\n~~~") == "~~~\n[7]\n~~~"

    def test_an_inline_code_span_is_not_scanned(self):
        v, _ = _validator(2)
        assert _run(v, "use `items[7]` here") == "use `items[7]` here"

    def test_an_inline_span_split_across_chunks(self):
        v, _ = _validator(2)
        assert _run(v, "use `ite", "ms[7]` here") == "use `items[7]` here"

    def test_citations_around_code_are_still_validated(self):
        v, _ = _validator(2)
        assert (
            _run(v, "Per [1], run:\n```js\na[7]\n```\nthen [7].")
            == "Per [1], run:\n```js\na[7]\n```\nthen [7](#cite-unverified-7)."
        )

    def test_an_escaped_bracket_is_not_a_citation(self):
        v, _ = _validator(2)
        assert _run(v, "see \\[7\\] here") == "see \\[7\\] here"

    def test_a_trailing_backslash_is_held_then_emitted(self):
        v, _ = _validator(2)
        assert v.feed("a\\") == "a"
        assert v.flush() == "\\"

    def test_a_link_is_not_a_citation(self):
        v, _ = _validator(2)
        assert _run(v, "see [7](https://x.test) ok") == "see [7](https://x.test) ok"

    def test_an_image_is_not_a_citation(self):
        v, _ = _validator(2)
        assert _run(v, "![7](https://x.test/i.png)") == "![7](https://x.test/i.png)"

    def test_a_link_definition_is_not_a_citation(self):
        v, _ = _validator(2)
        assert _run(v, "[7]: https://x.test\nsee [7]") == "[7]: https://x.test\nsee [7](#cite-unverified-7)"

    def test_a_numbered_list_is_not_a_citation(self):
        v, _ = _validator(2)
        assert _run(v, "1. first\n2. second") == "1. first\n2. second"


def _two_docs():
    return [
        {"text": "alpha", "title": "a.pdf", "source": "a.pdf"},
        {"text": "beta", "title": "b.pdf", "source": "b.pdf"},
    ]


@pytest.fixture
def _no_tools(monkeypatch):
    monkeypatch.setattr(
        "docsgpt.agents.tool_executor.ToolExecutor.get_tools", lambda self: {}
    )


@pytest.mark.unit
class TestAnswerOutputCitationValidation:
    """Fixed model snippet, two retrieved hits, one out-of-range number."""

    def _agent(self, agent_base_params, docs):
        agent = ClassicAgent(**agent_base_params)
        agent.retrieved_docs = docs
        return agent

    def _stream(self, agent, chunks):
        agent.llm.gen_stream = Mock(return_value=iter(chunks))
        agent.llm_handler.process_message_flow = Mock(
            side_effect=lambda *a, **k: iter(chunks)
        )
        return list(agent._gen_inner("q", Mock(stacks=[])))

    def test_out_of_range_citation_is_marked_and_sources_stay_put(
        self,
        agent_base_params,
        mock_llm_creator,
        mock_llm_handler_creator,
        _no_tools,
    ):
        agent = self._agent(agent_base_params, _two_docs())
        results = self._stream(agent, ["Alpha [1] beta [2] gamma [7]."])

        answer = "".join(r["answer"] for r in results if "answer" in r)
        assert answer == "Alpha [1] beta [2] gamma [7](#cite-unverified-7)."
        sources = [r["sources"] for r in results if "sources" in r]
        assert len(sources) == 1
        assert [d["title"] for d in sources[0]] == ["a.pdf", "b.pdf"]

    def test_a_chunk_split_mid_citation_marks_the_same_text(
        self,
        agent_base_params,
        mock_llm_creator,
        mock_llm_handler_creator,
        _no_tools,
    ):
        agent = self._agent(agent_base_params, _two_docs())
        chunks = ["Alpha [", "1] beta [", "7", "]."]
        results = self._stream(agent, chunks)

        answer = "".join(r["answer"] for r in results if "answer" in r)
        assert answer == "Alpha [1] beta [7](#cite-unverified-7)."

    def test_a_tool_hit_added_mid_stream_becomes_citable(
        self,
        agent_base_params,
        mock_llm_creator,
        mock_llm_handler_creator,
        _no_tools,
    ):
        agent = self._agent(agent_base_params, _two_docs())

        def flow(*args, **kwargs):
            yield "Before [3]. "
            # The search tool ran between rounds and appended its hit.
            agent.tool_executor.citation_registry.append(
                {"text": "gamma", "title": "c.pdf", "source": "c.pdf"}
            )
            yield "After [3]."

        agent.llm.gen_stream = Mock(return_value=iter(["unused"]))
        agent.llm_handler.process_message_flow = Mock(side_effect=flow)
        results = list(agent._gen_inner("q", Mock(stacks=[])))

        answer = "".join(r["answer"] for r in results if "answer" in r)
        assert answer == "Before [3](#cite-unverified-3). After [3]."

    def test_a_complete_response_string_is_validated(
        self, agent_base_params, mock_llm_creator, mock_llm_handler_creator
    ):
        agent = self._agent(agent_base_params, _two_docs())
        agent.tool_executor.citation_registry = list(agent.retrieved_docs)

        results = list(agent._handle_response("See [7].", {}, [], Mock(stacks=[])))

        assert [r["answer"] for r in results] == ["See [7](#cite-unverified-7)."]

    def test_without_a_registry_the_text_is_untouched(
        self, agent_base_params, mock_llm_creator, mock_llm_handler_creator
    ):
        # ResearchAgent-style: no shared numbering, nothing to validate against.
        agent = self._agent(agent_base_params, _two_docs())
        agent.tool_executor.citation_registry = None

        results = list(agent._handle_response("See [7].", {}, [], Mock(stacks=[])))

        assert [r["answer"] for r in results] == ["See [7]."]

    def test_structured_output_is_not_treated_as_prose(
        self, agent_base_params, mock_llm_creator, mock_llm_handler_creator
    ):
        agent = self._agent(agent_base_params, _two_docs())
        agent.tool_executor.citation_registry = list(agent.retrieved_docs)
        agent._handle_response_events = lambda *a: iter(
            [{"answer": '{"refs": [7]}', "structured": True, "schema": {}}]
        )

        results = list(agent._handle_response(None, {}, [], Mock(stacks=[])))

        assert results == [{"answer": '{"refs": [7]}', "structured": True, "schema": {}}]

    def test_non_answer_events_pass_through(
        self, agent_base_params, mock_llm_creator, mock_llm_handler_creator
    ):
        agent = self._agent(agent_base_params, _two_docs())
        agent.tool_executor.citation_registry = list(agent.retrieved_docs)
        agent._handle_response_events = lambda *a: iter(
            [{"type": "tool_call", "data": {}}, {"answer": "ok [9]"}]
        )

        results = list(agent._handle_response(None, {}, [], Mock(stacks=[])))

        assert results[0] == {"type": "tool_call", "data": {}}
        answer = "".join(r["answer"] for r in results[1:])
        assert answer == "ok [9](#cite-unverified-9)"
