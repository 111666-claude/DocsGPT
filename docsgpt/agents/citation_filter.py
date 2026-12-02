"""Validate ``[n]`` citations in the answer stream against authorized sources.

The model may write a citation number no source of this turn backs — a
hallucinated ``[7]`` when two documents went into its context, or a ``[3]``
written before a search tool added the third source. The client links every
in-range ``[n]`` to a source card, so an out-of-range number either renders as
a dead pill or, worse, gets read as pointing at a source it never named.

:class:`CitationStreamValidator` sits on the answer output path and rewrites
each invalid number to ``[n](#cite-unverified-n)``: the original text stays
visible, the marker link lets the client render it as unverified rather than
as a source, and the number is never remapped to another source. Numbers are
checked against the count of sources actually in the model's context *at the
moment the text goes out*, so a source a search tool adds mid-stream becomes
citable from then on and no earlier.

The stream may cut a token anywhere, so the validator holds back a trailing
``[``-fragment (and a complete group, whose following character decides
whether it is a link) until the rest arrives. Fenced code blocks, inline code
spans, escaped brackets, links and link definitions are not citations and
pass through byte-for-byte; a plain numbered list (``1.``) never matches.
"""

from __future__ import annotations

import re
from typing import Callable, List, Optional, Tuple

#: The scheme of the marker link an invalid citation is rewritten to. The
#: client renders it as an unverified citation instead of a source link.
UNVERIFIED_CITATION_SCHEME = "#cite-unverified-"

_CITATION_GROUP = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
# A tail that could still grow into a citation group: ``[``, ``[1,`` ...
_PARTIAL_GROUP = re.compile(r"\[[\d,\s]*$")


def mark_unverified(n: int) -> str:
    """The marker an out-of-range citation number is rewritten to."""
    return f"[{n}]({UNVERIFIED_CITATION_SCHEME}{n})"


class CitationStreamValidator:
    """Release answer text once every ``[n]`` in it is decided.

    Args:
        authorized_count: Returns how many sources the model may cite right
            now (the shared registry's length). Read lazily per group, so
            sources a tool adds mid-stream count from then on.
    """

    def __init__(self, authorized_count: Callable[[], int]):
        self._authorized_count = authorized_count
        self._pending = ""
        self._line_start = True
        self._fence: Optional[Tuple[str, int]] = None  # (char, run length)
        self._span = 0  # backtick run length of the open inline code span

    def feed(self, text: str) -> str:
        """Absorb a chunk; return whatever is decided and safe to emit."""
        if not text:
            return ""
        self._pending += text
        return self._drain(final=False)

    def flush(self) -> str:
        """Release the held tail at end of stream, decided as final."""
        out = self._drain(final=True)
        self._pending = ""
        return out

    @staticmethod
    def _run_length(text: str, i: int, ch: str) -> int:
        run = 0
        while i + run < len(text) and text[i + run] == ch:
            run += 1
        return run

    def _drain(self, final: bool) -> str:
        """Emit the decided prefix of the pending buffer, hold the rest.

        Args:
            final: ``True`` at end of stream: nothing more arrives, so a held
                tail is decided as-is instead of waiting for its next character.

        Returns:
            str: Text safe to release; the undecided tail stays buffered.
        """
        text = self._pending
        n = len(text)
        out: List[str] = []
        i = 0
        while i < n:
            ch = text[i]
            if ch == "\n":
                self._line_start = True
                out.append(ch)
                i += 1
                continue
            if self._line_start and ch in " \t":
                out.append(ch)
                i += 1
                continue
            if self._line_start and self._span == 0 and ch in "`~":
                run = self._run_length(text, i, ch)
                if run >= 3:
                    if self._fence is None:
                        self._fence = (ch, run)
                    elif ch == self._fence[0] and run >= self._fence[1]:
                        self._fence = None
                    # A different fence char inside a fence is content.
                    out.append(text[i : i + run])
                    i += run
                    self._line_start = False
                    continue
            if self._fence is not None:
                self._line_start = False
                out.append(ch)
                i += 1
                continue
            if ch == "`":
                run = self._run_length(text, i, ch)
                if self._span == 0:
                    self._span = run
                elif run == self._span:
                    self._span = 0
                out.append(text[i : i + run])
                i += run
                self._line_start = False
                continue
            if self._span:
                self._line_start = False
                out.append(ch)
                i += 1
                continue
            if ch == "\\":
                if i + 1 >= n and not final:
                    break  # The next character decides what this escapes.
                take = 2 if i + 1 < n else 1
                out.append(text[i : i + take])
                i += take
                self._line_start = False
                continue
            if ch == "[":
                decided = self._group(text, i, n, final)
                if decided is None:
                    break  # Hold from the '[': the group is still arriving.
                replacement, end = decided
                out.append(replacement)
                i = end
                self._line_start = False
                continue
            self._line_start = False
            out.append(ch)
            i += 1
        self._pending = text[i:]
        return "".join(out)

    def _group(
        self, text: str, i: int, n: int, final: bool
    ) -> Optional[Tuple[str, int]]:
        """Decide the bracketed token at ``i``, or ``None`` to keep holding."""
        match = _CITATION_GROUP.match(text, i)
        if match is None:
            if not final and _PARTIAL_GROUP.match(text, i):
                return None
            # Not a citation at all: the '[' is literal text.
            return "[", i + 1
        end = match.end()
        if end >= n and not final:
            return None  # The next character decides: link, definition, citation.
        following = text[end] if end < n else ""
        if following and following in "([":
            # Link text (``[1](url)``, ``[1][ref]``): not a citation marker.
            return match.group(0), end
        if following == ":" and self._line_start:
            # A link definition, ``[1]: url``.
            return match.group(0), end
        return self._validate_group(match.group(0), match.group(1)), end

    def _validate_group(self, matched: str, numbers: str) -> str:
        """Rewrite the invalid numbers of a citation group, keep the valid.

        A group where every number is authorized goes out byte-for-byte; one
        with an invalid number is rewritten number by number — valid numbers
        stay bare ``[n]`` for the client to link, invalid ones get the
        unverified marker and are never remapped to another source.
        """
        count = self._authorized_count()
        parts: List[str] = []
        invalid = False
        for token in numbers.split(","):
            n = int(token)
            if 1 <= n <= count:
                parts.append(f"[{n}]")
            else:
                parts.append(mark_unverified(n))
                invalid = True
        if not invalid:
            return matched
        return ", ".join(parts)
