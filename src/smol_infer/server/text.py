"""Turn a request's tokens into text as they arrive."""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator, Mapping, Sequence
from typing import Literal, NamedTuple

from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream
from transformers import PreTrainedTokenizerBase

type Section = Literal["header", "text", "thinking", "tool_call"]

# Inkling 2 divides a reply into messages, each with a header that can name a tool.
# These special tokens start the sections named here.
_SECTION_TOKENS: dict[str, Section] = {
    "<|message_model|>": "header",
    "<|content_text|>": "text",
    "<|content_thinking|>": "thinking",
    "<|content_invoke_tool_json|>": "tool_call",
    "<|end_message|>": "header",
}


def find_section_tokens(tokenizer: PreTrainedTokenizerBase) -> dict[int, Section]:
    """Return which tokens start which section of a reply, if the model has any."""
    token_ids = tokenizer.get_added_vocab()
    if not _SECTION_TOKENS.keys() <= token_ids.keys():
        return {}
    return {token_ids[token]: section for token, section in _SECTION_TOKENS.items()}


class Piece(NamedTuple):
    """Some text or thinking of a reply, or all of one tool call."""

    section: Section
    text: str
    # Of a tool call: the name in its header, and how many came before it.
    name: str = ""
    index: int = 0


class StopStrings:
    """Cut streamed text before the first occurrence of any stop string."""

    def __init__(self, stops: Sequence[str]) -> None:
        self._stops = stops
        # Text that may turn out to be the start of a stop string.
        self._held = ""

    def feed(self, text: str) -> tuple[str, bool]:
        """Return the text that is safe to publish, and whether a stop was found."""
        text = self._held + text
        found = [index for stop in self._stops if (index := text.find(stop)) >= 0]
        if found:
            self._held = ""
            return text[: min(found)], True
        held = max(
            (
                length
                for stop in self._stops
                for length in range(1, min(len(stop), len(text) + 1))
                if text.endswith(stop[:length])
            ),
            default=0,
        )
        cut = len(text) - held
        self._held = text[cut:]
        return text[:cut], False

    def flush(self) -> str:
        """Return the held text once no more can follow."""
        text, self._held = self._held, ""
        return text


class TextStream:
    """Decode one request's tokens, and record why and after how many it ended.

    ``section_tokens`` come from :func:`find_section_tokens`; without any, all is
    text. Stop strings only apply to text. ``num_tokens`` and ``finish_reason`` are
    final once :meth:`pieces` ends.
    """

    def __init__(
        self,
        tokenizer: Tokenizer,
        prompt_token_ids: Sequence[int],
        stop_token_ids: frozenset[int],
        stops: Sequence[str],
        section_tokens: Mapping[int, Section] | None = None,
    ) -> None:
        self._tokenizer = tokenizer
        self._section_tokens = section_tokens or {}
        # Some tokenizers strip a leading space, so decode as a continuation.
        self._decoder = DecodeStream(
            ids=list(prompt_token_ids), skip_special_tokens=True
        )
        self._stop_token_ids = stop_token_ids
        self._stops = StopStrings(stops)
        self.num_tokens = 0
        self.finish_reason: Literal["stop", "length", "tool_calls"] = "length"

    async def pieces(self, tokens: AsyncIterator[int]) -> AsyncGenerator[Piece]:
        """Yield nonempty pieces. The caller closes ``tokens``."""
        section: Section = "text"
        name = call = ""
        num_calls = 0
        async for token in tokens:
            self.num_tokens += 1
            if token in self._stop_token_ids:
                self.finish_reason = "tool_calls" if num_calls else "stop"
                break
            if (following := self._section_tokens.get(token)) is not None:
                if text := self._stops.flush():
                    yield Piece("text", text)
                if section == "tool_call":
                    yield Piece("tool_call", call, name, num_calls)
                    num_calls += 1
                if following == "header":
                    name = ""
                section, call = following, ""
                continue
            # None while a character is incomplete.
            decoded = self._decoder.step(self._tokenizer, token)
            if not decoded:
                continue
            if section == "header":
                name += decoded
            elif section == "tool_call":
                call += decoded
            elif section == "thinking":
                yield Piece("thinking", decoded)
            else:
                text, stopped = self._stops.feed(decoded)
                if text:
                    yield Piece("text", text)
                if stopped:
                    self.finish_reason = "stop"
                    return
        if text := self._stops.flush():
            yield Piece("text", text)
