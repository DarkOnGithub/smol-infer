"""Turn a request's tokens into text as they arrive."""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator, Mapping, Sequence
from typing import Literal, NamedTuple

from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream
from transformers import PreTrainedTokenizerBase

from smol_infer.server.tool_calls import (
    GEMMA_QUOTE,
    GemmaCall,
    InklingCall,
    ToolCallStream,
)

type Section = Literal["header", "channel", "text", "thinking", "tool_call", "quote"]

# Special tokens that start the sections named here, by model.
_SECTION_TOKENS: tuple[dict[str, Section], ...] = (
    # Inkling 2 divides a reply into messages, whose headers can name a tool.
    {
        "<|message_model|>": "header",
        "<|content_text|>": "text",
        "<|content_thinking|>": "thinking",
        "<|content_invoke_tool_json|>": "tool_call",
        "<|end_message|>": "header",
    },
    # Gemma 4 only marks what is not text. The first line of a channel is its name.
    {
        "<|channel>": "channel",
        "<channel|>": "text",
        "<|tool_call>": "tool_call",
        "<tool_call|>": "text",
        # Part of a call, not a section.
        GEMMA_QUOTE: "quote",
    },
)


def find_section_tokens(tokenizer: PreTrainedTokenizerBase) -> dict[int, Section]:
    """Return which tokens start which section of a reply, if the model has any."""
    token_ids = tokenizer.get_added_vocab()
    for sections in _SECTION_TOKENS:
        if sections.keys() <= token_ids.keys():
            return {token_ids[token]: section for token, section in sections.items()}
    return {}


class Piece(NamedTuple):
    """Some text or thinking of a reply, or some of a tool call's JSON arguments."""

    section: Section
    text: str
    # Only in the first piece of a tool call.
    name: str | None = None
    # Tool calls before this one.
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
        name = ""
        call: ToolCallStream | None = None
        # Whether the first piece of the current call was sent.
        is_named = False
        num_calls = 0
        async for token in tokens:
            self.num_tokens += 1
            if token in self._stop_token_ids:
                self.finish_reason = "tool_calls" if num_calls else "stop"
                break
            following = self._section_tokens.get(token)
            if following is not None and following != "quote":
                if text := self._stops.flush():
                    yield Piece("text", text)
                if call is not None:
                    text = call.finish()
                    if not is_named:
                        yield Piece("tool_call", text, call.name or "", num_calls)
                    elif text:
                        yield Piece("tool_call", text, index=num_calls)
                    num_calls += 1
                    call = None
                if following == "tool_call":
                    is_gemma = "quote" in self._section_tokens.values()
                    call = GemmaCall() if is_gemma else InklingCall(name.strip())
                    is_named = False
                elif following in ("header", "channel"):
                    name = ""
                section = following
                continue
            # None while a character is incomplete.
            decoded = (
                GEMMA_QUOTE
                if following == "quote"
                else self._decoder.step(self._tokenizer, token)
            )
            if not decoded:
                continue
            if section == "header":
                name += decoded
            elif section == "channel":
                name += decoded
                _, newline, thinking = name.partition("\n")
                if newline:
                    section = "thinking"
                    if thinking:
                        yield Piece("thinking", thinking)
            elif call is not None:
                text = call.feed(decoded)
                if not is_named and call.name is not None:
                    is_named = True
                    yield Piece("tool_call", text, call.name, num_calls)
                elif text:
                    yield Piece("tool_call", text, index=num_calls)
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
