"""Turn a request's tokens into text as they arrive."""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from typing import Literal

from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream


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

    ``num_tokens`` and ``finish_reason`` are final once :meth:`pieces` ends.
    """

    def __init__(
        self,
        tokenizer: Tokenizer,
        prompt_token_ids: Sequence[int],
        stop_token_ids: frozenset[int],
        stops: Sequence[str],
    ) -> None:
        self._tokenizer = tokenizer
        # Some tokenizers strip a leading space, so decode as a continuation.
        self._decoder = DecodeStream(
            ids=list(prompt_token_ids), skip_special_tokens=True
        )
        self._stop_token_ids = stop_token_ids
        self._stops = StopStrings(stops)
        self.num_tokens = 0
        self.finish_reason: Literal["stop", "length"] = "length"

    async def pieces(self, tokens: AsyncIterator[int]) -> AsyncGenerator[str]:
        """Yield nonempty text. The caller closes ``tokens``."""
        async for token in tokens:
            self.num_tokens += 1
            if token in self._stop_token_ids:
                self.finish_reason = "stop"
                break
            # None while a character is incomplete.
            decoded = self._decoder.step(self._tokenizer, token)
            if not decoded:
                continue
            text, stopped = self._stops.feed(decoded)
            if text:
                yield text
            if stopped:
                self.finish_reason = "stop"
                return
        if text := self._stops.flush():
            yield text
