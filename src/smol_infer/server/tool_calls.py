"""Turn the tool calls that models write into OpenAI's form, as they arrive."""

from __future__ import annotations

import json
from typing import Protocol

# Gemma 4 has a special token for the quotes around strings, which need no escapes.
GEMMA_QUOTE = '<|"|>'


class ToolCallStream(Protocol):
    """Convert one call. The results of all calls to it join to the JSON arguments.

    A malformed call gives malformed JSON, which clients report to the model.
    """

    # None until it is known, before which there are no arguments either.
    name: str | None

    def feed(self, text: str) -> str:
        """Return the JSON that ``text`` completes."""
        ...

    def finish(self) -> str:
        """Return the JSON that was held back."""
        ...


class InklingCall:
    """Inkling 2's ``{"name": ..., "args": {...}}``, after a header with the name."""

    def __init__(self, name: str) -> None:
        self.name: str | None = name
        self._in_arguments = False
        self._held = ""

    def feed(self, text: str) -> str:
        self._held += text
        if not self._in_arguments:
            _, marker, arguments = self._held.partition('"args":')
            if not marker:
                return ""
            self._in_arguments = True
            self._held = arguments
        # The last brace belongs to the object around the arguments.
        ready = self._held.rstrip("} \n")
        self._held = self._held[len(ready) :]
        return ready

    def finish(self) -> str:
        return self._held.rstrip().removesuffix("}")


class GemmaCall:
    """Gemma 4's ``call:name{key:value,...}``, whose keys have no quotes.

    :data:`GEMMA_QUOTE` must arrive as a text of its own.
    """

    def __init__(self) -> None:
        self.name: str | None = None
        self._before = ""
        # Closing brackets of the open objects and lists.
        self._closing: list[str] = []
        self._in_string = False
        # The key being read, or None outside of keys.
        self._key: str | None = None

    def feed(self, text: str) -> str:
        if text == GEMMA_QUOTE:
            self._in_string = not self._in_string
            if self._key is not None:
                # Keys can have quotes too, and get theirs at the colon.
                return ""
            return '"'
        if self._in_string:
            if self._key is not None:
                self._key += text
                return ""
            return json.dumps(text, ensure_ascii=False)[1:-1]
        return "".join(map(self._feed_syntax, text))

    def _feed_syntax(self, character: str) -> str:
        if self.name is None:
            if character != "{":
                self._before += character
                return ""
            self.name = self._before.strip().removeprefix("call:")
        elif not self._closing:
            return ""  # After the end.
        if self._key is not None and character not in "}]":
            if character != ":":
                self._key += character
                return ""
            key, self._key = self._key.strip(), None
            return json.dumps(key, ensure_ascii=False) + ":"
        if character in "{[":
            self._closing.append("}" if character == "{" else "]")
        elif character in "}]":
            self._closing.pop()
        # A key follows an opening brace, and a comma between the fields of an object.
        in_object = bool(self._closing) and self._closing[-1] == "}"
        self._key = "" if in_object and character in "{," else None
        return character

    def finish(self) -> str:
        return ""
