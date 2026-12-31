"""Parse the tool calls that models write into OpenAI's form."""

from __future__ import annotations

import json
from typing import Any

# Gemma 4 has a special token for the quotes around strings, which need no escapes.
GEMMA_QUOTE = '<|"|>'


def parse_tool_call(text: str) -> tuple[str, str]:
    """Return the name and the arguments, as JSON, of one call.

    Inkling 2 writes ``{"name": ..., "args": {...}}``, and Gemma 4
    ``call:name{key:value,...}``. Raises ``ValueError`` for anything else.
    """
    try:
        if text.startswith("call:"):
            name, _, _ = text.removeprefix("call:").partition("{")
            arguments, _ = _parse_gemma(text, text.index("{"))
        else:
            call = json.loads(text)
            name, arguments = call["name"], call["args"]
    except (IndexError, KeyError, TypeError) as error:
        raise ValueError(f"incomplete tool call {text!r}") from error
    return name.strip(), json.dumps(arguments, ensure_ascii=False)


def _parse_gemma(text: str, start: int) -> tuple[Any, int]:
    """Parse the value at ``start``, and return it with the index after it."""
    if text.startswith(GEMMA_QUOTE, start):
        first = start + len(GEMMA_QUOTE)
        end = text.index(GEMMA_QUOTE, first)
        return text[first:end], end + len(GEMMA_QUOTE)
    if text[start] == "{":
        fields: dict[str, Any] = {}
        index = start + 1
        while text[index] != "}":
            if text.startswith(GEMMA_QUOTE, index):
                key, index = _parse_gemma(text, index)
            else:
                colon = text.index(":", index)
                key, index = text[index:colon].strip(), colon
            if text[index] != ":":
                raise ValueError(f"expected a colon at {index} in {text!r}")
            fields[key], index = _parse_gemma(text, index + 1)
            index += text[index] == ","
        return fields, index + 1
    if text[start] == "[":
        items = []
        index = start + 1
        while text[index] != "]":
            item, index = _parse_gemma(text, index)
            items.append(item)
            index += text[index] == ","
        return items, index + 1
    end = start
    while text[end] not in ",}]":
        end += 1
    # A number, true, false, or null.
    return json.loads(text[start:end]), end
