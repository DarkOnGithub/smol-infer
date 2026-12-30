"""The supported subset of the OpenAI request format."""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from smol_infer.config.sampling_params import SamplingParams

# Options we do not implement, with the values that ask for nothing. Others would
# silently change the meaning of the output, so they are errors.
_UNSUPPORTED: dict[str, tuple[Any, ...]] = {
    "n": (None, 1),
    "best_of": (None, 1),
    "echo": (None, False),
    "suffix": (None, ""),
    "logprobs": (None, False),
    "top_logprobs": (None, 0),
    "logit_bias": (None, {}),
    "frequency_penalty": (None, 0),
    "presence_penalty": (None, 0),
    "tools": (None, []),
    "functions": (None, []),
    "response_format": (None, {"type": "text"}),
}

type StopString = Annotated[str, Field(min_length=1)]


class StreamOptions(BaseModel):
    include_usage: bool = False


class GenerationRequest(BaseModel):
    """Options shared by both endpoints. Unknown ones are ignored."""

    model_config = ConfigDict(extra="allow")

    model: str
    max_tokens: int | None = Field(None, ge=1)
    temperature: float | None = Field(None, ge=0, le=2)
    top_p: float | None = Field(None, gt=0, le=1)
    seed: int | None = None
    stop: StopString | list[StopString] | None = None
    stream: bool | None = False
    stream_options: StreamOptions | None = None

    @model_validator(mode="after")
    def _reject_unsupported(self) -> Self:
        for name, value in (self.model_extra or {}).items():
            if name in _UNSUPPORTED and value not in _UNSUPPORTED[name]:
                raise ValueError(f"{name}={value!r} is not supported")
        return self

    @property
    def sampling(self) -> SamplingParams:
        return SamplingParams(
            temperature=1.0 if self.temperature is None else self.temperature,
            top_p=1.0 if self.top_p is None else self.top_p,
            seed=self.seed,
        )

    @property
    def stops(self) -> list[str]:
        if self.stop is None:
            return []
        return [self.stop] if isinstance(self.stop, str) else self.stop

    @property
    def include_usage(self) -> bool:
        return self.stream_options is not None and self.stream_options.include_usage


class TextPart(BaseModel):
    type: Literal["text"]
    text: str


class FunctionCall(BaseModel):
    name: str
    # A JSON object.
    arguments: str = "{}"


class ToolCall(BaseModel):
    id: str | None = None
    function: FunctionCall


class ChatMessage(BaseModel):
    role: str
    # None next to tool calls.
    content: str | list[TextPart] | None = None
    reasoning_content: str | None = None
    tool_calls: list[ToolCall] | None = None
    # Which call a message of a tool answers.
    tool_call_id: str | None = None

    def for_template(self) -> dict[str, Any]:
        """Return the plain form that every chat template understands.

        Fields for thinking and tools are only added if they are set. Raises
        ``ValueError`` if the arguments of a call are not JSON.
        """
        content = self.content or ""
        if not isinstance(content, str):
            content = "".join(part.text for part in content)
        # OpenAI's newer name, which templates do not know.
        role = "system" if self.role == "developer" else self.role
        message: dict[str, Any] = {"role": role, "content": content}
        if self.reasoning_content:
            message["reasoning_content"] = self.reasoning_content
        if self.tool_call_id is not None:
            message["tool_call_id"] = self.tool_call_id
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": json.loads(call.function.arguments or "{}"),
                    },
                }
                for call in self.tool_calls
            ]
        return message


class ChatCompletionRequest(GenerationRequest):
    messages: list[ChatMessage] = Field(min_length=1)
    # Replaces ``max_tokens`` in newer clients.
    max_completion_tokens: int | None = Field(None, ge=1)
    tools: list[dict[str, Any]] | None = None
    # Forcing calls would need constrained sampling.
    tool_choice: Literal["auto", "none"] | None = None
    # Passed to the chat template, which decides what it means.
    reasoning_effort: str | None = None
    # Extension shared with vLLM and llama.cpp, such as {"enable_thinking": true}.
    chat_template_kwargs: dict[str, Any] = {}


class CompletionRequest(GenerationRequest):
    # Text or token IDs.
    prompt: str | list[int]
