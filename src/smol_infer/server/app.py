"""OpenAI-compatible HTTP endpoints."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Coroutine
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass
from secrets import compare_digest
from time import time
from typing import Any, cast
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from jinja2 import TemplateError
from transformers import PreTrainedTokenizerBase

from smol_infer.config.utils import get_int_config, get_stop_token_ids
from smol_infer.engine.generation import GenerationEngine
from smol_infer.server.async_engine import AsyncEngine, RequestRejected
from smol_infer.server.protocol import (
    ChatCompletionRequest,
    CompletionRequest,
    GenerationRequest,
)
from smol_infer.server.text import TextStream

# Default of OpenAI's completions endpoint; chats may fill the context instead.
COMPLETION_MAX_TOKENS = 16


@dataclass(frozen=True, slots=True)
class ResponseFormat:
    """What differs between the responses of the two endpoints."""

    id_prefix: str
    object: str
    chunk_object: str
    # Each returns the fields of a choice that hold some text.
    message: Callable[[str], dict[str, Any]]
    delta: Callable[[str], dict[str, Any]]
    # Fields of the first and last streamed choices, which hold no text.
    opening: dict[str, Any] | None
    closing: dict[str, Any]


CHAT = ResponseFormat(
    id_prefix="chatcmpl",
    object="chat.completion",
    chunk_object="chat.completion.chunk",
    message=lambda text: {"message": {"role": "assistant", "content": text}},
    delta=lambda text: {"delta": {"content": text}},
    opening={"delta": {"role": "assistant", "content": ""}},
    closing={"delta": {}},
)
COMPLETION = ResponseFormat(
    id_prefix="cmpl",
    object="text_completion",
    chunk_object="text_completion",
    message=lambda text: {"text": text},
    delta=lambda text: {"text": text},
    opening=None,
    closing={"text": ""},
)


def create_app(
    engine: GenerationEngine,
    tokenizer: PreTrainedTokenizerBase,
    model_name: str,
    api_key: str | None = None,
) -> FastAPI:
    """Serve ``engine`` as ``model_name``. The app owns it, and closes it on exit.

    With ``api_key``, every endpoint requires it as a bearer token.
    """
    async_engine = AsyncEngine(engine)
    text_config = engine.model.model_config.get_text_config()
    stop_token_ids = get_stop_token_ids(tokenizer, text_config)
    vocab_size = get_int_config(text_config, "vocab_size")
    max_seq_len = engine.config.max_seq_len
    created = int(time())

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        async_engine.start()
        try:
            yield
        finally:
            await async_engine.stop()

    async def authorize(request: Request) -> None:
        if api_key is None:
            return
        given = request.headers.get("authorization", "")
        if not compare_digest(given.encode(), f"Bearer {api_key}".encode()):
            raise HTTPException(401, "incorrect API key")

    app = FastAPI(
        title="smol-infer", lifespan=lifespan, dependencies=[Depends(authorize)]
    )

    @app.exception_handler(HTTPException)
    async def on_http_error(_: Request, error: HTTPException) -> Response:
        return JSONResponse(_error(error.detail, error.status_code), error.status_code)

    @app.exception_handler(RequestValidationError)
    async def on_invalid_request(_: Request, error: RequestValidationError) -> Response:
        details = "; ".join(
            f"{'.'.join(map(str, item['loc'][1:]))}: {item['msg']}".removeprefix(": ")
            for item in error.errors()
        )
        return JSONResponse(_error(details, 400), 400)

    @app.exception_handler(RequestRejected)
    async def on_rejected(_: Request, error: RequestRejected) -> Response:
        return JSONResponse(_error(str(error), 400), 400)

    @app.exception_handler(Exception)
    async def on_failure(_: Request, error: Exception) -> Response:
        return JSONResponse(_error(f"generation failed: {error}", 500), 500)

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        model = {
            "id": model_name,
            "object": "model",
            "created": created,
            "owned_by": "smol-infer",
        }
        return {"object": "list", "data": [model]}

    @app.post("/v1/chat/completions")
    async def chat_completions(body: ChatCompletionRequest, request: Request) -> Any:
        options: dict[str, Any] = {
            **body.chat_template_kwargs,
            "add_generation_prompt": True,
            "tokenize": True,
            "return_dict": False,
        }
        messages = [message.for_template() for message in body.messages]
        try:
            prompt = cast(list[int], tokenizer.apply_chat_template(messages, **options))
        except (TemplateError, ValueError) as error:
            raise HTTPException(400, f"cannot apply the chat template: {error}")
        max_tokens = body.max_completion_tokens or body.max_tokens
        if max_tokens is None:
            max_tokens = max(1, max_seq_len - len(prompt))
        return await respond(request, body, prompt, max_tokens, CHAT)

    @app.post("/v1/completions")
    async def completions(body: CompletionRequest, request: Request) -> Any:
        prompt = body.prompt
        if isinstance(prompt, str):
            prompt = tokenizer(prompt).input_ids
        elif not all(0 <= token < vocab_size for token in prompt):
            # An invalid index on the GPU would take down the whole process.
            raise HTTPException(400, "prompt has token IDs outside the vocabulary")
        max_tokens = body.max_tokens or COMPLETION_MAX_TOKENS
        return await respond(request, body, prompt, max_tokens, COMPLETION)

    async def respond(
        request: Request,
        body: GenerationRequest,
        prompt: list[int],
        max_tokens: int,
        style: ResponseFormat,
    ) -> Any:
        if body.model != model_name:
            raise HTTPException(404, f"model {body.model!r} is not served here")
        if len(prompt) + max_tokens > max_seq_len:
            raise HTTPException(
                400,
                f"{len(prompt)} prompt tokens and {max_tokens} output tokens exceed "
                f"the maximum context length of {max_seq_len}",
            )
        request_id = f"{style.id_prefix}-{uuid4().hex}"
        stream = TextStream(
            tokenizer.backend_tokenizer, prompt, stop_token_ids, body.stops
        )

        async def generate() -> AsyncGenerator[str]:
            tokens = async_engine.generate(
                request_id, prompt, max_tokens, stop_token_ids, body.sampling
            )
            # Closing them cancels the request, after a stop string or a disconnect.
            async with aclosing(tokens), aclosing(stream.pieces(tokens)) as pieces:
                async for piece in pieces:
                    yield piece

        def usage() -> dict[str, int]:
            return {
                "prompt_tokens": len(prompt),
                "completion_tokens": stream.num_tokens,
                "total_tokens": len(prompt) + stream.num_tokens,
            }

        head = {"id": request_id, "created": int(time()), "model": model_name}
        pieces = generate()
        if not body.stream:

            async def collect() -> str:
                return "".join([piece async for piece in pieces])

            text = await _unless_disconnected(request, collect())
            return {
                **head,
                "object": style.object,
                "choices": [_choice(style.message(text), stream.finish_reason)],
                "usage": usage(),
            }

        # Wait for the first text, so that a rejection can still set the status.
        first = await _unless_disconnected(request, anext(pieces, None))

        def event(choices: list[dict[str, Any]], **fields: Any) -> str:
            chunk = {**head, "object": style.chunk_object, "choices": choices, **fields}
            return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

        async def events() -> AsyncGenerator[str]:
            # Clients that ask for usage expect the field in every chunk.
            extra = {"usage": None} if body.include_usage else {}
            async with aclosing(pieces):
                if style.opening is not None:
                    yield event([_choice(style.opening)], **extra)
                if first is not None:
                    yield event([_choice(style.delta(first))], **extra)
                try:
                    async for piece in pieces:
                        yield event([_choice(style.delta(piece))], **extra)
                except Exception as error:  # noqa: BLE001 - the status is already sent
                    message = _error(f"generation failed: {error}", 500)
                    yield f"data: {json.dumps(message)}\n\n"
                    return
            yield event([_choice(style.closing, stream.finish_reason)], **extra)
            if body.include_usage:
                yield event([], usage=usage())
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    return app


def _choice(content: dict[str, Any], finish_reason: str | None = None) -> dict:
    return {"index": 0, **content, "logprobs": None, "finish_reason": finish_reason}


def _error(message: str, status: int) -> dict[str, Any]:
    kind = "server_error" if status >= 500 else "invalid_request_error"
    code = "model_not_found" if status == 404 else None
    return {"error": {"message": message, "type": kind, "param": None, "code": code}}


async def _unless_disconnected[T](request: Request, work: Coroutine[Any, Any, T]) -> T:
    """Await ``work``, but cancel it if the client leaves.

    Starlette only watches for that while it streams a response.
    """

    async def disconnect() -> None:
        while (await request.receive())["type"] != "http.disconnect":
            pass

    async def run() -> T:
        return await work

    task = asyncio.create_task(run())
    watcher = asyncio.create_task(disconnect())
    try:
        await asyncio.wait((task, watcher), return_when=asyncio.FIRST_COMPLETED)
        if task.done():
            return task.result()
        raise HTTPException(499, "client disconnected")
    finally:
        task.cancel()
        watcher.cancel()
