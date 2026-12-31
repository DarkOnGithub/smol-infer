import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from time import monotonic, sleep

import pytest
from fastapi.testclient import TestClient
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from smol_infer.config.scheduler_config import SchedulerConfig
from smol_infer.engine.generation import GenerationEngine
from smol_infer.server import create_app
from smol_infer.server.app import CHAT as CHAT_FORMAT
from smol_infer.server.protocol import ChatMessage
from smol_infer.server.text import StopStrings, TextStream, find_section_tokens
from smol_infer.server.tool_calls import GEMMA_QUOTE, GemmaCall, InklingCall
from tests.engine.test_generation import make_manager, make_model

MAX_SEQ_LEN = 24
CHAT = "/v1/chat/completions"
TEXT = "/v1/completions"


def make_tokenizer():
    # One character per token, matching the tiny model's vocabulary of 32.
    vocab = {chr(ord("a") + index): index for index in range(26)}
    vocab |= {" ": 26, "A": 27, "B": 28, "C": 29, "D": 30, "<unk>": 31}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    tokenizer.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="<unk>",
        chat_template=(
            "{% for m in messages %}"
            "{% if m.role == 'bad' %}{{ raise_exception('bad role') }}{% endif %}"
            "{{ m.content }}{% endfor %}"
        ),
    )


@pytest.fixture
def engine():
    model = make_model(["linear_attention", "full_attention"])
    config = SchedulerConfig(max_seq_len=MAX_SEQ_LEN)
    return GenerationEngine(model, make_manager(model, blocks=64), config)


@pytest.fixture
def client(engine):
    app = create_app(engine, make_tokenizer(), "tiny")
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def test_api_key_is_required_if_set(engine):
    app = create_app(engine, make_tokenizer(), "tiny", api_key="secret")
    with TestClient(app) as client:
        for headers in ({}, {"Authorization": "Bearer wrong"}):
            assert client.get("/v1/models", headers=headers).status_code == 401
            response = client.post(TEXT, json=body(prompt="a"), headers=headers)
            assert response.status_code == 401
        headers = {"Authorization": "Bearer secret"}
        assert client.get("/v1/models", headers=headers).status_code == 200


def body(**fields):
    return {"model": "tiny", "temperature": 0, **fields}


def messages(text="hello"):
    return [{"role": "user", "content": text}]


def read_events(response):
    assert response.status_code == 200
    lines = [line for line in response.text.split("\n\n") if line]
    assert lines.pop() == "data: [DONE]"
    return [json.loads(line.removeprefix("data: ")) for line in lines]


def greedy_text(client, prompt="hello", count=8):
    response = client.post(TEXT, json=body(prompt=prompt, max_tokens=count))
    return response.json()["choices"][0]["text"]


def test_chat_completion(client):
    result = client.post(CHAT, json=body(messages=messages(), max_tokens=8)).json()
    assert result["object"] == "chat.completion"
    (choice,) = result["choices"]
    assert choice["message"] == {"role": "assistant", "content": greedy_text(client)}
    assert choice["finish_reason"] == "length"
    assert result["usage"] == {
        "prompt_tokens": 5,
        "completion_tokens": 8,
        "total_tokens": 13,
    }


def test_chat_fills_the_context_by_default(client):
    parts = [{"type": "text", "text": "hel"}, {"type": "text", "text": "lo"}]
    result = client.post(CHAT, json=body(messages=messages(parts))).json()
    assert result["usage"]["total_tokens"] == MAX_SEQ_LEN


def test_streams_match_whole_responses(client):
    expected = greedy_text(client)
    chat = body(
        messages=messages(),
        max_completion_tokens=8,
        stream=True,
        stream_options={"include_usage": True},
    )
    *chunks, last, usage = read_events(client.post(CHAT, json=chat))
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    deltas = [chunk["choices"][0]["delta"]["content"] for chunk in chunks]
    assert "".join(deltas) == expected
    assert last["choices"][0]["finish_reason"] == "length"
    assert usage["choices"] == []
    assert usage["usage"]["completion_tokens"] == 8

    text = body(prompt="hello", max_tokens=8, stream=True)
    chunks = read_events(client.post(TEXT, json=text))
    assert "".join(chunk["choices"][0]["text"] for chunk in chunks) == expected


def test_token_prompt_matches_text(client):
    tokens = make_tokenizer()("hello").input_ids
    assert greedy_text(client, tokens) == greedy_text(client)


def test_concurrent_requests_match_isolated_ones(client):
    prompts = ["hello", "abc", "wor ld", "zzzz"]
    expected = [greedy_text(client, prompt) for prompt in prompts]
    with ThreadPoolExecutor(len(prompts)) as pool:
        assert list(pool.map(lambda p: greedy_text(client, p), prompts)) == expected


@pytest.mark.parametrize("stream", [False, True])
def test_stop_string_ends_and_cancels(client, engine, stream):
    full = greedy_text(client, count=16)
    stop = full[3:5]
    request = body(prompt="hello", max_tokens=16, stop=[stop], stream=stream)
    response = client.post(TEXT, json=request)
    choices = (
        [chunk["choices"][0] for chunk in read_events(response)]
        if stream
        else response.json()["choices"]
    )
    assert "".join(choice["text"] for choice in choices) == full[: full.index(stop)]
    assert choices[-1]["finish_reason"] == "stop"
    deadline = monotonic() + 5
    while engine.has_pending and monotonic() < deadline:
        sleep(0.01)
    assert not engine.has_pending


@pytest.mark.parametrize(
    ("path", "fields", "status"),
    [
        (CHAT, {"messages": messages(), "model": "other"}, 404),
        (CHAT, {"messages": messages("a" * MAX_SEQ_LEN)}, 400),
        (CHAT, {"messages": [{"role": "bad", "content": "a"}]}, 400),
        (CHAT, {"messages": []}, 400),
        (CHAT, {"messages": messages(), "n": 2}, 400),
        (CHAT, {"messages": messages(), "tools": [{"type": "function"}]}, 400),
        (CHAT, {"messages": messages(), "temperature": -1}, 400),
        (TEXT, {"prompt": ""}, 400),
        (TEXT, {"prompt": "", "stream": True}, 400),
        (TEXT, {"prompt": [32]}, 400),
    ],
)
def test_invalid_requests_get_openai_errors(client, path, fields, status):
    response = client.post(path, json=body() | fields)
    assert response.status_code == status
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["message"]


def test_failed_step_fails_its_requests_only(client, engine, monkeypatch):
    expected = greedy_text(client)

    def fail(*_):
        raise RuntimeError("broken")

    with monkeypatch.context() as patch:
        patch.setattr(engine.runner, "submit", fail)
        response = client.post(TEXT, json=body(prompt="hello"))
    assert response.status_code == 500
    assert response.json()["error"]["type"] == "server_error"
    assert greedy_text(client) == expected


def test_stop_strings_split_across_pieces():
    stops = StopStrings(["END", "\n\n"])
    assert stops.feed("a E") == ("a ", False)
    assert stops.feed("N") == ("", False)
    # The held text was no stop after all, but its last letter may start one.
    assert stops.feed("E") == ("EN", False)
    assert stops.feed("ND b") == ("", True)
    assert StopStrings([]).feed("text") == ("text", False)
    tail = StopStrings(["END"])
    assert tail.feed("xEN") == ("x", False)
    assert tail.flush() == "EN"


INKLING_REPLY = (
    "<|message_model|><|content_thinking|>I should look.<|end_message|>"
    "<|message_model|><|content_text|>Let me check.<|end_message|>"
    '<|message_model|>read<|content_invoke_tool_json|>{"name":"read","args":'
    '{"path":"a b.txt"}}<|end_message|>'
    "<|message_model|>read<|content_invoke_tool_json|>{broken<|end_message|>"
)


def make_section_tokenizer():
    markers = [
        "<|message_model|>",
        "<|content_text|>",
        "<|content_thinking|>",
        "<|content_invoke_tool_json|>",
        "<|end_message|>",
    ]
    characters = sorted(set(INKLING_REPLY)) + ["<unk>"]
    vocab = {character: index for index, character in enumerate(characters)}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    tokenizer.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="<unk>",
        eos_token="<eos>",
        additional_special_tokens=markers,
    )


def test_sections_become_thinking_text_and_tool_calls():
    tokenizer = make_section_tokenizer()
    sections = find_section_tokens(tokenizer)
    assert len(sections) == 5
    assert find_section_tokens(make_tokenizer()) == {}
    tokens = [*tokenizer(INKLING_REPLY).input_ids, tokenizer.eos_token_id]
    stream = TextStream(
        tokenizer.backend_tokenizer,
        [],
        frozenset({tokenizer.eos_token_id}),
        # Must not end the thinking, which has the same words.
        ["look"],
        sections,
    )

    async def collect():
        async def generate():
            for token in tokens:
                yield token

        return [piece async for piece in stream.pieces(generate())]

    pieces = asyncio.run(collect())
    message = CHAT_FORMAT.message(pieces)["message"]
    assert message["reasoning_content"] == "I should look."
    assert message["content"] == "Let me check."
    first, second = (call["function"] for call in message["tool_calls"])
    assert first["name"] == "read"
    assert json.loads(first["arguments"]) == {"path": "a b.txt"}
    # The name comes from the header if the call is not valid JSON.
    assert second == {"name": "read", "arguments": "{broken"}
    assert stream.finish_reason == "tool_calls"
    deltas = [CHAT_FORMAT.delta(piece)["delta"] for piece in pieces]
    calls = [x["tool_calls"][0] for x in deltas if "tool_calls" in x]
    # Only the first part of a call names it, and the arguments come in many.
    assert [call["index"] for call in calls if "id" in call] == [0, 1]
    parts = [call["function"]["arguments"] for call in calls if call["index"] == 0]
    assert len(parts) > 5
    assert "".join(parts) == first["arguments"]


def test_messages_with_tools_reach_the_template():
    call = {"id": "1", "function": {"name": "read", "arguments": '{"path": "a"}'}}
    message = ChatMessage(role="assistant", content=None, tool_calls=[call])
    (converted,) = message.for_template()["tool_calls"]
    assert converted["function"] == {"name": "read", "arguments": {"path": "a"}}
    answer = ChatMessage(role="tool", content="text", tool_call_id="1")
    assert answer.for_template()["tool_call_id"] == "1"


GEMMA_CALL = (
    'call:write{content:<|"|>x = {"a": [1, 2]}, "b"\n<|"|>,'
    'l:[<|"|>a,b<|"|>,{b:null},[]],<|"|>q:k<|"|>:{},empty:{},n:-1.5,ok:true}'
)


@pytest.mark.parametrize("size", [1, 3, 1000])
def test_gemma_calls_become_json(size):
    call, parts = GemmaCall(), []
    for index, text in enumerate(GEMMA_CALL.split(GEMMA_QUOTE)):
        if index:
            parts.append(call.feed(GEMMA_QUOTE))
        parts += [call.feed(text[i : i + size]) for i in range(0, len(text), size)]
    assert call.name == "write"
    assert json.loads("".join(parts) + call.finish()) == {
        "content": 'x = {"a": [1, 2]}, "b"\n',
        "l": ["a,b", {"b": None}, []],
        "q:k": {},
        "empty": {},
        "n": -1.5,
        "ok": True,
    }


@pytest.mark.parametrize("size", [1, 3, 1000])
def test_inkling_calls_keep_only_their_arguments(size):
    text = '{"name":"write","args":{"a":{"b":"}} "},"c":{}}}'
    call = InklingCall("write")
    parts = [call.feed(text[i : i + size]) for i in range(0, len(text), size)]
    assert json.loads("".join(parts) + call.finish()) == {"a": {"b": "}} "}, "c": {}}
