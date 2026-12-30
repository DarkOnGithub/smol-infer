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
from smol_infer.server.text import StopStrings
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
