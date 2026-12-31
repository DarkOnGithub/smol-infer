# HTTP server

`uv run smol-infer serve [MODEL]` (also `uv run python main.py serve` or `uv run smol-serve`) serves one model through a subset of the OpenAI API: `/v1/chat/completions`, `/v1/completions`, and `/v1/models`. `--help` lists the limits. Point any OpenAI client at `http://127.0.0.1:8000/v1` with any API key. Set `SMOL_API_KEY` to require that one, which you need before exposing the server to a network.

| Part | Responsibility |
| --- | --- |
| [`cli.py`](../src/smol_infer/server/cli.py) | Sets server limits and uses the [shared CLI setup](../src/smol_infer/cli_common.py) to load the model and size the cache. |
| [`app.py`](../src/smol_infer/server/app.py) | Endpoints, chat template, response format, and errors. |
| [`protocol.py`](../src/smol_infer/server/protocol.py) | Request fields and their OpenAI defaults. |
| [`async_engine.py`](../src/smol_infer/server/async_engine.py) | Owns the engine thread. |
| [`text.py`](../src/smol_infer/server/text.py) | Incremental decoding, sections, and stop strings. |
| [`tool_calls.py`](../src/smol_infer/server/tool_calls.py) | Converting the calls that models write to JSON. |

## Engine thread

The [generation engine](generation.md#caller-boundary) blocks and is not thread-safe, so `AsyncEngine` gives it a thread that nothing else touches. Coroutines queue commands, which run between steps, so concurrent HTTP requests share forwards like any others. The thread sleeps while the engine has nothing pending.

Closing the generator from `AsyncEngine.generate` always releases the request. Stop strings, disconnected clients, and normal completion all end that way, and cancelling a finished request does nothing. If a step raises, every running request fails, and the server keeps accepting new ones.

## Format

- The temperature defaults to 1, as in OpenAI's API, unlike the engine's greedy default. Chats may fill the context by default; completions stop after 16 tokens.
- `chat_template_kwargs` is passed to the chat template, for example `{"enable_thinking": true}`. So is `reasoning_effort`. Thinking is returned as part of the content, except for Inkling 2 and Gemma 4.
- Those two mark the sections of a reply with special tokens. [`TextStream`](../src/smol_infer/server/text.py) uses these to return thinking as `reasoning_content` and to support `tools`. Text cannot imitate a call, because only the model can produce these tokens. The arguments of a call are streamed too, converted to JSON as they arrive. Other models reject `tools`.
- Options that would change the output but are not implemented, such as forced `tool_choice`, `n`, `logprobs`, and penalties, are rejected. Unknown fields are ignored. Each completion request takes one prompt.
- Streams start with the first text, so rejected requests still get an error status. Later errors arrive as an event.
- Text that could be the start of a stop string is held back until it is decided. Stop strings are matched after decoding, so the engine can compute a few tokens past one.
