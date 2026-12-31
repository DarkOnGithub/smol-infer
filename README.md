# smol-infer

`smol-infer` is a small PyTorch engine for running language models and learning how inference works. Generate text from the command line or serve multiple clients through an OpenAI-compatible API.

[Quick start](#quick-start) · [Demos](#demos) · [HTTP API](#serve-a-model) · [Python](#generate-from-python) · [Engine features](#engine-features) · [A100 benchmarks](#a100-benchmarks)

## Quick start

Use `uv` and Python 3.14. The engine uses CUDA when available and otherwise runs on CPU. For GPU acceleration, use Linux with an NVIDIA GPU.

```sh
git clone https://github.com/DarkOnGithub/smol-infer.git
cd smol-infer
uv sync --locked
uv run python main.py generate -p "Why cache keys and values during generation?"
```

The first run downloads `Qwen/Qwen3.5-0.8B` from Hugging Face. `generate` prints one answer and exits. Use `serve` to keep the model loaded for multiple requests. `uv run smol-infer` and `uv run python main.py` expose the same commands.

## Demos

**Gemma 4 · 8 concurrent coding sessions**

Eight coding agents share one `smol-infer` server. In a separate [A100 benchmark](#a100-benchmarks) with 2,048-token prompts, Gemma 4 decoded 437.1 tok/s total at batch size 8.

https://github.com/user-attachments/assets/eac2f03e-02a3-4544-8d59-aa0956893e15

**1 session · 46.6 tok/s (recorded)**

Inkling 2 Mini writes a fused RMSNorm + SwiGLU kernel in Triton. The average includes prompt processing across 11 requests.

https://github.com/user-attachments/assets/b89e083d-31fb-402b-bf83-218d06dfafba

## Generate from the command line

```sh
uv run smol-infer generate -p "Write a haiku about winter" \
  --temperature 0.7 --top-p 0.9 --seed 42 --max-tokens 64

uv run smol-infer generate HuggingFaceTB/SmolLM2-135M-Instruct \
  --raw -p "The three primary colors are" --max-tokens 24
```

By default, `generate` formats the prompt as a user message and uses greedy decoding with a 128-token output cap. Use `--raw` for text continuation without the chat template, or `--temperature` above zero to sample. Run `uv run smol-infer generate --help` for all options.

### Choose a checkpoint

Pass a Hugging Face model ID or a local checkpoint directory after `generate` or `serve`. For a gated model, obtain access and authenticate with Hugging Face first.

Quantized weights leave more GPU memory for conversation history. For checkpoints like `Qwen/Qwen4-35B-A3B-FP8`, the model ID is enough. For a single-file GGUF such as Gemma Q4_K_M, pass the weights with `--gguf` and keep the original model ID for the tokenizer and configuration:

```sh
uv run smol-infer generate google/gemma-4-26B-A4B-it \
  --gguf /path/to/google_gemma-4-26B-A4B-it-Q4_K_M.gguf -p "Explain continuous batching."
```

For a list of registered model architectures, run `uv run bench-hf --list-models`. Additional checkpoints may work through the Transformers adapter, but not every Hub model is supported.

## Serve a model

```sh
uv run python main.py serve Qwen/Qwen3.5-0.8B
```

From another terminal, stream a reply. `curl -N` prints the server-sent events as they arrive. Set `stream` to `false` for a single JSON response.

```sh
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen3.5-0.8B",
    "messages": [{"role": "user", "content": "Why cache keys and values during generation?"}],
    "chat_template_kwargs": {"enable_thinking": false},
    "max_tokens": 128,
    "temperature": 0,
    "stream": true
  }'
```

Each client can set its own output limit, temperature, top-p, and sampling seed. Pass `stop` to end a reply at a particular string, or close the stream to cancel a request.

If you already use an OpenAI-compatible client, set its base URL to `http://127.0.0.1:8000/v1` and its model to the ID you passed to `serve`. The server supports three endpoints:

| Endpoint | Use it to |
| --- | --- |
| `GET /v1/models` | Find the served model ID. |
| `POST /v1/chat/completions` | Send a conversation as `messages` and receive the next assistant reply. |
| `POST /v1/completions` | Continue a single plain-text `prompt`. Set `max_tokens` for more than the default 16 output tokens. |

The server listens on localhost without authentication by default. If a client requires a key, any nonempty value works locally. Set `SMOL_API_KEY` **before starting the server** to require `Authorization: Bearer <key>` from clients. Do this before exposing it to a network.

For coding agents like the ones in the [demos](#demos), use Inkling 2 or Gemma 4. Both accept tool definitions in `tools`, stream arguments in `tool_calls`, and return reasoning separately in `reasoning_content`. The client runs the tools and sends back the results.

### Server options

You can point several clients at the same server. It batches their requests automatically, so a new chat can start while another answer is still streaming.

By default, up to eight requests share a 16,384-token cache. That’s enough for eight 2,048-token conversations, but only four at the full 4,096-token limit. To give four clients room for 8,192 tokens each, start the server with a 32,768-token cache:

```sh
uv run smol-infer serve google/gemma-4-26B-A4B-it \
  --gguf /path/to/google_gemma-4-26B-A4B-it-Q4_K_M.gguf \
  --max-seq-len 8192 --max-requests 4 --cache-tokens 32768
```

| Option | Default | What it controls |
| --- | ---: | --- |
| `--max-seq-len` | 4,096 | Prompt plus requested output tokens **per request**, including chat formatting. |
| `--max-requests` | 8 | Active requests. Additional requests wait for admission. |
| `--cache-tokens` | 16,384 | Shared token capacity, not a reservation per request. Must cover at least one maximum-length sequence. |
| `--chunk-tokens` | 512 | Prompt chunk size. Smaller chunks shorten interruptions to ongoing answers; larger chunks can finish long prompts sooner. |
| `--state-snapshots` | 32 | Recurrent states retained for prefix reuse. Reduce this if snapshots consume too much GPU memory. |

If you ask several questions about the same document, put the document first and each question last. The server can reuse the part of the prompt that matches token for token. Even a changing timestamp at the start can prevent reuse.

## Generate from Python

With the server running, save this as `client.py` and run `uv run --with openai python client.py`. It streams the answer as text rather than printing raw events.

```python
import os

from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key=os.getenv("SMOL_API_KEY", "local"),
)
stream = client.chat.completions.create(
    model="Qwen/Qwen3.5-0.8B",
    messages=[{"role": "user", "content": "Explain prefix caching in two sentences."}],
    temperature=0,
    max_tokens=128,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    stream=True,
)
for chunk in stream:
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="", flush=True)
print()
```

For direct inference without HTTP, the [one-shot CLI](src/smol_infer/cli.py) shows how to load a model, submit a prompt, and decode the result in Python.

## Engine features

- **Continuous batching and chunked prefill** let new requests join a running batch while longer prompts are processed a few hundred tokens at a time.
- **Paged KV caching** lets short and long conversations share GPU memory without reserving the full context window for each one.
- **Prefix caching** reuses work across requests that start with the same tokens, including saved recurrent states for hybrid models.
- **Greedy decoding and sampling** let each request choose its own temperature, top-p threshold, and optional seed.
- **Speculative decoding** uses a prediction head or assistant to propose several tokens that the model can verify in one pass.
- **Quantized weights** keep supported GGUF, FP8, and NVFP4 weights compressed in GPU memory.
- **CUDA graphs and optimized kernels** reduce the overhead of repeated decoding steps, with FlashInfer for paged attention and Triton for operations such as recurrent updates.

## A100 benchmarks

One **NVIDIA A100-SXM4 40 GB**, with all requests submitted together. Each request had a **2,048-token prompt** and generated **128 tokens** greedily, without prefix reuse. The forward budget was 4,096 tokens for Gemma and Inkling, and 2,048 for Qwen 4. These are warm engine measurements, excluding model loading.

### Gemma 4 26B A4B IT · Q4_K_M GGUF

| Requests | Engine | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | End-to-end output (tok/s) |
| ---: | --- | ---: | ---: | ---: | ---: |
| **1** | **smol-infer** | **199** | **10,303** | **93.8** | **82.5** |
| 1 | llama.cpp | 287 | 7,136 | 131.2 | 102.0 |
| **8** | **smol-infer** | **1,175** | **12,639** | **437.1** | **284.2** |
| 8 | llama.cpp | 1,726 | 6,788 | 349.2 | 193.4 |
| **32** | **smol-infer** | **3,068** | **12,765** | **1,044.4** | **460.0** |
| 32 | llama.cpp | 6,013 | 5,198 | 533.1 | 206.1 |

### Qwen 4 and Inkling 2 · smol-infer

| Model | Requests | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | End-to-end output (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B-FP8 | 1 | 206 | 9,933 | 68.6 | 62.2 |
| Qwen4-35B-A3B-FP8 | 4 | 968 | 8,158 | 222.3 | 156.0 |
| Qwen4-35B-A3B-FP8 | 8 | 1,608 | 7,764 | 374.6 | 213.5 |
| Inkling 2 Mini | 1 | 411 | 4,987 | 52.4 | 45.1 |
| Inkling 2 Mini | 8 | 2,723 | 5,568 | 219.0 | 135.8 |
| Inkling 2 Mini | 32 | 6,873 | 5,706 | 572.8 | 222.9 |
