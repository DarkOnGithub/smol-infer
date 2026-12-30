"""Serve one inference engine to ``compare_engines`` over stdin and stdout.

Each engine runs in its own process, so that it owns the GPU and can use its own
Python environment. This file is therefore run by path and imports only the
standard library at module level.

The first input line holds the :class:`Limits`. Each later line is a workload,
``{"prompts": [[token, ...], ...], "new_tokens": count}``, whose requests are
submitted at once. The reply holds each request's output ``tokens`` and the
``times`` they reached the host, in seconds since submission. With drafts, it also
holds the number ``drafted`` and ``accepted``. Engines stay loaded
and warm between workloads, decode greedily, ignore stop tokens, and do not reuse
prefixes.
"""

from __future__ import annotations

import atexit
import json
import os
import socket
import subprocess
import sys
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from http.client import HTTPConnection
from time import perf_counter, sleep

# Tokens, times, and, with drafts, how many were drafted and accepted.
type Result = tuple[list[list[int]], list[list[float]], tuple[int, int] | None]
type Run = Callable[[list[list[int]], int], Result]


@dataclass(frozen=True)
class Limits:
    """Capacity shared by every engine, so none is sized for a smaller load."""

    model: str
    max_requests: int
    max_seq_len: int
    # Most tokens in one forward.
    token_budget: int
    # Weights for llama.cpp, and for ours too if ``quantized``.
    gguf: str
    quantized: bool
    # Kernel variant for our quantized matmuls; None is the default.
    quantized_linear: str | None
    llama_server: str
    ubatch: int
    gpu_memory: float
    # Tokens the model's MTP head drafts per step; 0 turns speculation off.
    drafts: int = 0
    # Most tokens in our cache and llama.cpp's; None fits every request at its longest.
    cache_tokens: int | None = None


def smol_engine(limits: Limits) -> tuple[Run, str]:
    import torch

    from smol_infer.config.cache_config import CacheConfig
    from smol_infer.config.scheduler_config import SchedulerConfig
    from smol_infer.engine.cache.cache_manager import CacheManager
    from smol_infer.engine.generation import GenerationEngine, create_drafter
    from smol_infer.model import load_model

    block_size = 16
    device = torch.device("cuda")
    gguf = limits.gguf if limits.quantized else None
    model = load_model(
        limits.model,
        device,
        torch.bfloat16,
        gguf=gguf,
        quantized_linear=limits.quantized_linear,
        mtp=limits.drafts > 0,
    )
    longest = limits.max_seq_len + limits.drafts
    blocks = limits.max_requests * -(-longest // block_size)
    if limits.cache_tokens is not None:
        blocks = min(blocks, limits.cache_tokens // block_size)
    engine = GenerationEngine(
        model,
        CacheManager(
            model.cache_layers(),
            CacheConfig(
                blocks,
                block_size,
                max_requests=limits.max_requests,
                max_chunk_tokens=limits.token_budget,
            ),
            device=device,
        ),
        SchedulerConfig(
            max_active_requests=limits.max_requests,
            max_prefill_requests=limits.max_requests,
            max_batch_requests=limits.max_requests,
            max_round_tokens=limits.token_budget,
            max_forward_tokens=limits.token_budget,
            max_prefill_tokens=limits.token_budget,
            prefill_chunk_size=limits.token_budget,
            max_seq_len=limits.max_seq_len,
        ),
        drafter=create_drafter(model, limits.drafts) if limits.drafts else None,
    )

    @torch.inference_mode()
    def run(prompts: list[list[int]], new_tokens: int) -> Result:
        tokens: list[list[int]] = [[] for _ in prompts]
        times: list[list[float]] = [[] for _ in prompts]
        start = perf_counter()
        states = [
            engine.submit(str(index), prompt, new_tokens)
            for index, prompt in enumerate(prompts)
        ]
        try:
            while engine.has_pending:
                outputs = engine.step()
                now = perf_counter() - start
                for output in outputs:
                    index = int(output.request_id)
                    tokens[index].append(output.token_id)
                    times[index].append(now)
        except torch.OutOfMemoryError:
            # Later, smaller workloads can still run once these are gone.
            for index in range(len(prompts)):
                engine.cancel(str(index))
            # A forward in flight keeps its requests until it retires.
            while engine.has_pending:
                engine.step()
            torch.cuda.empty_cache()
            raise
        if not limits.drafts:
            return tokens, times, None
        drafted = sum(state.stats.drafted_tokens for state in states)
        return tokens, times, (drafted, sum(s.stats.accepted_tokens for s in states))

    kernel = f", {limits.quantized_linear}" if limits.quantized_linear else ""
    return run, f"torch {torch.__version__}{kernel}"


def hf_engine(limits: Limits) -> tuple[Run, str]:
    if limits.drafts:
        raise ValueError("only batches of one can use drafts in generate()")
    import torch
    import transformers
    from transformers import AutoConfig

    from tools.perf import hf_generator

    config = AutoConfig.from_pretrained(limits.model)
    model_type = getattr(transformers, config.architectures[0])
    model = model_type.from_pretrained(limits.model, dtype=torch.bfloat16)
    generate = hf_generator(model.to("cuda").eval())

    @torch.inference_mode()
    def run(prompts: list[list[int]], new_tokens: int) -> Result:
        if len(set(map(len, prompts))) > 1:
            raise ValueError("generate() needs padding for unequal prompts")
        result = generate(prompts, new_tokens)
        return result.tokens, [result.step_times for _ in prompts], None

    return run, transformers.__version__


def vllm_engine(limits: Limits) -> tuple[Run, str]:
    import vllm
    from vllm import EngineArgs, LLMEngine, SamplingParams
    from vllm.sampling_params import RequestOutputKind

    engine = LLMEngine.from_engine_args(
        EngineArgs(
            model=limits.model,
            dtype="bfloat16",
            language_model_only=True,
            max_model_len=limits.max_seq_len,
            max_num_seqs=limits.max_requests,
            max_num_batched_tokens=limits.token_budget,
            gpu_memory_utilization=limits.gpu_memory,
            enable_prefix_caching=False,
            # Counts of drafted and accepted tokens are part of these.
            disable_log_stats=not limits.drafts,
            speculative_config={
                "method": "mtp",
                "num_speculative_tokens": limits.drafts,
            }
            if limits.drafts
            else None,
        )
    )
    submitted = 0

    def count_drafts() -> tuple[int, int]:
        counts = {metric.name: metric for metric in engine.get_metrics()}
        return tuple(
            counts[f"vllm:spec_decode_num_{name}_tokens"].value
            for name in ("draft", "accepted")
        )

    def run(prompts: list[list[int]], new_tokens: int) -> Result:
        nonlocal submitted
        tokens: list[list[int]] = [[] for _ in prompts]
        times: list[list[float]] = [[] for _ in prompts]
        indices = {}
        before = count_drafts() if limits.drafts else None
        start = perf_counter()
        for index, prompt in enumerate(prompts):
            request_id = str(submitted)
            submitted += 1
            indices[request_id] = index
            engine.add_request(
                request_id,
                {"prompt_token_ids": prompt},
                SamplingParams(
                    temperature=0,
                    max_tokens=new_tokens,
                    ignore_eos=True,
                    detokenize=False,
                    output_kind=RequestOutputKind.DELTA,
                ),
            )
        while engine.has_unfinished_requests():
            outputs = engine.step()
            now = perf_counter() - start
            for output in outputs:
                index = indices[output.request_id]
                new = output.outputs[0].token_ids
                tokens[index].extend(new)
                times[index].extend([now] * len(new))
        if before is None:
            return tokens, times, None
        drafted, accepted = (x - y for x, y in zip(count_drafts(), before))
        return tokens, times, (drafted, accepted)

    return run, vllm.__version__


def llama_engine(limits: Limits) -> tuple[Run, str]:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    options = {
        "--model": limits.gguf,
        "--port": port,
        "--gpu-layers": 999,
        "--flash-attn": "on",
        "--parallel": limits.max_requests,
        "--ctx-size": limits.max_requests * (limits.max_seq_len + limits.drafts),
        "--batch-size": max(limits.token_budget, limits.ubatch),
        "--ubatch-size": limits.ubatch,
        # Both only serve prompt reuse, and cost time while prefilling.
        "--ctx-checkpoints": 0,
        "--cache-ram": 0,
    }
    if limits.drafts:
        options |= {"--spec-type": "draft-mtp", "--spec-draft-n-max": limits.drafts}
    flags = []
    if limits.cache_tokens is not None:
        options["--ctx-size"] = min(options["--ctx-size"], limits.cache_tokens)
        # Requests share the cache instead of getting equal parts of it.
        flags = ["--kv-unified"]
    arguments = [*(str(x) for pair in options.items() for x in pair), *flags]
    server = subprocess.Popen(
        [limits.llama_server, *arguments],
        stdout=sys.stderr,
    )
    atexit.register(server.terminate)

    def connect() -> HTTPConnection:
        return HTTPConnection("127.0.0.1", port, timeout=600)

    while True:
        if server.poll() is not None:
            raise RuntimeError("llama-server exited while loading")
        with suppress(ConnectionError):
            connection = connect()
            connection.request("GET", "/health")
            if connection.getresponse().status == 200:
                break
        sleep(0.2)

    def run(prompts: list[list[int]], new_tokens: int) -> Result:
        tokens: list[list[int]] = [[] for _ in prompts]
        times: list[list[float]] = [[] for _ in prompts]
        drafted = accepted = 0
        body = json.dumps(
            {
                "prompt": prompts if len(prompts) > 1 else prompts[0],
                "n_predict": new_tokens,
                "temperature": 0,
                "ignore_eos": True,
                "cache_prompt": False,
                "stream": True,
                "return_tokens": True,
            }
        )
        connection = connect()
        start = perf_counter()
        connection.request(
            "POST", "/completion", body, {"Content-Type": "application/json"}
        )
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(response.read().decode())
        for line in response:
            now = perf_counter() - start
            if not line.startswith(b"data: {"):
                continue
            event = json.loads(line[len(b"data: ") :])
            if "error" in event:
                raise RuntimeError(event["error"])
            # The last event repeats no tokens when streaming.
            new = event["tokens"]
            tokens[event["index"]].extend(new)
            times[event["index"]].extend([now] * len(new))
            if event["stop"]:
                # The server drops tokens at the end that are part of a character.
                missing = event["tokens_predicted"] - len(tokens[event["index"]])
                tokens[event["index"]].extend([-1] * missing)
                times[event["index"]].extend([now] * missing)
                timings = event["timings"]
                drafted += timings.get("draft_n", 0)
                accepted += timings.get("draft_n_accepted", 0)
        connection.close()
        return tokens, times, (drafted, accepted) if limits.drafts else None

    version = subprocess.run(
        [limits.llama_server, "--version"], capture_output=True, text=True, check=True
    )
    first_line = (version.stdout + version.stderr).strip().splitlines()[0]
    return run, first_line.removeprefix("version: ")


ENGINES = {
    "smol": smol_engine,
    "hf": hf_engine,
    "vllm": vllm_engine,
    "llama.cpp": llama_engine,
}


def main() -> None:
    # Engines and their children log to stdout, so keep the pipe to ourselves.
    replies = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    limits = Limits(**json.loads(sys.stdin.readline()))
    run, version = ENGINES[sys.argv[1]](limits)

    def reply(message: dict) -> None:
        print(json.dumps(message), file=replies, flush=True)

    reply({"version": version})
    for line in sys.stdin:
        workload = json.loads(line)
        try:
            tokens, times, drafts = run(workload["prompts"], workload["new_tokens"])
        except Exception as error:  # noqa: BLE001 - the parent reports it and moves on
            reply({"error": f"{type(error).__name__}: {error}"[:300]})
        else:
            message = {"tokens": tokens, "times": times}
            if drafts is not None:
                message["drafted"], message["accepted"] = drafts
            reply(message)


if __name__ == "__main__":
    main()
