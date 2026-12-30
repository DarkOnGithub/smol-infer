"""Compare our engine and vLLM with Transformers at every token of a checkpoint.

``python -m tools.parity /tmp/reduced/gemma4-moe`` scores the same sequences with
each engine and compares whole next-token distributions. Transformers in float32 is
the reference. Its own bfloat16 result shows how much rounding alone explains.
Random weights turn that rounding into many different tokens. ``--dtype float32``
is therefore the sharper test, but runs our reference kernels instead of the fast ones.

Engines run one after another, each in its own process, so only one model is ever on
the GPU. Write reduced checkpoints of large models with ``tools.reduced``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from transformers import AutoConfig

from tools.report import format_table

VLLM_PYTHON = Path.home() / ".cache/smol-infer-bench/vllm/bin/python"
# Uneven, and on both sides of the reduced windows. Qwen 4 also needs prompts longer
# than its budget of 2048, which vLLM's kernels do not let us reduce.
PROMPT_LENGTHS = (1, 7, 30, 75, 150)
CHUNK = 29


def _prompts(vocab: int, eos: int, lengths: list[int]) -> list[list[int]]:
    generator = torch.Generator().manual_seed(1)
    prompts = [
        torch.randint(4, vocab, (length,), generator=generator).tolist()
        for length in lengths
    ]
    if eos < vocab:
        # Some models reset part of their state there.
        for prompt in prompts:
            if len(prompt) > 60:
                prompt[60] = eos
    return prompts


def _load_reference(path: str, dtype: torch.dtype) -> Any:
    import transformers

    config = AutoConfig.from_pretrained(path)
    model_type = getattr(transformers, config.architectures[0])
    return model_type.from_pretrained(path, dtype=dtype).to("cuda").eval()


@torch.inference_mode()
def run_reference(request: dict[str, Any]) -> dict[str, Any]:
    """Extend the prompts greedily in bfloat16, then score them in both dtypes."""
    results: dict[str, Any] = {}
    model = _load_reference(request["model"], torch.bfloat16)
    sequences = []
    for prompt in request["prompts"]:
        output = model.generate(
            torch.tensor([prompt], device="cuda"),
            max_new_tokens=request["new_tokens"],
            do_sample=False,
            eos_token_id=None,
            pad_token_id=0,
        )
        sequences.append(output[0].tolist())
    results["sequences"] = sequences

    def score() -> list[Tensor]:
        return [
            model(input_ids=torch.tensor([sequence], device="cuda"), use_cache=False)
            .logits[0, :-1]
            .float()
            .log_softmax(-1)
            .cpu()
            for sequence in sequences
        ]

    results["bfloat16"] = score()
    del model
    torch.cuda.empty_cache()
    model = _load_reference(request["model"], torch.float32)
    results["float32"] = score()
    return results


@torch.inference_mode()
def run_ours(request: dict[str, Any]) -> dict[str, Any]:
    """Score packed chunks and decodes, then generate with the engine."""
    from smol_infer.config.cache_config import CacheConfig
    from smol_infer.config.scheduler_config import SchedulerConfig
    from smol_infer.engine.cache.cache_manager import CacheManager
    from smol_infer.engine.generation import GenerationEngine
    from smol_infer.model import ForwardContext, load_model

    device = torch.device("cuda")
    dtype = getattr(torch, request["dtype"])
    model = load_model(request["model"], device, dtype, "transformers")
    sequences = request["sequences"]
    count = len(sequences)
    config = CacheConfig(
        num_blocks=count * (max(map(len, sequences)) // 16 + 1), max_requests=count
    )

    def score() -> list[Tensor]:
        manager = CacheManager(model.cache_layers(), config, device)
        caches = [manager.create_request_cache() for _ in sequences]
        scores: list[list[Tensor]] = [[] for _ in sequences]
        while True:
            pack = []
            for index, (sequence, cache) in enumerate(zip(sequences, caches)):
                start = cache.cached_seq_len
                prompt = len(request["prompts"][index])
                # Prompts run in chunks and outputs token by token, as when serving.
                size = min(CHUNK, prompt - start) if start < prompt else 1
                if start < len(sequence) - 1:
                    pack.append((index, start, size))
            if not pack:
                return [torch.cat(rows) for rows in scores]
            tokens = [
                token
                for index, start, size in pack
                for token in sequences[index][start : start + size]
            ]
            positions = [
                position
                for _, start, size in pack
                for position in range(start, start + size)
            ]
            context = manager.create_cache_context(
                [manager.reserve(caches[index], size) for index, _, size in pack]
            )
            hidden = model(
                torch.tensor(tokens, device=device),
                torch.tensor(positions, device=device),
                forward_context=ForwardContext(cache=context),
            )
            logits = model.compute_logits(hidden).float().log_softmax(-1).cpu()
            for (index, _, size), rows in zip(
                pack, logits.split([size for *_, size in pack])
            ):
                caches[index].advance(size)
                scores[index].append(rows)

    logprobs = [rows[: len(sequence) - 1] for rows, sequence in zip(score(), sequences)]
    engine = GenerationEngine(
        model,
        CacheManager(model.cache_layers(), config, device),
        SchedulerConfig(
            max_active_requests=count,
            prefill_chunk_size=CHUNK,
            max_seq_len=request["max_seq_len"],
        ),
    )
    states = [
        engine.submit(str(index), prompt, request["new_tokens"])
        for index, prompt in enumerate(request["prompts"])
    ]
    while engine.has_pending:
        engine.step()
    engine.close()
    tokens = [list(state.output_token_ids) for state in states]
    return {"logprobs": logprobs, "tokens": tokens}


def _run(name: str, request: dict[str, Any], python: str | Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / "result.pt"
        if name == "vllm":
            command = [python, Path(__file__).with_name("parity_vllm.py")]
        else:
            command = [python, "-m", "tools.parity", "--worker", name]
        subprocess.run(
            [str(part) for part in command],
            input=json.dumps(request | {"output": str(output)}) + "\n",
            text=True,
            check=True,
            stdout=sys.stderr,
        )
        return torch.load(output)


def _compare(
    name: str, logprobs: list[Tensor], reference: dict[str, Any]
) -> tuple[str, ...]:
    """Summarize the total variation distance between distributions per token."""
    exact = torch.cat(reference["float32"])
    ours = torch.cat(logprobs)
    distance = (ours.exp() - exact.exp()).abs().sum(-1) / 2
    worst = int(distance.argmax())
    lengths = [len(rows) for rows in reference["float32"]]
    sequence = 0
    while worst >= lengths[sequence]:
        worst -= lengths[sequence]
        sequence += 1
    same = (ours.argmax(-1) == exact.argmax(-1)).float().mean()
    return (
        name,
        f"{distance.mean():.2e}",
        f"{distance.max():.2e}",
        f"{sequence}:{worst}",
        f"{same:.1%}",
    )


def _agreement(tokens: list[list[int]], reference: dict[str, Any]) -> str:
    """Leading greedy tokens equal to those of Transformers, per request."""
    counts = []
    for ours, sequence in zip(tokens, reference["sequences"]):
        expected = sequence[len(sequence) - len(ours) :]
        pairs = zip(ours, expected)
        equal = next((i for i, (a, b) in enumerate(pairs) if a != b), len(ours))
        counts.append(f"{equal}/{len(ours)}")
    return " ".join(counts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?")
    parser.add_argument(
        "--engines", nargs="+", choices=("ours", "vllm"), default=["ours", "vllm"]
    )
    parser.add_argument("--new-tokens", type=int, default=48)
    parser.add_argument(
        "--prompt-lengths", nargs="+", type=int, default=list(PROMPT_LENGTHS)
    )
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--gpu-memory", type=float, default=0.5)
    parser.add_argument("--vllm-python", type=Path, default=VLLM_PYTHON)
    parser.add_argument("--vllm-options", type=json.loads, default={})
    parser.add_argument("--worker", choices=("reference", "ours"))
    args = parser.parse_args()
    if args.worker:
        request = json.loads(sys.stdin.readline())
        run = {"reference": run_reference, "ours": run_ours}[args.worker]
        torch.save(run(request), request["output"])
        return

    text = AutoConfig.from_pretrained(args.model).get_text_config()
    eos = text.eos_token_id
    # Some checkpoints pad their output head.
    vocab = getattr(text, "unpadded_vocab_size", text.vocab_size)
    prompts = _prompts(
        vocab,
        eos[0] if isinstance(eos, list) else eos,
        args.prompt_lengths,
    )
    request = {
        "model": args.model,
        "prompts": prompts,
        "new_tokens": args.new_tokens,
        "vocab": vocab,
        "max_seq_len": max(args.prompt_lengths) + args.new_tokens + 2,
        "dtype": args.dtype,
        "gpu_memory": args.gpu_memory,
        "options": args.vllm_options,
    }
    reference = _run("reference", request, sys.executable)
    request["sequences"] = reference["sequences"]
    rows = [_compare("transformers bfloat16", reference["bfloat16"], reference)]
    greedy = {}
    for name in args.engines:
        python = args.vllm_python if name == "vllm" else sys.executable
        result = _run(name, request, python)
        rows.append(_compare(f"{name} {args.dtype}", result["logprobs"], reference))
        greedy[name] = _agreement(result["tokens"], reference)
    print(f"{args.model}: distance to transformers float32, per token")
    headers = ("engine", "mean", "max", "worst at", "same top token")
    print(format_table(headers, rows))
    for name, counts in greedy.items():
        print(f"{name} greedy tokens equal to transformers bfloat16: {counts}")


if __name__ == "__main__":
    main()
