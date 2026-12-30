"""Time greedy generation the same way for different models.

A generator takes equal-length prompts and an output length, and returns a
:class:`Generation`. Wrap each model in one, then pass them to :func:`compare`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from statistics import median
from time import perf_counter

import torch
from transformers import GenerationConfig, PreTrainedModel, StoppingCriteria

from smol_infer.config.cache_config import CacheConfig
from smol_infer.config.scheduler_config import SchedulerConfig
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.generation import GenerationEngine
from smol_infer.model import BaseModel
from smol_infer.telemetry import Telemetry


@dataclass(frozen=True, slots=True)
class Generation:
    """Output tokens per request and seconds until each step reached the host."""

    tokens: list[list[int]]
    step_times: list[float]
    # Bytes above what was allocated before the run; None on CPU.
    peak_memory: int | None

    @property
    def ttft(self) -> float:
        return self.step_times[0]

    @property
    def decode_step(self) -> float:
        """Median seconds per decode step, each producing one token per request."""
        return median(after - before for before, after in pairwise(self.step_times))

    @property
    def decode_tokens_per_second(self) -> float:
        steps = len(self.step_times) - 1
        elapsed = self.step_times[-1] - self.step_times[0]
        return len(self.tokens) * steps / elapsed

    def matching_tokens(self, other: Generation) -> int:
        """Tokens equal to ``other``'s before each request first diverges."""
        total = 0
        for ours, theirs in zip(self.tokens, other.tokens):
            for a, b in zip(ours, theirs):
                if a != b:
                    break
                total += 1
        return total


type Generator = Callable[[Sequence[Sequence[int]], int], Generation]


def _start_memory(device: torch.device) -> int:
    if device.type != "cuda":
        return 0
    torch.cuda.reset_peak_memory_stats(device)
    return torch.cuda.memory_allocated(device)


def _peak_memory(device: torch.device, baseline: int) -> int | None:
    if device.type != "cuda":
        return None
    return torch.cuda.max_memory_allocated(device) - baseline


def engine_generator(
    model: BaseModel,
    block_size: int = 16,
    telemetry: Telemetry | None = None,
    paged_attention: str | None = None,
    device_graphs: bool = True,
) -> Generator:
    """Generate with ``GenerationEngine``, prefilling the batch in one forward.

    Cache preallocation is excluded from the times but included in the memory.
    """
    device = next(model.parameters()).device
    layers = model.cache_layers()

    def generate(prompts: Sequence[Sequence[int]], new_tokens: int) -> Generation:
        batch_size, prompt_length = len(prompts), len(prompts[0])
        max_seq_len = prompt_length + new_tokens
        baseline = _start_memory(device)
        blocks = batch_size * ((max_seq_len + block_size - 1) // block_size)
        engine = GenerationEngine(
            model,
            CacheManager(
                layers,
                CacheConfig(
                    blocks,
                    block_size,
                    max_requests=batch_size,
                    max_chunk_tokens=prompt_length,
                ),
                device=device,
                paged_attention=paged_attention,
            ),
            SchedulerConfig(
                max_active_requests=batch_size,
                max_prefill_requests=batch_size,
                max_batch_requests=batch_size,
                max_round_tokens=batch_size * prompt_length,
                max_forward_tokens=batch_size * prompt_length,
                prefill_chunk_size=prompt_length,
                max_seq_len=max_seq_len,
            ),
            telemetry=telemetry,
            device_graphs=device_graphs,
        )
        try:
            start = perf_counter()
            states = [
                engine.submit(str(index), prompt, new_tokens)
                for index, prompt in enumerate(prompts)
            ]
            step_times = []
            while engine.has_pending:
                engine.step()
                step_times.append(perf_counter() - start)
        finally:
            engine.close()
        return Generation(
            [state.output_token_ids for state in states],
            step_times,
            _peak_memory(device, baseline),
        )

    return generate


class _StepClock(StoppingCriteria):
    """Record when each token reaches the host; never stops generation."""

    def __init__(self) -> None:
        self.times: list[float] = []

    def __call__(self, input_ids, scores, **kwargs):
        # Our engine also reads every token back before its next step.
        input_ids[:, -1].tolist()
        self.times.append(perf_counter())
        return torch.zeros(len(input_ids), dtype=torch.bool, device=input_ids.device)


def hf_generator(model: PreTrainedModel) -> Generator:
    """Generate with Hugging Face ``generate``.

    Replaces the model's generation config with greedy decoding and no stop
    tokens, so that every run produces the requested length.
    """
    model.generation_config = GenerationConfig(do_sample=False, pad_token_id=0)

    def generate(prompts: Sequence[Sequence[int]], new_tokens: int) -> Generation:
        baseline = _start_memory(model.device)
        clock = _StepClock()
        start = perf_counter()
        input_ids = torch.tensor(prompts, device=model.device)
        output = model.generate(
            input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=new_tokens,
            stopping_criteria=[clock],
        )
        return Generation(
            output[:, input_ids.shape[1] :].tolist(),
            [time - start for time in clock.times],
            _peak_memory(model.device, baseline),
        )

    return generate


@torch.inference_mode()
def compare(
    generators: Mapping[str, Generator],
    prompts: Sequence[Sequence[int]],
    new_tokens: int,
    repeats: int = 3,
) -> dict[str, Generation]:
    """Return each generator's median run by total time, after one warmup.

    Runs alternate between generators so that thermal and clock drift affects
    them equally.
    """
    for generate in generators.values():
        generate(prompts, new_tokens)
    runs: dict[str, list[Generation]] = {name: [] for name in generators}
    for _ in range(repeats):
        for name, generate in generators.items():
            runs[name].append(generate(prompts, new_tokens))
    return {
        name: sorted(results, key=lambda run: run.step_times[-1])[repeats // 2]
        for name, results in runs.items()
    }
