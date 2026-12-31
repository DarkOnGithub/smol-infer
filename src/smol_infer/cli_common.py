"""Model options and engine setup shared by generate and serve."""

import argparse

from transformers import GenerationConfig

from smol_infer.config.cache_config import CacheConfig
from smol_infer.config.scheduler_config import SchedulerConfig
from smol_infer.device import default_device
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.generation import GenerationEngine
from smol_infer.model import load_model


def add_model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "model", nargs="?", default="Qwen/Qwen3.5-0.8B", help="hub ID or local path"
    )
    parser.add_argument("--gguf", help="take the weights from this GGUF file")


def load_stop_token_ids(model_id: str) -> list[int]:
    """Include turn endings listed only in the generation config, e.g. Gemma 4."""
    try:
        stop_ids = GenerationConfig.from_pretrained(model_id).eos_token_id
    except OSError:  # The checkpoint has no such file.
        return []
    return [stop_ids] if isinstance(stop_ids, int) else stop_ids or []


def load_engine(
    args: argparse.Namespace,
    scheduler: SchedulerConfig,
    *,
    cache_tokens: int,
    prefix_caching: bool = False,
    state_snapshots: int = CacheConfig.num_state_snapshots,
) -> GenerationEngine:
    """Size the cache for the scheduler's concurrency and largest prefill chunk."""
    device, dtype = default_device()
    model = load_model(args.model, device, dtype, gguf=args.gguf)
    cache = CacheConfig(
        num_blocks=-(-cache_tokens // CacheConfig.block_size),
        max_requests=scheduler.max_active_requests,
        max_chunk_tokens=scheduler.prefill_chunk_size,
        enable_prefix_caching=prefix_caching,
        num_state_snapshots=state_snapshots,
    )
    manager = CacheManager(model.cache_layers(), cache, device=device)
    return GenerationEngine(model, manager, scheduler)
