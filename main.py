import sys
from math import ceil
from typing import cast

from transformers import AutoTokenizer, PreTrainedTokenizerBase

from smol_infer.config.cache_config import CacheConfig
from smol_infer.config.scheduler_config import SchedulerConfig
from smol_infer.config.utils import get_stop_token_ids
from smol_infer.device import default_device
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.generation import GenerationEngine
from smol_infer.model import load_model

DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"
MAX_NEW_TOKENS = 32
CACHE_BLOCK_SIZE = 16


def main() -> None:
    model_id = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL_ID
    gguf = sys.argv[2] if len(sys.argv) > 2 else None
    device, dtype = default_device()
    tokenizer = cast(PreTrainedTokenizerBase, AutoTokenizer.from_pretrained(model_id))
    model = load_model(model_id, device, dtype, gguf=gguf)

    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Explain how caching speeds up decoding."}],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=False,
    )
    prompt_tokens = tokenizer(prompt, return_tensors="pt").input_ids[0].tolist()
    num_blocks = ceil((len(prompt_tokens) + MAX_NEW_TOKENS) / CACHE_BLOCK_SIZE)
    cache_manager = CacheManager(
        model.cache_layers(),
        CacheConfig(
            num_blocks=num_blocks,
            block_size=CACHE_BLOCK_SIZE,
            max_requests=1,
        ),
        device=device,
    )
    stop_token_ids = get_stop_token_ids(tokenizer, model.model_config.get_text_config())
    engine = GenerationEngine(
        model,
        cache_manager,
        SchedulerConfig(
            max_active_requests=1,
            max_prefill_requests=1,
            max_seq_len=len(prompt_tokens) + MAX_NEW_TOKENS,
        ),
    )
    try:
        state = engine.submit("main", prompt_tokens, MAX_NEW_TOKENS, stop_token_ids)
        while engine.has_pending:
            engine.step()
        print(tokenizer.decode(state.output_token_ids, skip_special_tokens=True))
    finally:
        engine.close()


if __name__ == "__main__":
    main()
