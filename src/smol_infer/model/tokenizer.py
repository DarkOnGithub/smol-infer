from pathlib import Path
from typing import cast

from transformers import AutoConfig, AutoTokenizer, PreTrainedTokenizerBase

# Checkpoints whose top-level tokenizer needs remote code, and the folder of the one
# that Transformers can load, which also has the chat template.
_SUBFOLDERS = {"qwen4_moe": "tokenizer-compat"}


def load_tokenizer(model_id: str) -> PreTrainedTokenizerBase:
    """Load the tokenizer of a Hugging Face checkpoint, from the hub or a local path."""
    subfolder = _SUBFOLDERS.get(AutoConfig.from_pretrained(model_id).model_type, "")
    path = Path(model_id)
    if path.is_dir() and not (path / subfolder).is_dir():
        # Local copies can have the files moved to the top.
        subfolder = ""
    tokenizer = AutoTokenizer.from_pretrained(model_id, subfolder=subfolder)
    return cast(PreTrainedTokenizerBase, tokenizer)
