"""Load the multi-token prediction head that a Hugging Face model leaves out."""

from __future__ import annotations

from transformers import PreTrainedModel
from transformers.modeling_layers import MtpModel


def load_mtp(model: PreTrainedModel) -> MtpModel:
    """Load the head from the checkpoint of ``model``, on its device and dtype.

    The head shares the embeddings and output projection of ``model``. Call this
    before the adapter takes over ``model``.

    Raises:
        ValueError: If the checkpoint has no head.
    """
    config = model.config.get_text_config()
    if getattr(config, "num_mtp_layers", None) is None:
        # Transformers can run Qwen3.5's head, but does not read its config names.
        num_layers = getattr(config, "mtp_num_hidden_layers", None)
        if not num_layers:
            raise ValueError(f"{type(model).__name__} checkpoint has no MTP head")
        config.num_mtp_layers = num_layers
        config.mtp_layer_types = ["full_attention"] * num_layers
    return MtpModel.from_pretrained(model, device_map={"": model.device})
