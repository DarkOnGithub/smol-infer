"""Gemma 4's assistants: small models that draft from the target's own cache."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from transformers import Gemma4AssistantForCausalLM, PreTrainedModel
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm

from smol_infer.model.hf.adapter.attention import ATTENTION_NAME, PagedLayer
from smol_infer.model.hf.adapter.gemma4 import replace_norm


def load_assistant(
    model_id: str,
    device: str | torch.device,
    dtype: torch.dtype,
    assistant_id: str | None = None,
) -> Gemma4AssistantForCausalLM:
    """Load the assistant of the target ``model_id``, on the target's device and dtype.

    ``assistant_id`` is a hub ID or local path, by default the target's with
    ``-assistant`` appended.
    """
    if assistant_id is None:
        assistant_id = f"{model_id.rstrip('/')}-assistant"
    assistant = Gemma4AssistantForCausalLM.from_pretrained(assistant_id, dtype=dtype)
    return assistant.to(device)


class Gemma4AssistantHead(nn.Module):
    """Predict a token from the one before it and the hidden state before that.

    The first state is the target's, after its final norm. Later ones are the
    assistant's, projected to the target's size. Its layers compute no keys or
    values: they attend to those of the target's last layer of their type, in the
    target's cache. A draft adds nothing there, so all steps of a round see the
    same history from the same position, that of the newest known token.

    Hugging Face's masks let a query see ``window + 1`` tokens of that history. Here
    it is at most ``window``, because the cache keeps no more than the target needs.
    """

    # Drafting must not reserve or write cache entries.
    reads_target_cache = True

    def __init__(
        self, assistant: Gemma4AssistantForCausalLM, decoder: PreTrainedModel
    ) -> None:
        """Take over ``assistant``. ``decoder`` is the target's, already adapted."""
        super().__init__()
        self._target_size = decoder.config.hidden_size
        if assistant.config.backbone_hidden_size != self._target_size:
            raise ValueError(
                "the assistant is for targets of hidden size "
                f"{assistant.config.backbone_hidden_size}, not {self._target_size}"
            )
        self.assistant = assistant.requires_grad_(False).eval()
        # Unregistered, because it already belongs to the target.
        self._target_embedding = [decoder.embed_tokens]

        # Layers that share keys and values point to the one that stores them.
        layers: dict[str, PagedLayer] = {
            block.self_attn.layer_type: block.self_attn.smol_infer_layer
            for block in decoder.layers
        }
        for block in assistant.model.layers:
            attention = block.self_attn
            attention.smol_infer_layer = layers[attention.layer_type]
        # Our attention function reads the cache instead of these.
        self._no_states = {layer_type: (None, None) for layer_type in layers}
        for module in assistant.model.modules():
            if isinstance(module, Gemma4RMSNorm):
                replace_norm(module, module.weight)
        assistant.model.set_attn_implementation(ATTENTION_NAME)

    def forward(
        self, input_ids: Tensor, positions: Tensor, previous_hidden: Tensor
    ) -> Tensor:
        """Run one step for packed ``[requests]`` tokens.

        ``previous_hidden`` holds the target's states, or what this returned for the
        token before. Returns the state for the output head and, in the same row, its
        projection for the next step.
        """
        # The target's embedding includes its scale.
        embeddings = self._target_embedding[0](input_ids)
        previous = previous_hidden[:, -self._target_size :]
        inputs = self.assistant.pre_projection(torch.cat((embeddings, previous), dim=1))
        hidden = self.assistant.model(
            inputs_embeds=inputs.unsqueeze(0),
            position_ids=positions.unsqueeze(0),
            shared_kv_states=self._no_states,
            use_cache=False,
        ).last_hidden_state.squeeze(0)
        return torch.cat((hidden, self.assistant.post_projection(hidden)), dim=1)

    def compute_logits(self, hidden_states: Tensor) -> Tensor:
        """Return ``[requests, vocab]`` logits for the rows of :meth:`forward`."""
        hidden = hidden_states[:, : -self._target_size]
        weight = self.assistant.lm_head.weight
        embedder = self.assistant.masked_embedding
        if embedder is None:
            return self.assistant.lm_head(hidden)
        # Tokens are divided into clusters, and only the likeliest ones are scored.
        # Hugging Face's version waits for the device to find a value for the rest.
        clusters = embedder.centroids(hidden).topk(embedder.centroid_intermediate_top_k)
        ordering = embedder.token_ordering.view(embedder.num_centroids, -1)
        tokens = ordering[clusters.indices].flatten(1)
        scores = torch.bmm(weight[tokens], hidden.unsqueeze(2)).squeeze(2)
        logits = scores.new_full((hidden.shape[0], embedder.vocab_size), -torch.inf)
        return logits.scatter_(1, tokens, scores)
