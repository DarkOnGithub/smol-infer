"""Recurrent layers: any module that keeps its states in Hugging Face's cache."""

from __future__ import annotations

from typing import Any

from torch import Tensor, nn
from transformers.cache_utils import LinearAttentionLayer

from smol_infer.components.mixins.attention_mixin import (
    CacheRetention,
    CacheSpec,
    TensorSpec,
)
from smol_infer.engine.cache.context import States
from smol_infer.model.hf.adapter.layer import EngineLayer


class RecurrentLayer(LinearAttentionLayer, EngineLayer):
    """Hold the states of the rows that a recurrent module is processing."""

    def __init__(self, probed: LinearAttentionLayer, module: nn.Module) -> None:
        """Take shapes from a used cache layer and wrap the ``module`` using it."""
        super().__init__(number_of_states=probed.number_of_states)
        self._names = [
            (kind, index)
            for kind in ("conv_states", "recurrent_states")
            for index, state in getattr(probed, kind).items()
            if state is not None
        ]
        states = [getattr(probed, kind)[index] for kind, index in self._names]
        self.spec = CacheSpec(
            tensors=tuple(
                TensorSpec(f"{kind}.{index}", tuple(state.shape[1:]), state.dtype)
                for (kind, index), state in zip(self._names, states)
            ),
            retention=CacheRetention.RECURRENT,
        )
        self.conv_kernel_size = dict(probed.conv_kernel_size)
        for index in range(self.number_of_states):
            self.is_conv_states_initialized[index] = True
            self.is_recurrent_states_initialized[index] = True
            # New requests start from zeros, which equals having no state.
            self.has_previous_state[index] = True
        self._split_requests(module)

    def _split_requests(self, module: nn.Module) -> None:
        """Make ``module`` process each request of a pack separately."""
        original = module.forward

        def forward(hidden_states: Tensor, *args: Any, **kwargs: Any) -> Tensor:
            def step(states: States, batch: Tensor) -> tuple[Tensor, States]:
                self._load(states)
                output = original(batch, *args, **kwargs)
                return output, self._unload()

            packed = hidden_states[0]
            return self.context.run_recurrent(self, step, packed).unsqueeze(0)

        module.forward = forward

    def _load(self, states: States) -> None:
        for (kind, index), state in zip(self._names, states):
            getattr(self, kind)[index] = state

    def _unload(self) -> States:
        states = tuple(getattr(self, kind)[index] for kind, index in self._names)
        for kind, index in self._names:
            getattr(self, kind)[index] = None
        return states
