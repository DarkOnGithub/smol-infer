from collections.abc import Callable
from itertools import chain
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor, nn

from smol_infer.components.mixins import load_model_weights

type TensorReader = Callable[[str], Tensor]
type WeightRemap = Callable[[str, TensorReader], Tensor]


class _SafetensorsWeightLoader:
    def __init__(self, read_weight: TensorReader) -> None:
        self.read_weight = read_weight

    @torch.no_grad()
    def load_module(self, module: nn.Module, *, prefix: str) -> None:
        buffers = (
            (name, buffer)
            for name, buffer in module.named_buffers(recurse=False)
            if name not in module._non_persistent_buffers_set
        )
        for name, target in chain(module.named_parameters(recurse=False), buffers):
            key = f"{prefix}.{name}" if prefix else name
            weight = self.read_weight(key)
            if weight.shape != target.shape:
                raise ValueError(
                    f"Weight {key!r} has shape {tuple(weight.shape)}, "
                    f"expected {tuple(target.shape)}"
                )
            target.copy_(weight)


def load_safetensors_weights(
    model: nn.Module,
    path: str | Path,
    *,
    prefix: str = "",
    remap: WeightRemap | None = None,
) -> None:
    """Load a single local safetensors checkpoint into an initialized model.

    By default, each parameter or persistent buffer reads its dotted name
    (including ``prefix``) from the checkpoint. Supply ``remap(target_name,
    read_tensor)`` to read different checkpoint keys or transform tensors
    before copying. The reader returns CPU tensors and is only valid during
    loading. The model keeps its tensor objects, devices, and dtypes.

    Missing or shape-incompatible weights raise; unused keys are ignored.
    """
    with safe_open(str(path), framework="pt", device="cpu") as checkpoint:
        keys = set(checkpoint.keys())

        def read_tensor(key: str) -> Tensor:
            if key not in keys:
                raise KeyError(f"Checkpoint {str(path)!r} has no tensor named {key!r}")
            return checkpoint.get_tensor(key)

        def read_weight(key: str) -> Tensor:
            return read_tensor(key) if remap is None else remap(key, read_tensor)

        load_model_weights(model, _SafetensorsWeightLoader(read_weight), prefix=prefix)
