"""Load Qwen4 mixture-of-experts checkpoints, in bfloat16 or FP8.

Hugging Face's own loader would unpack FP8 weights on devices before SM89. It also
leaves no way to keep the n-gram table, which is larger than some devices, in host
memory once the model moves.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from torch import Tensor, nn
from transformers import PreTrainedConfig, Qwen4MoeForCausalLM
from transformers.integrations.finegrained_fp8 import FP8Embedding
from transformers.modeling_layers import MtpModel
from transformers.utils import ContextManagers

from smol_infer.kernels.quantized import pack_block_float
from smol_infer.model.hf.qwen4.adapter import use_expert_kernel

_EXPERT = re.compile(
    r"(?P<path>.+\.mlp\.experts)\.(?P<expert>\d+)"
    r"\.(?P<projection>gate|up|down)_proj\.(?P<part>weight|weight_scale_inv)"
)
_SHARD = re.compile(r"(?P<path>.+\.ngram_embedding)\.shard_(?P<shard>\d+)\.weight")
# Modules of the MTP head in checkpoints, and in Hugging Face's ``MtpModel``.
_MTP_MODULES = {
    "mtp.fc_embedding.": "layers.0.e_proj.",
    "mtp.fc_hidden.": "layers.0.h_proj.",
    "mtp.pre_fc_norm_embedding.": "layers.0.enorm.",
    "mtp.pre_fc_norm_hidden.": "layers.0.hnorm.",
    "mtp.hyper_connection_mixer.": "layers.0.hyper_connection_mixer.",
    "mtp.layers.0.": "layers.0.mtp_block.",
}


def load_qwen4(
    model_id: str,
    config: PreTrainedConfig,
    device: torch.device,
    dtype: torch.dtype,
    table_device: torch.device | None = None,
) -> Qwen4MoeForCausalLM:
    """Build the text model of a checkpoint from the hub or a local path.

    FP8 experts stay quantized, and ``dtype`` applies to everything else on
    ``device``. The n-gram table keeps the checkpoint's dtype if that is FP8, and is
    placed on ``table_device``, by default the host.

    Raises:
        ValueError: If the checkpoint lacks a weight, or has one of another shape.
    """
    # The model keeps its config, and the adapter changes it.
    text_config = deepcopy(config.get_text_config())
    with torch.device("meta"):
        model = Qwen4MoeForCausalLM._from_config(text_config, dtype=dtype)
    table_device = torch.device("cpu") if table_device is None else table_device
    experts = _ExpertStacks(model, device)
    for name, checkpoint in _checkpoint_tensors(model_id):
        if name.startswith(("mtp.", "model.visual.")):
            continue
        # The text model alone has no part named after it.
        parameter = name.replace("model.language_model.", "model.", 1)
        if shard := _SHARD.fullmatch(parameter):
            tensor = checkpoint.get_tensor(name)
            _fill_table(
                model, shard["path"], int(shard["shard"]), tensor, dtype, table_device
            )
        elif match := _EXPERT.fullmatch(parameter):
            experts.add(match, checkpoint.get_tensor(name))
        elif parameter.endswith(".ngram_embedding.weight_scale"):
            path_, _, _ = parameter.rpartition(".")
            table = _fp8_table(model, path_, dtype)
            scale = checkpoint.get_tensor(name).to(table_device, torch.float32)
            table.weight_scale = nn.Parameter(scale, requires_grad=False)
        else:
            tensor = checkpoint.get_tensor(name)
            _install(model, parameter, tensor.to(device), dtype)
    # The only state that checkpoints leave out.
    rotary = model.model.rotary_emb
    model.model.rotary_emb = type(rotary)(text_config).to(device)
    _check_complete(model, model_id)
    return model.requires_grad_(False).eval()


def load_qwen4_mtp(model_id: str, model: Qwen4MoeForCausalLM) -> MtpModel:
    """Load the MTP head of the checkpoint that ``model`` came from.

    It shares the embeddings, rotary embedding, and output projection of ``model``,
    and takes its device and dtype. FP8 experts stay quantized. Call this before the
    adapter takes over ``model``.

    Raises:
        ValueError: If the checkpoint has no head of one layer, or lacks a weight.
    """
    if model.config.num_mtp_layers != 1:
        raise ValueError(f"{model_id} has no MTP head with one layer")
    device, dtype = model.lm_head.weight.device, model.lm_head.weight.dtype
    # As in ``MtpModel.from_pretrained``: new parameters are empty, and the shared
    # ones keep their values.
    with ContextManagers(MtpModel.get_init_context(dtype, False, False, None)):
        head = MtpModel(model, 1)
    experts = _ExpertStacks(head, device)
    for name, checkpoint in _checkpoint_tensors(model_id):
        if not name.startswith("mtp."):
            continue
        parameter = _mtp_parameter_name(name)
        if match := _EXPERT.fullmatch(parameter):
            experts.add(match, checkpoint.get_tensor(name))
        else:
            tensor = checkpoint.get_tensor(name)
            _install(head, parameter, tensor.to(device), dtype)
    _check_complete(head, model_id)
    return head.requires_grad_(False).eval()


def _checkpoint_tensors(model_id: str) -> Iterator[tuple[str, Any]]:
    """Yield the name of every tensor with the open file that holds it."""
    path = Path(model_id)
    if not path.is_dir():
        path = Path(snapshot_download(model_id, allow_patterns="*.safetensors"))
    for file in sorted(path.glob("*.safetensors")):
        with safe_open(str(file), framework="pt") as checkpoint:
            for name in sorted(checkpoint.keys()):
                yield name, checkpoint


def _mtp_parameter_name(name: str) -> str:
    for theirs, ours in _MTP_MODULES.items():
        if name.startswith(theirs):
            return ours + name.removeprefix(theirs)
    raise ValueError(f"unexpected MTP weight {name!r}")


def _check_complete(model: nn.Module, model_id: str) -> None:
    missing = [
        name
        for name, tensor in (*model.named_parameters(), *model.named_buffers())
        if tensor.is_meta
    ]
    if missing:
        raise ValueError(f"{model_id} has no weights for {', '.join(missing)}")


def _install(model: nn.Module, name: str, tensor: Tensor, dtype: torch.dtype) -> None:
    """Replace the parameter or buffer ``name``, casting floats to ``dtype``."""
    path, _, attribute = name.rpartition(".")
    owner = model.get_submodule(path)
    expected = getattr(owner, attribute)
    if expected.shape != tensor.shape:
        raise ValueError(
            f"{name!r} should have shape {tuple(expected.shape)}, "
            f"got {tuple(tensor.shape)}"
        )
    if tensor.is_floating_point():
        tensor = tensor.to(dtype)
    if isinstance(expected, nn.Parameter):
        tensor = nn.Parameter(tensor, requires_grad=False)
    setattr(owner, attribute, tensor)


class _FP8Table(FP8Embedding):
    """An FP8 table whose float32 scale does not decide the dtype of lookups.

    Hugging Face's returns that of the scale, which would then have to be rounded
    to the model's.
    """

    def __init__(self, rows: int, columns: int, dtype: torch.dtype) -> None:
        super().__init__(rows, columns)
        self._output_dtype = dtype

    def forward(self, input: Tensor) -> Tensor:
        rows = nn.Embedding.forward(self, input)
        return (rows.float() * self.weight_scale).to(self._output_dtype)


def _fp8_table(model: nn.Module, path: str, dtype: torch.dtype) -> _FP8Table:
    """Return the FP8 table at ``path``, which replaces a dense one if needed.

    Its lookups return ``dtype``.
    """
    table: Any = model.get_submodule(path)
    if not isinstance(table, _FP8Table):
        with torch.device("meta"):
            table = _FP8Table(table.num_embeddings, table.embedding_dim, dtype)
        model.set_submodule(path, table)
    return table


def _fill_table(
    model: nn.Module,
    path: str,
    shard: int,
    rows: Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    """Copy one of the table's equally long shards into place."""
    if rows.dtype == torch.float8_e4m3fn:
        table: Any = _fp8_table(model, path, dtype)
        dtype = rows.dtype
    else:
        table = model.get_submodule(path)
    if table.weight.is_meta:
        weight = torch.empty(table.weight.shape, dtype=dtype, device=device)
        table.weight = nn.Parameter(weight, requires_grad=False)
    start = shard * rows.shape[0]
    table.weight.data[start : start + rows.shape[0]].copy_(rows)


class _ExpertStacks:
    """Collect the FP8 matrices of each layer's experts, and pack complete layers.

    Checkpoints store every matrix by itself. Packing layer by layer needs little
    more memory than the packed weights.
    """

    def __init__(self, model: nn.Module, device: torch.device) -> None:
        self._model = model
        self._device = device
        self._parts: dict[str, dict[tuple[str, str, int], Tensor]] = {}

    def add(self, match: re.Match[str], tensor: Tensor) -> None:
        path = match["path"]
        parts = self._parts.setdefault(path, {})
        key = (match["projection"], match["part"], int(match["expert"]))
        parts[key] = tensor.to(self._device)
        experts: Any = self._model.get_submodule(path)
        # Gate, up, and down each have codes and scales.
        if len(parts) == 6 * experts.num_experts:
            self._install(experts, self._parts.pop(path))

    def _install(self, experts: Any, parts: dict[tuple[str, str, int], Tensor]) -> None:
        def stack(projection: str, part: str) -> Tensor:
            return torch.stack(
                [
                    parts.pop((projection, part, expert))
                    for expert in range(experts.num_experts)
                ]
            )

        def stack_rows(part: str) -> Tensor:
            return torch.cat((stack("gate", part), stack("up", part)), dim=1)

        for name, codes, scale in (
            ("gate_up_proj", stack_rows("weight"), stack_rows("weight_scale_inv")),
            (
                "down_proj",
                stack("down", "weight"),
                stack("down", "weight_scale_inv"),
            ),
        ):
            expected = getattr(experts, name).shape
            if codes.shape != expected:
                raise ValueError(
                    f"Expert weights {name!r} should have shape {tuple(expected)}, "
                    f"got {tuple(codes.shape)}"
                )
            weight = pack_block_float(
                codes, scale.float(), scale_rows=128, scale_columns=128
            )
            # Packed weights are not parameters, so the module must forget its own.
            delattr(experts, name)
            setattr(experts, name, weight)
        use_expert_kernel(experts)
