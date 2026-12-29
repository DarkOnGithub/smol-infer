"""Ways of weighting and combining hidden states, one row per token.

PyTorch runs each step of these as a pass over memory, in float32. For wide layers
and long prompts, that adds up to more time than attention takes.
"""

from __future__ import annotations

import torch
from torch import Tensor

from smol_infer.kernels.registry import register_kernel
from smol_infer.telemetry import profiled


def _widen(x: Tensor) -> Tensor:
    """Convert to float32, or keep float64."""
    return x.to(torch.promote_types(x.dtype, torch.float32))


@register_kernel(name="sigmoid_gate", variant="torch")
@profiled("sigmoid_gate.torch")
def sigmoid_gate(x: Tensor, gate: Tensor) -> Tensor:
    """Return ``x * sigmoid(gate)`` for ``[tokens, dim]`` inputs."""
    return (_widen(x) * _widen(gate).sigmoid()).to(x.dtype)


@register_kernel(name="softcapped_swiglu", variant="torch")
@profiled("softcapped_swiglu.torch")
def softcapped_swiglu(
    gate: Tensor, up: Tensor, gate_cap: float, up_cap: float
) -> Tensor:
    """Return ``sigmoid(gate) * cap(gate) * cap(up)`` for ``[tokens, dim]`` inputs.

    Here, ``cap(x)`` is ``tanh(x / limit) * limit``.
    """
    wide_gate, wide_up = _widen(gate), _widen(up)
    capped = torch.tanh(wide_gate / gate_cap) * gate_cap * wide_gate.sigmoid()
    return (capped * (torch.tanh(wide_up / up_cap) * up_cap)).to(gate.dtype)


@register_kernel(name="blend_message", variant="torch")
@profiled("blend_message.torch")
def blend_message(
    hidden: Tensor, message: Tensor, forget: Tensor, accept: Tensor
) -> Tensor:
    """Return ``(1 - tanh(forget)) * hidden + tanh(accept) * message``.

    All are ``[tokens, dim]``. The result is float32, or float64 for such inputs.
    """
    kept = (1 - _widen(forget).tanh()) * _widen(hidden)
    return kept + _widen(accept).tanh() * _widen(message)


@register_kernel(name="mix_streams", variant="torch")
@profiled("mix_streams.torch")
def mix_streams(streams: Tensor, gate: Tensor, count: int) -> Tensor:
    """Average ``count`` residual streams, weighted by ``sigmoid(gate)``.

    Both are ``[tokens, count * dim]``. Returns ``[tokens, dim]``.
    """
    gated = _widen(streams) * _widen(gate).sigmoid()
    return gated.unflatten(-1, (count, -1)).mean(dim=-2).to(streams.dtype)


@register_kernel(name="attend_to_states", variant="torch")
@profiled("attend_to_states.torch")
def attend_to_states(query: Tensor, states: Tensor, last: Tensor, eps: float) -> Tensor:
    """Attend from ``[queries, dim]`` to each token's few states.

    Those are the ``[tokens, count, dim]`` in ``states`` and the ``[tokens, dim]`` in
    ``last``. Keys and values are both the states divided by their root mean square.
    Those norms go into the scores and weights instead, which avoids a normalized
    copy. Returns ``[tokens, queries, dim]`` in float32, or float64 for such inputs.
    """
    states = _widen(torch.cat((states, last.unsqueeze(-2)), dim=-2))
    dim = states.shape[-1]
    norms = torch.linalg.vector_norm(states, dim=-1, keepdim=True)
    inverse_rms = (norms.square() / dim + eps).rsqrt()
    scores = (states @ query.to(states.dtype).T) * (inverse_rms * dim**-0.5)
    weights = scores.softmax(dim=-2) * inverse_rms
    return weights.transpose(-1, -2) @ states
