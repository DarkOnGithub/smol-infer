from __future__ import annotations

import torch
from torch import Tensor, einsum

from smol_infer.kernels.registry import register_kernel
from smol_infer.telemetry import profiled


def _l2_normalize(x: Tensor, eps: float = 1e-6) -> Tensor:
    """Normalize the last dimension with eps inside the root, as Qwen3.5 does.

    ``F.normalize`` clamps the norm instead, which diverges for small vectors.
    """
    return x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True) + eps)


@register_kernel(
    name="gated_delta_rule",
    backends={"cpu", "cuda"},
    variant="torch",
)
@profiled("gated_delta_rule.torch")
def gated_delta_rule(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    log_decay: Tensor,
    beta: Tensor,
    initial_state: Tensor | None = None,
    output_final_state: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Apply decay and rank-one delta updates to [batch, time, heads, dim]."""
    batch_size, _, num_heads, key_dim = q.shape
    state_shape = (batch_size, num_heads, key_dim, v.shape[-1])
    if initial_state is None:
        state = torch.zeros(state_shape, dtype=torch.float32, device=v.device)
    else:
        if initial_state.shape != state_shape:
            raise ValueError(f"initial_state must have shape {state_shape}")
        if initial_state.device != v.device:
            raise ValueError("initial_state must be on the same device as q, k, and v")
        state = initial_state.float()

    output_dtype = v.dtype
    q = _l2_normalize(q.float()) * (key_dim**-0.5)
    k = _l2_normalize(k.float())
    v = v.float()
    decay = log_decay.float().exp()
    beta = beta.float()
    if q.shape[1] == 0:
        output = v.to(output_dtype)
        return (output, state) if output_final_state else output

    outputs: list[Tensor] = []
    for time in range(q.shape[1]):
        q_t = q[:, time]
        k_t = k[:, time]
        v_t = v[:, time]
        decay_t = decay[:, time]
        beta_t = beta[:, time]

        state = state * decay_t[:, :, None, None]
        prediction = einsum("bhk,bhkv->bhv", k_t, state)
        delta = (v_t - prediction) * beta_t[:, :, None]
        state = state + einsum("bhk,bhv->bhkv", k_t, delta)
        outputs.append(einsum("bhk,bhkv->bhv", q_t, state))

    output = torch.stack(outputs, dim=1).to(output_dtype)
    if output_final_state:
        return output, state
    return output
