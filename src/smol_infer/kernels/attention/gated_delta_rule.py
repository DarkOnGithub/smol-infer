from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from smol_infer.kernels.registry import register_kernel
from smol_infer.telemetry import profiled

# Larger chunks launch fewer operations, but work and memory within a chunk grow
# with its square.
CHUNK_SIZE = 64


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
    """Apply decay and rank-one delta updates to [batch, time, heads, dim].

    With normalized ``q`` and ``k``, each head's state follows::

        delta[t] = beta[t] * (v[t] - k[t] @ (decay[t] * state[t - 1]))
        state[t] = decay[t] * state[t - 1] + outer(k[t], delta[t])
        output[t] = q[t] @ state[t]

    ``log_decay`` and ``beta`` are ``[batch, time, heads]``. States are float32
    ``[batch, heads, key_dim, value_dim]``; ``initial_state`` is not modified.
    ``q`` and ``k`` may have fewer heads than the rest, each then serving equally
    many consecutive value heads.
    """
    batch_size, length, num_key_heads, key_dim = q.shape
    num_heads, value_dim = v.shape[2:]
    if num_key_heads != num_heads:
        q, k = (x.repeat_interleave(num_heads // num_key_heads, dim=2) for x in (q, k))
    state_shape = (batch_size, num_heads, key_dim, value_dim)
    if initial_state is None:
        state = torch.zeros(state_shape, dtype=torch.float32, device=v.device)
    else:
        if initial_state.shape != state_shape:
            raise ValueError(f"initial_state must have shape {state_shape}")
        if initial_state.device != v.device:
            raise ValueError("initial_state must be on the same device as q, k, and v")
        state = initial_state.float()

    if length == 0:
        output = v
    else:
        update = _step if length == 1 else _scan_chunks
        # [batch, heads, time, dim], so matrix products run over time. Only views
        # are passed: float32 copies made here would stay alive during the call.
        output, state = update(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            log_decay.transpose(1, 2).unsqueeze(-1),
            beta.transpose(1, 2).unsqueeze(-1),
            state,
        )
        output = output.transpose(1, 2).to(v.dtype)
    return (output, state) if output_final_state else output


@register_kernel(
    name="gated_delta_decode",
    backends={"cpu", "cuda"},
    variant="torch",
)
@profiled("gated_delta_decode.torch")
def gated_delta_decode(
    states: Tensor,
    read_slots: Tensor,
    write_slots: Tensor,
    lengths: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    a: Tensor,
    b: Tensor,
    A_log: Tensor,
    dt_bias: Tensor,
) -> Tensor:
    """Advance cached states by a few tokens, as ``gated_delta_rule`` would.

    ``states`` is ``[slots, heads, key_dim, value_dim]`` in float32. Each row
    reads slot ``read_slots[row]`` and stores its state after the first
    ``lengths[row]`` tokens in ``write_slots[row]``. A row may write the slot it
    reads, but no other row's. ``q``, ``k``, and ``v`` are
    ``[rows, time, heads, dim]``, where ``q`` and ``k`` may have fewer heads.
    ``a`` and ``b`` are ``[rows, time, heads]`` and give::

        log_decay = -exp(A_log) * softplus(a + dt_bias)
        beta = sigmoid(b)

    Returns ``[rows, time, heads, value_dim]`` in the dtype of ``v``. Outputs past
    a row's length mean nothing but are finite: later layers still process them,
    and a NaN would spread through attention even with a weight of zero.
    """
    log_decay = -A_log.float().exp() * F.softplus(a.float() + dt_bias.float())
    # A token with zero beta and log decay leaves the state as it is.
    kept = torch.arange(q.shape[1], device=q.device) < lengths[:, None]
    output, state = gated_delta_rule(
        q,
        k,
        v,
        log_decay * kept[..., None],
        b.float().sigmoid() * kept[..., None],
        initial_state=states.index_select(0, read_slots),
        output_final_state=True,
    )
    states.index_copy_(0, write_slots, state)
    return output


def _step(
    q: Tensor, k: Tensor, v: Tensor, log_decay: Tensor, beta: Tensor, state: Tensor
) -> tuple[Tensor, Tensor]:
    """Process a single token, as in decoding."""
    q, k, v, log_decay, beta = (x.float() for x in (q, k, v, log_decay, beta))
    q = _l2_normalize(q) * q.shape[-1] ** -0.5
    k = _l2_normalize(k)
    state = state * log_decay.exp()
    delta = beta * (v - k @ state)
    state = state + k.mT @ delta
    return q @ state, state


def _scan_chunks(
    q: Tensor, k: Tensor, v: Tensor, log_decay: Tensor, beta: Tensor, state: Tensor
) -> tuple[Tensor, Tensor]:
    """Process whole chunks at once instead of single tokens.

    Unrolling the recurrence from a chunk's initial state ``S`` gives, with
    ``decay(t, j)`` the total decay after token ``j`` up to token ``t``::

        state[t] = decay(t, start) * S + sum(decay(t, j) * outer(k[j], delta[j]), j <= t)

    Substituting it into the definition of ``delta`` leaves a lower triangular
    system with a unit diagonal. Solving that yields all of a chunk's deltas.
    """
    length = q.shape[2]
    size = min(CHUNK_SIZE, length)
    # Padding has zero beta and log decay, so it does not change the state.
    padding = (0, 0, 0, -length % size)
    # [batch, heads, chunks, size, dim]
    q, k, v, log_decay, beta = (
        F.pad(x, padding).unflatten(2, (-1, size)).float()
        for x in (q, k, v, log_decay, beta)
    )
    q = _l2_normalize(q) * q.shape[-1] ** -0.5
    k = _l2_normalize(k)

    # Everything that does not depend on the state is computed for all chunks.
    log_decay = log_decay.cumsum(dim=3)
    future = torch.ones(size, size, dtype=torch.bool, device=q.device).triu_(1)
    # Mask before exp: the inverse decays of future tokens could overflow.
    decay = (log_decay - log_decay.mT).masked_fill_(future, float("-inf")).exp_()
    system = (k @ k.mT) * decay * beta
    attention = (q @ k.mT) * decay
    from_start = log_decay.exp()
    q_start = q * from_start
    k_start = k * from_start
    to_end = (k * decay[..., -1:, :].mT).mT
    chunk_decay = from_start[..., -1:, :]

    outputs = []
    for chunk in range(q.shape[2]):
        error = v[:, :, chunk] - k_start[:, :, chunk] @ state
        # The solver takes the diagonal as one and ignores what is stored there.
        delta = torch.linalg.solve_triangular(
            system[:, :, chunk],
            error * beta[:, :, chunk],
            upper=False,
            unitriangular=True,
        )
        outputs.append(q_start[:, :, chunk] @ state + attention[:, :, chunk] @ delta)
        state = state * chunk_decay[:, :, chunk] + to_end[:, :, chunk] @ delta
    return torch.cat(outputs, dim=2)[:, :, :length], state
