import torch
from torch.nn import functional as F
from transformers import PretrainedConfig

from smol_infer.components.rotary import apply_rotary, rotary_embedding
from smol_infer.config.cache_config import CacheConfig
from smol_infer.config.engine_config import EngineConfig
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.model.qwen35.components import Qwen35FullAttention


def test_full_attention_splits_query_and_gate_per_head():
    torch.manual_seed(7)
    config = PretrainedConfig(
        hidden_size=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        attention_bias=False,
        rms_norm_eps=1e-6,
    )
    attention = Qwen35FullAttention(EngineConfig(config), prefix="test").eval()
    hidden_states = torch.randn(3, 8)
    rotary = rotary_embedding(torch.arange(3), 4, 10000.0, torch.float32)
    manager = CacheManager([attention], CacheConfig(num_blocks=2), device="cpu")
    metadata = manager.reserve(manager.create_request_cache(), 3)

    with torch.inference_mode():
        actual = attention(
            hidden_states, rotary, manager.create_cache_context((metadata,))
        )

    query, gate = attention.q_proj(hidden_states).view(3, 2, 8).chunk(2, dim=-1)
    key = attention.k_proj(hidden_states).view(3, 1, 4)
    value = attention.v_proj(hidden_states).view(3, 1, 4)
    attended = F.scaled_dot_product_attention(
        apply_rotary(attention.q_norm(query), rotary).transpose(0, 1),
        apply_rotary(attention.k_norm(key), rotary).transpose(0, 1).expand(2, -1, -1),
        value.transpose(0, 1).expand(2, -1, -1),
        is_causal=True,
    ).transpose(0, 1)
    expected = attention.o_proj((attended * torch.sigmoid(gate)).reshape(3, 8))

    torch.testing.assert_close(actual, expected)
