import pytest
from transformers import PretrainedConfig

from smol_infer.model import Qwen3_5, resolve_model

QWEN = "Qwen3_5ForConditionalGeneration"


def test_resolves_model_from_config_architecture():
    info = resolve_model(PretrainedConfig(architectures=[QWEN]))
    assert info.model_type is Qwen3_5


@pytest.mark.parametrize("architectures", [None, ["LlamaForCausalLM"]])
def test_unknown_architecture_lists_supported_models(architectures):
    with pytest.raises(ValueError, match=f"supported: .*{QWEN}"):
        resolve_model(PretrainedConfig(architectures=architectures))


def test_unsupported_quantization_is_rejected():
    config = PretrainedConfig(
        architectures=[QWEN], quantization_config={"quant_method": "awq"}
    )
    with pytest.raises(ValueError, match="does not support 'awq' quantization"):
        resolve_model(config)
