from dataclasses import dataclass

from transformers import PretrainedConfig


@dataclass
class EngineConfig:
    model_config: PretrainedConfig
