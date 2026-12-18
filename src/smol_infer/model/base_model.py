from abc import ABC, abstractmethod

from torch import Tensor, nn

from smol_infer.components.base_component import validate_prefix
from smol_infer.config.engine_config import EngineConfig
from smol_infer.model.forward_context import ForwardContext

class BaseModel(nn.Module, ABC):
    """Common contract for decoder models used by the inference engine."""

    def __init__(self, *, config: EngineConfig, prefix: str) -> None:
        validate_prefix(prefix)

        super().__init__()
        self.prefix = prefix
        self.model_config = config.model_config

    @abstractmethod
    def forward(
        self,
        input_ids: Tensor,
        positions: Tensor,
        *,
        forward_context: ForwardContext,
    ) -> Tensor:
        """Return hidden states for the supplied tokens."""
        raise NotImplementedError

    @abstractmethod
    def compute_logits(self, hidden_states: Tensor) -> Tensor:
        """Project hidden states into vocabulary logits."""
        raise NotImplementedError
