from abc import ABC, abstractmethod

from torch import Tensor, nn

from smol_infer.components.base_component import validate_prefix
from smol_infer.components.mixins.attention_mixin import AttentionMixin
from smol_infer.config.engine_config import EngineConfig
from smol_infer.model.forward_context import ForwardContext
from smol_infer.model.gguf import GGUFFile, GGUFSource


class BaseModel(nn.Module, ABC):
    """Common contract for decoder models used by the inference engine."""

    # Whether forwards may be recorded in device graphs. Replays skip the model's
    # Python code, so a forward must not read tensors back to the host, branch on
    # their values, or keep state outside its cache. Rows may be padding, so only
    # cache operations may mix them.
    supports_device_graphs: bool = True

    def __init__(self, *, config: EngineConfig, prefix: str) -> None:
        validate_prefix(prefix)

        super().__init__()
        self.prefix = prefix
        self.model_config = config.model_config
        # The multi-token prediction head, if it was loaded. Its attention layers
        # use the same cache as the model's.
        self.mtp: nn.Module | None = None

    def cache_layers(self) -> list[AttentionMixin]:
        """Return the layers a ``CacheManager`` must allocate storage for."""
        return [layer for layer in self.modules() if isinstance(layer, AttentionMixin)]

    def add_mtp(self) -> None:
        """Create the checkpoint's ``mtp`` head, before weights are loaded.

        Raises:
            ValueError: If the model or its checkpoint has none.
        """
        raise ValueError(f"{type(self).__name__} has no MTP head")

    def forward_mtp(
        self,
        input_ids: Tensor,
        positions: Tensor,
        previous_hidden: Tensor,
        *,
        forward_context: ForwardContext,
    ) -> Tensor:
        """Return the head's ``[tokens, hidden]`` states for packed tokens.

        ``previous_hidden`` holds the state of the token before each input, from
        ``forward`` or from this method. The logits of a result predict the token
        after its input.
        """
        raise NotImplementedError

    def compute_mtp_logits(self, hidden_states: Tensor) -> Tensor:
        """Project the states that ``forward_mtp`` returns into logits."""
        return self.compute_logits(hidden_states)

    def gguf_sources(self, file: GGUFFile) -> dict[str, GGUFSource]:
        """Return where each parameter comes from in a GGUF file.

        Raises:
            ValueError: If the file does not hold this architecture.
        """
        raise ValueError(f"{type(self).__name__} cannot load GGUF files")

    @abstractmethod
    def forward(
        self,
        input_ids: Tensor,
        positions: Tensor,
        *,
        forward_context: ForwardContext,
    ) -> Tensor:
        """Return ``[tokens, hidden]`` states for packed ``[tokens]`` inputs.

        The pack holds the new tokens of every request in reservation order;
        positions are absolute within each request. Only this model interprets the
        rows, which may hold more than ``compute_logits`` needs if it drafts.
        """
        raise NotImplementedError

    @abstractmethod
    def compute_logits(self, hidden_states: Tensor) -> Tensor:
        """Project hidden states into vocabulary logits."""
        raise NotImplementedError
