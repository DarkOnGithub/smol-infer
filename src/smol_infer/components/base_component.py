from abc import ABC, abstractmethod
from typing import Any

from torch import nn

from smol_infer.config.engine_config import EngineConfig

def validate_prefix(prefix: str) -> None:
    """Validate a dotted component path; the empty prefix identifies a root."""
    if not isinstance(prefix, str):
        raise TypeError("component prefix must be a string")
    if prefix and any(
        not part or part.strip() != part for part in prefix.split(".")
    ):
        raise ValueError(f"invalid component prefix {prefix!r}")

def join_prefix(parent: str, child: str) -> str:
    """Join a full parent prefix and a relative child path."""
    prefix = ".".join(
        segment for segment in (parent.strip("."), child.strip(".")) if segment
    )
    validate_prefix(prefix)
    return prefix



class BaseComponent(nn.Module, ABC):
    """Base class for model components with full hierarchical identities.

    Subclasses implement ``forward`` and manage component-specific parameters,
    weight loading, and kernel selection.
    """

    def __init__(self, config: EngineConfig, prefix: str) -> None:
        """Initialize the component.

        Args:
            config: Engine configuration for this component.
            prefix: Full hierarchical path identifying this component.
        """
        validate_prefix(prefix)

        super().__init__()
        self.model_config = config
        self.prefix = prefix

    def child_prefix(self, name: str) -> str:
        """Return the full prefix for a relative child component name."""
        return join_prefix(self.prefix, name)

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Compute the component output from the supplied inputs."""
        ...
