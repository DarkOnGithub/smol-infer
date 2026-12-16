from typing import Protocol, cast

from torch import nn


class WeightLoader(Protocol):
    def load_module(
        self,
        module: nn.Module,
        *,
        prefix: str,
    ) -> None:
        """Load only the module's own parameters and buffers."""
        ...


class LoadableMixin:
    """Optional hook for custom module weight loading."""

    def load_weights(
        self,
        loader: WeightLoader,
        *,
        prefix: str,
    ) -> None:
        loader.load_module(cast(nn.Module, self), prefix=prefix)


def load_model_weights(
    model: nn.Module,
    loader: WeightLoader,
    *,
    prefix: str = "",
) -> None:
    for name, module in model.named_modules():
        module_prefix = ".".join(part for part in (prefix, name) if part)

        if isinstance(module, LoadableMixin):
            module.load_weights(loader, prefix=module_prefix)
        else:
            loader.load_module(module, prefix=module_prefix)
