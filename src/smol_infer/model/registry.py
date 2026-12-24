from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import Any

from smol_infer.config.utils import get_config_value
from smol_infer.model.base_model import BaseModel


@dataclass(frozen=True, slots=True)
class ModelInfo:
    """How to build one Hugging Face architecture, and what it supports.

    ``quantization`` holds the checkpoint ``quant_method`` names the model can
    load; unquantized checkpoints are always supported.
    """

    architecture: str
    model_type: type[BaseModel]
    quantization: frozenset[str]


_MODELS: dict[str, ModelInfo] = {}


def register_model[ModelT: BaseModel](
    architecture: str, *, quantization: Collection[str] = ()
) -> Callable[[type[ModelT]], type[ModelT]]:
    """Register a model for the ``architectures`` name in Hugging Face configs.

    The model must use the checkpoint's parameter names. The returned class is
    unchanged.

    Raises:
        ValueError: If ``architecture`` is already registered.
    """

    def decorator(model_type: type[ModelT]) -> type[ModelT]:
        if architecture in _MODELS:
            raise ValueError(f"Model {architecture!r} is already registered")
        _MODELS[architecture] = ModelInfo(
            architecture, model_type, frozenset(quantization)
        )
        return model_type

    return decorator


def registered_models() -> tuple[ModelInfo, ...]:
    return tuple(_MODELS.values())


def is_registered(config: Any) -> bool:
    """Whether we implement one of a Hugging Face config's architectures."""
    architectures = get_config_value(config, "architectures") or ()
    return any(name in _MODELS for name in architectures)


def resolve_model(config: Any) -> ModelInfo:
    """Return the model for a Hugging Face config, without loading weights.

    Raises:
        ValueError: If no registered model matches the config's architectures,
            or the model does not support the checkpoint's quantization.
    """
    architectures = get_config_value(config, "architectures") or ()
    info = next((_MODELS[name] for name in architectures if name in _MODELS), None)
    if info is None:
        raise ValueError(
            f"Unsupported architecture {', '.join(architectures) or 'unknown'}; "
            f"supported: {', '.join(sorted(_MODELS))}"
        )

    quantization = get_config_value(config, "quantization_config")
    if quantization is not None:
        method = get_config_value(quantization, "quant_method")
        if method not in info.quantization:
            supported = ", ".join(sorted(info.quantization)) or "none"
            raise ValueError(
                f"{info.architecture} does not support {method!r} quantization; "
                f"supported: {supported}"
            )
    return info
