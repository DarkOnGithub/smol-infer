from collections.abc import Mapping
from typing import Any


def get_config_value(config: Any, name: str, default: Any = None) -> Any:
    """Read a field from a mapping or attribute-based config."""
    if isinstance(config, Mapping):
        return config.get(name, default)
    return getattr(config, name, default)


def get_stop_token_ids(tokenizer: Any, text_config: Any) -> frozenset[int]:
    """Collect the end tokens of a tokenizer and a model, which can differ."""
    token_ids: set[int] = set()
    for stop_ids in (
        tokenizer.eos_token_id,
        get_config_value(text_config, "eos_token_id"),
    ):
        if isinstance(stop_ids, int):
            token_ids.add(stop_ids)
        elif stop_ids is not None:
            token_ids.update(stop_ids)
    return frozenset(token_ids)


def get_int_config(config: Any, name: str, default: Any = None) -> int:
    """Return a required integer config field, with an optional default."""
    value = get_config_value(config, name, default)
    if value is None:
        raise ValueError(f"Config is missing required field {name!r}")
    try:
        return int(value)
    except TypeError, ValueError:
        raise ValueError(f"Config field {name!r} must be an integer") from None
