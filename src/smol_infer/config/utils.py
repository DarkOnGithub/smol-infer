from collections.abc import Mapping
from typing import Any


def get_config_value(config: Any, name: str, default: Any = None) -> Any:
    """Read a field from a mapping or attribute-based config."""
    if isinstance(config, Mapping):
        return config.get(name, default)
    return getattr(config, name, default)


def get_int_config(config: Any, name: str, default: Any = None) -> int:
    """Return a required integer config field, with an optional default."""
    value = get_config_value(config, name, default)
    if value is None:
        raise ValueError(f"Config is missing required field {name!r}")
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ValueError(f"Config field {name!r} must be an integer") from None
