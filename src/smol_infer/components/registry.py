from collections.abc import Callable
from typing import Any, TypeVar

from smol_infer.components.base_component import BaseComponent

ComponentT = TypeVar("ComponentT", bound=BaseComponent)
_COMPONENTS: dict[str, type[BaseComponent]] = {}


def register_component(name: str) -> Callable[[type[ComponentT]], type[ComponentT]]:
    """Register a component subclass under a unique lookup name.

    The returned class is unchanged, so this function can be used directly as
    a class decorator.

    Raises:
        TypeError: If the decorated class does not inherit from BaseComponent.
        ValueError: If ``name`` is already registered.
    """

    def decorator(component_cls: type[ComponentT]) -> type[ComponentT]:
        if not isinstance(component_cls, type) or not issubclass(
            component_cls, BaseComponent
        ):
            raise TypeError("Registered components must inherit from BaseComponent")
        if name in _COMPONENTS:
            raise ValueError(f"Component {name!r} is already registered")

        _COMPONENTS[name] = component_cls
        return component_cls

    return decorator


def use_component(name: str, *args: Any, **kwargs: Any) -> BaseComponent:
    """Instantiate the component registered as ``name``.

    Positional and keyword arguments are forwarded to the component's
    constructor.

    Raises:
        ValueError: If no component is registered under ``name``.
    """
    try:
        component_cls = _COMPONENTS[name]
    except KeyError as error:
        raise ValueError(f"Unknown component {name!r}") from error
    return component_cls(*args, **kwargs)
