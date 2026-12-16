from collections.abc import Callable, Collection
from typing import Any, ParamSpec, TypeVar

_KernelParameters = ParamSpec("_KernelParameters")
_KernelResult = TypeVar("_KernelResult")
_SUPPORTED_BACKENDS = frozenset({"cpu", "cuda"})
_KERNELS: dict[
    str, dict[str | None, tuple[Callable[..., Any], frozenset[str]]]
] = {}


def _validate_backend(backend: str) -> None:
    if backend not in _SUPPORTED_BACKENDS:
        supported = ", ".join(sorted(_SUPPORTED_BACKENDS))
        raise ValueError(f"Unknown backend {backend!r}; expected one of: {supported}")


def register_kernel(
    name: str,
    backends: Collection[str] = _SUPPORTED_BACKENDS,
    variant: str | None = None,
) -> Callable[
    [Callable[_KernelParameters, _KernelResult]],
    Callable[_KernelParameters, _KernelResult],
]:
    """Register a callable implementation and declare its variant and backends.

    An omitted variant marks the default implementation. Backend declarations
    constrain selection; they do not provide a fallback. Each ``(name,
    variant)`` pair identifies one callable implementation.

    Raises:
        ValueError: If the name or variant is invalid or duplicated, or if
            backend declarations are invalid.
        TypeError: If the decorated object is a class or is not callable.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("Kernel name must be a non-empty string")
    if variant is not None and (not isinstance(variant, str) or not variant):
        raise ValueError("Kernel variant must be a non-empty string when provided")

    declared_backends = frozenset(backends)
    if not declared_backends:
        raise ValueError("At least one kernel backend must be declared")
    for backend in declared_backends:
        _validate_backend(backend)

    def decorator(
        kernel_function: Callable[_KernelParameters, _KernelResult],
    ) -> Callable[_KernelParameters, _KernelResult]:
        if not callable(kernel_function) or isinstance(kernel_function, type):
            raise TypeError("Registered kernels must be callable functions")

        variants = _KERNELS.get(name)
        if variants is not None and variant in variants:
            raise ValueError(
                f"Kernel {name!r} variant {variant!r} is already registered"
            )

        _KERNELS.setdefault(name, {})[variant] = (
            kernel_function,
            declared_backends,
        )
        return kernel_function

    return decorator


def use_kernel(
    name: str, backend: str, variant: str | None = None
) -> Callable[..., Any]:
    """Return a registered kernel callable for a backend and optional variant.

    Without a variant, the unlabelled implementation is preferred; if none is
    registered, the sole labelled variant is selected. Multiple labelled
    variants without a default require explicit selection.

    Raises:
        ValueError: If the kernel or variant is unknown or ambiguous, or if the
            selected implementation does not declare ``backend``.
    """
    _validate_backend(backend)
    if variant is not None and (not isinstance(variant, str) or not variant):
        raise ValueError("Kernel variant must be a non-empty string when provided")

    try:
        variants = _KERNELS[name]
    except KeyError:
        raise ValueError(f"Unknown kernel {name!r}") from None

    if variant is None and None not in variants and len(variants) > 1:
        available_variants = ", ".join(sorted(variants))
        raise ValueError(
            f"Kernel {name!r} has multiple variants; specify one of: "
            f"{available_variants}"
        )

    selected_variant = variant
    if selected_variant is None and None not in variants:
        selected_variant = next(iter(variants))
    try:
        kernel_function, declared_backends = variants[selected_variant]
    except KeyError:
        available_variants = ", ".join(
            sorted("(default)" if value is None else value for value in variants)
        )
        raise ValueError(
            f"Kernel {name!r} does not have variant {variant!r}; "
            f"available variants: {available_variants}"
        ) from None

    if backend not in declared_backends:
        declared = ", ".join(sorted(declared_backends))
        raise ValueError(
            f"Kernel {name!r} variant {selected_variant!r} does not support "
            f"backend {backend!r}; declared backends: {declared}"
        )

    return kernel_function
