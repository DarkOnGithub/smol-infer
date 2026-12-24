from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import Any, ParamSpec, TypeVar

import torch

_KernelParameters = ParamSpec("_KernelParameters")
_KernelResult = TypeVar("_KernelResult")
_SUPPORTED_BACKENDS = frozenset({"cpu", "cuda"})


@dataclass(frozen=True, slots=True)
class _Kernel:
    function: Callable[..., Any]
    backends: frozenset[str]
    optimized_for: frozenset[torch.dtype]


_KERNELS: dict[str, dict[str, _Kernel]] = {}


def _validate_backend(backend: str) -> None:
    if backend not in _SUPPORTED_BACKENDS:
        supported = ", ".join(sorted(_SUPPORTED_BACKENDS))
        raise ValueError(f"Unknown backend {backend!r}; expected one of: {supported}")


def register_kernel(
    name: str,
    variant: str,
    backends: Collection[str] = _SUPPORTED_BACKENDS,
    optimized_for: Collection[torch.dtype] = (),
) -> Callable[
    [Callable[_KernelParameters, _KernelResult]],
    Callable[_KernelParameters, _KernelResult],
]:
    """Register a callable implementation and declare its variant and backends.

    Each ``(name, variant)`` pair identifies one callable implementation.
    Backend declarations constrain selection; they do not provide a fallback.
    ``optimized_for`` lists the dtypes for which the variant is the default on its
    backends. Leave it empty for the reference, the default for everything else.

    Raises:
        ValueError: If the name or variant is invalid or duplicated, or if
            backend declarations are invalid.
        TypeError: If the decorated object is a class or is not callable.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("Kernel name must be a non-empty string")
    if not isinstance(variant, str) or not variant:
        raise ValueError("Kernel variant must be a non-empty string")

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

        _KERNELS.setdefault(name, {})[variant] = _Kernel(
            kernel_function, declared_backends, frozenset(optimized_for)
        )
        return kernel_function

    return decorator


def _default_variant(
    variants: dict[str, _Kernel], backend: str, dtype: torch.dtype | None
) -> str | None:
    """Prefer a variant optimized for ``dtype``, else take the reference."""
    reference = None
    for variant, kernel in variants.items():
        if backend in kernel.backends:
            if dtype in kernel.optimized_for:
                return variant
            if not kernel.optimized_for:
                reference = variant
    return reference


def use_kernel(
    name: str,
    backend: str,
    variant: str | None = None,
    dtype: torch.dtype | None = None,
) -> Callable[..., Any]:
    """Return the registered ``variant`` of a kernel for a backend.

    Without a variant, return the one optimized for ``dtype`` on that backend, or
    the reference if there is none. ``dtype`` does not affect a named variant.

    Raises:
        ValueError: If the kernel or variant is unknown, or if the selected
            implementation does not declare ``backend``.
    """
    _validate_backend(backend)
    try:
        variants = _KERNELS[name]
    except KeyError:
        raise ValueError(f"Unknown kernel {name!r}") from None

    if variant is None:
        variant = _default_variant(variants, backend, dtype)
        if variant is None:
            raise ValueError(f"Kernel {name!r} has no default for {backend!r}")

    try:
        kernel = variants[variant]
    except KeyError:
        available_variants = ", ".join(sorted(variants))
        raise ValueError(
            f"Kernel {name!r} does not have variant {variant!r}; "
            f"available variants: {available_variants}"
        ) from None

    if backend not in kernel.backends:
        declared = ", ".join(sorted(kernel.backends))
        raise ValueError(
            f"Kernel {name!r} variant {variant!r} does not support "
            f"backend {backend!r}; declared backends: {declared}"
        )

    return kernel.function
