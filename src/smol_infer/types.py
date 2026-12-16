"""Shared strict integer types and Pydantic validation adapters."""

from typing import Annotated, TypeAlias

from pydantic import Field, TypeAdapter, ValidationError

StrictInteger: TypeAlias = Annotated[int, Field(strict=True)]
NonNegativeInteger: TypeAlias = Annotated[int, Field(strict=True, ge=0)]
PositiveInteger: TypeAlias = Annotated[int, Field(strict=True, gt=0)]

StrictIntegerTuple: TypeAlias = Annotated[tuple[StrictInteger, ...], Field(strict=True)]
NonNegativeIntegerTuple: TypeAlias = Annotated[
    tuple[NonNegativeInteger, ...], Field(strict=True)
]
NonNegativeIntegerTables: TypeAlias = Annotated[
    tuple[NonNegativeIntegerTuple, ...], Field(strict=True)
]

STRICT_INTEGER_ADAPTER: TypeAdapter[StrictInteger] = TypeAdapter(StrictInteger)
NON_NEGATIVE_INTEGER_ADAPTER: TypeAdapter[NonNegativeInteger] = TypeAdapter(
    NonNegativeInteger
)
POSITIVE_INTEGER_ADAPTER: TypeAdapter[PositiveInteger] = TypeAdapter(PositiveInteger)
STRICT_INTEGER_TUPLE_ADAPTER: TypeAdapter[StrictIntegerTuple] = TypeAdapter(
    StrictIntegerTuple
)
NON_NEGATIVE_INTEGER_TUPLE_ADAPTER: TypeAdapter[NonNegativeIntegerTuple] = TypeAdapter(
    NonNegativeIntegerTuple
)
NON_NEGATIVE_INTEGER_TABLES_ADAPTER: TypeAdapter[NonNegativeIntegerTables] = (
    TypeAdapter(NonNegativeIntegerTables)
)


def _validate[Value](
    value: object,
    adapter: TypeAdapter[Value],
    *,
    type_message: str,
    value_message: str,
) -> Value:
    try:
        return adapter.validate_python(value)
    except ValidationError as error:
        first_error = error.errors(include_url=False)[0]["type"]
        if first_error in {"int_type", "tuple_type"}:
            raise TypeError(type_message) from None
        raise ValueError(value_message) from None


def validate_strict_integer(
    value: object,
    *,
    type_message: str,
) -> StrictInteger:
    """Validate an integer without accepting booleans or coercible values."""
    return _validate(
        value,
        STRICT_INTEGER_ADAPTER,
        type_message=type_message,
        value_message=type_message,
    )


def validate_non_negative_integer(
    value: object,
    *,
    type_message: str,
    value_message: str,
) -> NonNegativeInteger:
    """Validate a strict integer greater than or equal to zero."""
    return _validate(
        value,
        NON_NEGATIVE_INTEGER_ADAPTER,
        type_message=type_message,
        value_message=value_message,
    )


def validate_positive_integer(
    value: object,
    *,
    type_message: str,
    value_message: str,
) -> PositiveInteger:
    """Validate a strict integer greater than zero."""
    return _validate(
        value,
        POSITIVE_INTEGER_ADAPTER,
        type_message=type_message,
        value_message=value_message,
    )


def validate_strict_integer_tuple(
    value: object,
    *,
    type_message: str,
) -> StrictIntegerTuple:
    """Validate a tuple containing only strict integers."""
    return _validate(
        value,
        STRICT_INTEGER_TUPLE_ADAPTER,
        type_message=type_message,
        value_message=type_message,
    )


def validate_non_negative_integer_tuple(
    value: object,
    *,
    type_message: str,
    value_message: str,
) -> NonNegativeIntegerTuple:
    """Validate a tuple of strict, nonnegative integers."""
    return _validate(
        value,
        NON_NEGATIVE_INTEGER_TUPLE_ADAPTER,
        type_message=type_message,
        value_message=value_message,
    )


def validate_non_negative_integer_tables(
    value: object,
    *,
    type_message: str,
    value_message: str,
) -> NonNegativeIntegerTables:
    """Validate nested block tables of strict, nonnegative integers."""
    return _validate(
        value,
        NON_NEGATIVE_INTEGER_TABLES_ADAPTER,
        type_message=type_message,
        value_message=value_message,
    )
