"""ChromaDB-style metadata filters, parsed into a backend-agnostic tree.

Grammar (https://docs.trychroma.com/docs/querying-collections/metadata-filtering):

    filter    := {"$and": [filter, filter, ...]}
               | {"$or":  [filter, filter, ...]}
               | {field: value}                      # shorthand for $eq
               | {field: {operator: value}}
    operator  := "$eq" | "$gt" | "$gte" | "$lt" | "$lte"
    value     := str | int | float | bool            # ordering operators: int | float only

Every dict holds exactly one key, and $and / $or need at least two children.
"""

import math

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum


class CompositeOperatorEnum(StrEnum):
    AND = "and"
    OR = "or"


class PrimitiveOperatorEnum(StrEnum):
    EQ = "eq"
    GT = "gt"
    LT = "lt"
    GTE = "gte"
    LTE = "lte"


class InvalidMetadataFilterError(ValueError):
    """Base class for every error raised while parsing a metadata filter."""


class InvalidMetadataFilterSyntaxError(InvalidMetadataFilterError):
    """The filter has the wrong shape: bad keys, unknown operators, wrong arity."""


class InvalidMetadataFilterTypeError(InvalidMetadataFilterError, TypeError):
    """A part of the filter has the wrong Python type."""


type MetadataFilterTreeNode = CompositeMetadataFilterNode | PrimitiveMetadataFilterNode
type MetadataValue = str | int | float | bool


@dataclass(frozen=True)
class CompositeMetadataFilterNode:
    operator: CompositeOperatorEnum
    children: tuple[MetadataFilterTreeNode, ...]


@dataclass(frozen=True)
class PrimitiveMetadataFilterNode:
    key: str
    value: MetadataValue
    operator: PrimitiveOperatorEnum


COMPOSITE_OPERATORS = {
    "$and": CompositeOperatorEnum.AND,
    "$or": CompositeOperatorEnum.OR,
}

# TODO: add $neq, $nin operators
PRIMITIVE_OPERATORS = {
    "$eq": PrimitiveOperatorEnum.EQ,
    "$gt": PrimitiveOperatorEnum.GT,
    "$gte": PrimitiveOperatorEnum.GTE,
    "$lt": PrimitiveOperatorEnum.LT,
    "$lte": PrimitiveOperatorEnum.LTE,
}

ORDERING_OPERATORS = frozenset(
    {
        PrimitiveOperatorEnum.GT,
        PrimitiveOperatorEnum.GTE,
        PrimitiveOperatorEnum.LT,
        PrimitiveOperatorEnum.LTE,
    }
)

ROOT_PATH = "where"


def parse_metadata_filter(where: dict) -> MetadataFilterTreeNode:
    """Parse a ``where`` dict into a filter tree.

    Raises an ``InvalidMetadataFilterError`` subclass whose message names the
    path to the offending part, e.g. ``where.$or[1].page``.
    """
    return _parse_node(where, ROOT_PATH)


def _parse_node(node: object, path: str) -> MetadataFilterTreeNode:
    key, value = _single_entry(node, path, what="a filter dict")
    if key in COMPOSITE_OPERATORS:
        return _parse_composite(key, value, f"{path}.{key}")
    if key.startswith("$"):
        raise InvalidMetadataFilterSyntaxError(
            f"{path}: unknown logical operator {key!r}. Use one of "
            f"{_names(COMPOSITE_OPERATORS)}, or a field name without a leading '$'"
        )
    return _parse_field(key, value, f"{path}.{key}")


def _parse_composite(
    op_str: str, children: object, path: str
) -> CompositeMetadataFilterNode:
    if not isinstance(children, list):
        raise InvalidMetadataFilterTypeError(
            f"{path}: expected a list of filters, got {_type_name(children)}"
        )
    if len(children) < 2:
        raise InvalidMetadataFilterSyntaxError(
            f"{path}: expected at least 2 filters, got {len(children)}"
        )
    return CompositeMetadataFilterNode(
        operator=COMPOSITE_OPERATORS[op_str],
        children=tuple(
            _parse_node(child, f"{path}[{i}]") for i, child in enumerate(children)
        ),
    )


def _parse_field(key: str, value: object, path: str) -> PrimitiveMetadataFilterNode:
    if isinstance(value, dict):
        op_str, operand = _single_entry(value, path, what="an operator dict")
        if op_str not in PRIMITIVE_OPERATORS:
            raise InvalidMetadataFilterSyntaxError(
                f"{path}: unknown operator {op_str!r}. "
                f"Use one of {_names(PRIMITIVE_OPERATORS)}"
            )
        op = PRIMITIVE_OPERATORS[op_str]
        path = f"{path}.{op_str}"
    else:
        # {"field": value} is shorthand for {"field": {"$eq": value}}
        op, operand = PrimitiveOperatorEnum.EQ, value

    operand = _check_operand(op, operand, path)
    return PrimitiveMetadataFilterNode(key=key, value=operand, operator=op)


def _check_operand(
    op: PrimitiveOperatorEnum, operand: object, path: str
) -> MetadataValue:
    # bool is a subclass of int, so it has to be ruled out explicitly
    is_number = isinstance(operand, (int, float)) and not isinstance(operand, bool)
    if op in ORDERING_OPERATORS:
        if not is_number:
            raise InvalidMetadataFilterTypeError(
                f"{path}: ordering operators need an int or float, "
                f"got {_type_name(operand)}"
            )
    elif not isinstance(operand, (str, int, float, bool)):
        raise InvalidMetadataFilterTypeError(
            f"{path}: expected a str, int, float or bool value, "
            f"got {_type_name(operand)}"
        )
    if isinstance(operand, (int, float)) and not math.isfinite(operand):
        raise InvalidMetadataFilterSyntaxError(
            f"{path}: expected a int or float value, got {operand}" if op in ORDERING_OPERATORS
            else f"{path}: expected a str, int, float or bool value, got {operand}"
        )
    return operand


def _single_entry(obj: object, path: str, what: str) -> tuple[str, object]:
    """Return the only (key, value) pair of ``obj``, or raise."""
    if not isinstance(obj, dict):
        raise InvalidMetadataFilterTypeError(
            f"{path}: expected {what}, got {_type_name(obj)}"
        )
    if len(obj) != 1:
        found = f"got {list(obj)!r}" if obj else "got none"
        hint = (
            ". Combine several conditions with $and / $or"
            if what == "a filter dict" and len(obj) > 1
            else ""
        )
        raise InvalidMetadataFilterSyntaxError(
            f"{path}: {what} must have exactly one key, {found}{hint}"
        )
    ((key, value),) = obj.items()
    if not isinstance(key, str):
        raise InvalidMetadataFilterTypeError(
            f"{path}: keys must be strings, got {_type_name(key)} {key!r}"
        )
    return key, value


def _names(operators: Iterable[str]) -> str:
    return ", ".join(operators)


def _type_name(value: object) -> str:
    return "None" if value is None else type(value).__name__


__all__ = [
    "CompositeMetadataFilterNode",
    "CompositeOperatorEnum",
    "InvalidMetadataFilterError",
    "InvalidMetadataFilterSyntaxError",
    "InvalidMetadataFilterTypeError",
    "MetadataFilterTreeNode",
    "MetadataValue",
    "PrimitiveMetadataFilterNode",
    "PrimitiveOperatorEnum",
    "parse_metadata_filter",
]
