"""Compile a metadata filter tree into a Postgres WHERE condition.

The metadata is expected in a JSONB column. Each leaf compares in JSON's own
types instead of casting ``->>`` text, which has two consequences:

* A document whose value has a different type simply doesn't match. With a
  cast, ``{"pages": "many"}`` in one row would abort the whole query.
* ``100`` equals ``100.0`` (JSON numbers compare by value), but ``"100"``,
  ``1`` and ``true`` are all different values.

A document without the key never matches a leaf.
"""

from typing import Any

from sqlalchemy import ColumnElement, and_, func, literal, literal_column, or_
from sqlalchemy.dialects.postgresql import JSONB

from sherloque.metadata_filtering import (
    CompositeMetadataFilterNode,
    CompositeOperatorEnum,
    MetadataFilterTreeNode,
    PrimitiveMetadataFilterNode,
    PrimitiveOperatorEnum,
)

_COMBINE = {
    CompositeOperatorEnum.AND: and_,
    CompositeOperatorEnum.OR: or_,
}

# jsonpath filters, applied to the value stored under the key. ``$v`` is the
# operand, passed in separately so it is never part of the SQL text. A
# comparison between different types (a string against a number) is false
# rather than an error.
_ORDERING_PATHS = {
    PrimitiveOperatorEnum.GT: "$ ? (@ > $v)",
    PrimitiveOperatorEnum.GTE: "$ ? (@ >= $v)",
    PrimitiveOperatorEnum.LT: "$ ? (@ < $v)",
    PrimitiveOperatorEnum.LTE: "$ ? (@ <= $v)",
}


def compile_metadata_filter(
    node: MetadataFilterTreeNode, metadata: ColumnElement[Any]
) -> ColumnElement[bool]:
    """Turn ``node`` into a condition on the JSONB expression ``metadata``.

    ``metadata`` is usually a table column, e.g. ``document.c.metadata``.
    """
    match node:
        case CompositeMetadataFilterNode(operator=op, children=children):
            combine = _COMBINE[op]
            return combine(
                *(compile_metadata_filter(child, metadata) for child in children)
            )
        case PrimitiveMetadataFilterNode(
            key=key, value=value, operator=PrimitiveOperatorEnum.EQ
        ):
            # metadata @> '{"key": value}', which a GIN index can serve.
            return metadata.op("@>")(literal({key: value}, JSONB))
        case PrimitiveMetadataFilterNode(key=key, value=value, operator=op):
            path = _ORDERING_PATHS[op]
            # jsonb_path_exists(metadata -> 'key', '<path>', '{"v": value}')
            return func.jsonb_path_exists(
                metadata.op("->")(literal(key)),
                literal_column(f"'{path}'::jsonpath"),
                literal({"v": value}, JSONB),
            )


__all__ = [
    "compile_metadata_filter",
]
