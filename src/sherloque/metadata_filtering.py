# metadata is a flat json of kv pairs. keys are strings, values can be strings or numbers.
# each retrieve function can filter on more than 1 metadata field.
# multiple fields and conditions on them can be composed.
#
# General syntax format https://docs.trychroma.com/docs/querying-collections/metadata-filtering:
# ```
# "$and": [
#      {
#          "field_name": value (str, int, bool) (default op: $eq)
#          OR
#          "field_name": {
#              "operator" ($eq, $ge, $gte, etc.): value
#          }
#      }
# ]
# ```
#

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


class InvalidMetadataFilterSyntaxError(ValueError):
    pass


class InvalidMetadataFilterOperatorTypeError(TypeError):
    pass


OPERATOR_MAP = {
    "$eq": PrimitiveOperatorEnum.EQ,
    "$lt": PrimitiveOperatorEnum.LT,
    "$lte": PrimitiveOperatorEnum.LTE,
    "$gt": PrimitiveOperatorEnum.GT,
    "$gte": PrimitiveOperatorEnum.GTE,
}

VALID_LOGICAL_OPERATORS = ("$and", "$or")

type MetadataFilterTreeNode = CompositeMetadataFilterNode | PrimitiveMetadataFilterNode


@dataclass(frozen=True)
class CompositeMetadataFilterNode:
    operator: CompositeOperatorEnum
    children: tuple[MetadataFilterTreeNode, ...]


@dataclass(frozen=True)
class PrimitiveMetadataFilterNode:
    key: str
    value: str | int | float | bool
    operator: PrimitiveOperatorEnum


def pnode(
    key: str,
    value: str | float | bool,
    op: PrimitiveOperatorEnum = PrimitiveOperatorEnum.EQ,
) -> MetadataFilterTreeNode:
    return PrimitiveMetadataFilterNode(key=key, value=value, operator=op)


def cnode(
    op: CompositeOperatorEnum, children: tuple[MetadataFilterTreeNode, ...]
) -> MetadataFilterTreeNode:
    return CompositeMetadataFilterNode(operator=op, children=children)


def parse_metadata_filter(filter: dict):  # -> MetadataFilterTreeNode:
    out = None
    if len(filter) != 1:
        raise InvalidMetadataFilterSyntaxError("Filter must have exactly one root key")
    k, v = next(iter(filter.items()))
    if k.startswith("$") and k not in VALID_LOGICAL_OPERATORS:
        raise InvalidMetadataFilterSyntaxError(f"Root key should be one of {', '.join(o for o in VALID_LOGICAL_OPERATORS)}")
    match k:
        case "$and":
            if not isinstance(v, list):
                raise InvalidMetadataFilterOperatorTypeError(
                    "Composite node children must be a list"
                )
            if not len(v) > 1:
                raise InvalidMetadataFilterSyntaxError(
                    "Composite node must have at least 2 children"
                )
            cout = []
            for child in v:
                cout.append(parse_metadata_filter(child))
            out = cnode(CompositeOperatorEnum.AND, tuple(cout))

        case "$or":
            if not isinstance(v, list):
                raise InvalidMetadataFilterOperatorTypeError(
                    "Composite node children must be a list"
                )
            if not len(v) > 1:
                raise InvalidMetadataFilterSyntaxError(
                    "Composite node must have at least 2 children"
                )
            cout = []
            for child in v:
                cout.append(parse_metadata_filter(child))
            out = cnode(CompositeOperatorEnum.OR, tuple(cout))

        case _ if isinstance(v, dict):
            op_str, value = next(iter(v.items()))

            if op_str not in OPERATOR_MAP:
                raise InvalidMetadataFilterSyntaxError(f"Invalid operator: {op_str}")
            if len(v) != 1:
                raise InvalidMetadataFilterSyntaxError("Expected exactly one operator")

            # TODO: add sanity checks for each operator

            return pnode(k, value, OPERATOR_MAP[op_str])

        case _ if not isinstance(v, dict):
            return pnode(k, v, PrimitiveOperatorEnum.EQ)

    return out


if __name__ == "__main__":
    import json
    from dataclasses import asdict

    p0 = PrimitiveMetadataFilterNode(
        key="status", value="publish", operator=PrimitiveOperatorEnum.EQ
    )
    p1 = PrimitiveMetadataFilterNode(
        key="lang", value="en", operator=PrimitiveOperatorEnum.EQ
    )

    p2 = PrimitiveMetadataFilterNode(
        key="author", value="Rowling", operator=PrimitiveOperatorEnum.EQ
    )

    c0 = CompositeMetadataFilterNode(
        operator=CompositeOperatorEnum.AND, children=(p0, p1)
    )
    c1 = CompositeMetadataFilterNode(
        operator=CompositeOperatorEnum.OR, children=(c0, p2)
    )

    print(json.dumps(asdict(c1), indent=4))


__all__ = [
    "CompositeMetadataFilterNode",
    "CompositeOperatorEnum",
    "InvalidMetadataFilterOperatorTypeError",
    "InvalidMetadataFilterSyntaxError",
    "MetadataFilterTreeNode",
    "PrimitiveMetadataFilterNode",
    "PrimitiveOperatorEnum",
    "parse_metadata_filter",
]
