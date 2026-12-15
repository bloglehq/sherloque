from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

from .index import PostgresIndex
from .model_providers import BaseModelProvider


@dataclass(frozen=True)
class BuildContext:
    """Dependencies shared when building retrievers and rerankers for one index."""

    index: PostgresIndex
    model_factory: Callable[[], BaseModelProvider]

    @cached_property
    def model_provider(self) -> BaseModelProvider:
        return self.model_factory()
