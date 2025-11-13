"""Lightweight registries for configurable components."""
from __future__ import annotations

from typing import Any, Callable, Dict, Type, TypeVar

T = TypeVar("T")


class Registry:
    """Simple name -> class/function registry."""

    def __init__(self, name: str) -> None:
        self._name = name
        self._registry: Dict[str, Type[Any]] = {}

    def register(self, key: str | None = None) -> Callable[[Type[T]], Type[T]]:
        def decorator(cls: Type[T]) -> Type[T]:
            final_key = key or cls.__name__.lower()
            if final_key in self._registry:
                raise ValueError(f"{self._name} already contains key '{final_key}'")
            self._registry[final_key] = cls
            return cls

        return decorator

    def get(self, key: str) -> Type[Any]:
        if key not in self._registry:
            available = ", ".join(sorted(self._registry)) or "<empty>"
            raise KeyError(f"Unknown {self._name} '{key}'. Available: {available}")
        return self._registry[key]

    def create(self, key: str, **kwargs: Any) -> Any:
        cls = self.get(key)
        return cls(**kwargs)


MODEL_REGISTRY = Registry("model")
DATA_REGISTRY = Registry("data module")
