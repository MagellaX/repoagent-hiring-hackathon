"""Structured artifact storage and reference resolution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from repoagent.errors import ToolValidationError


@dataclass(slots=True)
class ArtifactStore:
    _items: dict[str, Any] = field(default_factory=dict)

    def put(self, result_id: str, value: Any) -> None:
        self._items[result_id] = value

    def get(self, result_id: str) -> Any:
        try:
            return self._items[result_id]
        except KeyError as exc:
            raise ToolValidationError(f"unknown artifact reference: {result_id}") from exc

    def export(self) -> dict[str, Any]:
        return dict(self._items)

    @classmethod
    def from_export(cls, items: dict[str, Any]) -> "ArtifactStore":
        return cls(_items=dict(items))

    def resolve(self, value: Any) -> Any:
        if isinstance(value, dict) and set(value) == {"$ref"}:
            ref = value["$ref"]
            if not isinstance(ref, dict) or "id" not in ref:
                raise ToolValidationError("artifact reference must contain an id")
            current = self.get(str(ref["id"]))
            path = ref.get("path")
            if path:
                for part in str(path).split("."):
                    if isinstance(current, dict):
                        current = current[part]
                    elif isinstance(current, list):
                        current = current[int(part)]
                    else:
                        raise ToolValidationError(f"cannot resolve path {path!r}")
            return current
        if isinstance(value, dict):
            return {key: self.resolve(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.resolve(item) for item in value]
        return value
