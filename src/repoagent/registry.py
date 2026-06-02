"""Tool registry and metadata-driven candidate selection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from repoagent.errors import ToolNotFoundError
from repoagent.schema import ToolManifestEntry

if False:  # pragma: no cover
    from repoagent.tools.base import ToolContext

ToolHandler = Callable[["ToolContext"], dict[str, Any]]


@dataclass(slots=True)
class ToolSpec:
    name: str
    namespace: str
    description: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    handler: ToolHandler
    retryable: bool = False
    external: bool = False
    tags: set[str] = field(default_factory=set)

    def manifest_entry(self) -> ToolManifestEntry:
        return ToolManifestEntry(
            name=self.name,
            namespace=self.namespace,
            description=self.description,
            input_schema=self.input_schema,
            output_schema=self.output_schema,
            retryable=self.retryable,
            external=self.external,
        )


@dataclass(slots=True)
class ToolRegistry:
    _tools: dict[str, ToolSpec] = field(default_factory=dict)

    def register(self, spec: ToolSpec) -> ToolSpec:
        if spec.name in self._tools:
            raise ValueError(f"duplicate tool name: {spec.name}")
        self._tools[spec.name] = spec
        return spec

    def get(self, name: str) -> ToolSpec:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise ToolNotFoundError(f"unknown tool: {name}", details={"tool": name}) from exc

    def all(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def namespaces(self) -> set[str]:
        return {tool.namespace for tool in self._tools.values()}

    def scoped(
        self,
        *,
        namespaces: Iterable[str] | None = None,
        names: Iterable[str] | None = None,
    ) -> "ToolRegistry":
        namespace_set = set(namespaces or [])
        name_set = set(names or [])
        child = ToolRegistry()
        for tool in self._tools.values():
            namespace_ok = not namespace_set or tool.namespace in namespace_set
            name_ok = not name_set or tool.name in name_set
            if namespace_ok and name_ok:
                child.register(tool)
        return child

    def manifest(self, objective: str = "", limit: int | None = None) -> list[ToolManifestEntry]:
        tools = self.select(objective, limit=limit) if limit else self.all()
        return [tool.manifest_entry() for tool in tools]

    def select(self, query: str, *, limit: int | None = None) -> list[ToolSpec]:
        tokens = {token.lower() for token in query.replace("_", " ").replace(".", " ").split()}
        scored: list[tuple[int, str, ToolSpec]] = []
        for tool in self._tools.values():
            haystack = " ".join(
                [tool.name, tool.namespace, tool.description, " ".join(sorted(tool.tags))]
            ).lower()
            score = sum(3 if token in tool.name.lower() else 1 for token in tokens if token in haystack)
            scored.append((score, tool.name, tool))
        scored.sort(key=lambda item: (-item[0], item[1]))
        selected = [tool for _, _, tool in scored]
        if limit is not None:
            return selected[:limit]
        return selected
