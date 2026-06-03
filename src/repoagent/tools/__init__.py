"""Tool registry assembly."""

from __future__ import annotations

from repoagent.registry import ToolRegistry
from repoagent.tools import code, external, filesystem, patching, planning, quality, reporting, repository


def build_registry(*, include_subagents: bool = True) -> ToolRegistry:
    registry = ToolRegistry()
    for module in [filesystem, repository, code, quality, patching, planning, reporting, external]:
        module.register(registry)
    if include_subagents:
        from repoagent.tools import subagent

        subagent.register(registry)
    return registry
