"""Runtime schema objects shared across model, registry, and tools."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from repoagent.errors import ErrorPayload


Json = dict[str, Any] | list[Any] | str | int | float | bool | None


@dataclass(slots=True)
class ToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    call_id: str = field(default_factory=lambda: f"call_{uuid4().hex[:10]}")


@dataclass(slots=True)
class ToolResult:
    tool_name: str
    output: dict[str, Any]
    call_id: str
    ok: bool = True
    error: ErrorPayload | None = None
    result_id: str = field(default_factory=lambda: f"result_{uuid4().hex[:12]}")


@dataclass(slots=True)
class Observation:
    call: ToolCall
    result: ToolResult
    step: int


@dataclass(slots=True)
class AgentConfig:
    max_steps: int = 40
    compact_after: int = 8
    candidate_tool_count: int = 18
    session_name: str = "repoagent"
    interrupt_after_steps: int | None = None


@dataclass(slots=True)
class AgentState:
    objective: str
    root: Path
    session_id: str = field(default_factory=lambda: f"session_{uuid4().hex[:10]}")
    observations: list[Observation] = field(default_factory=list)
    working_memory: list[str] = field(default_factory=list)
    result_ids_by_tool: dict[str, list[str]] = field(default_factory=dict)
    outputs_by_result_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    total_steps: int = 0
    status: Literal["running", "complete", "failed", "interrupted"] = "running"

    @property
    def step(self) -> int:
        return self.total_steps

    @property
    def last_result(self) -> ToolResult | None:
        if not self.observations:
            return None
        return self.observations[-1].result


@dataclass(frozen=True, slots=True)
class ToolManifestEntry:
    name: str
    namespace: str
    description: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    retryable: bool = False
    external: bool = False
