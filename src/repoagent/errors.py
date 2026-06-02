"""Typed errors used by the agent runtime and tools."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class ErrorPayload:
    code: str
    message: str
    retryable: bool = False
    details: dict[str, Any] | None = None


class AgentError(Exception):
    code = "agent_error"
    retryable = False

    def __init__(self, message: str, *, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.details = details or {}

    def to_payload(self) -> ErrorPayload:
        return ErrorPayload(
            code=self.code,
            message=str(self),
            retryable=self.retryable,
            details=self.details,
        )


class ToolNotFoundError(AgentError):
    code = "tool_not_found"


class ToolValidationError(AgentError):
    code = "tool_validation_error"


class ToolExecutionError(AgentError):
    code = "tool_execution_error"


class RetryableToolError(ToolExecutionError):
    code = "retryable_tool_error"
    retryable = True


class ExternalRateLimitError(RetryableToolError):
    code = "external_rate_limit"


class PathBoundaryError(ToolValidationError):
    code = "path_boundary_error"
