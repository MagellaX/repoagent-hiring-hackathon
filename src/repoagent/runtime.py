"""Autonomous agent runtime."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from repoagent.artifacts import ArtifactStore
from repoagent.checkpoint import JsonCheckpointStore
from repoagent.errors import AgentError, ErrorPayload, ToolExecutionError
from repoagent.models import ModelAdapter
from repoagent.observability import JsonlTracer
from repoagent.rate_limit import TokenBucketRateLimiter
from repoagent.registry import ToolRegistry, ToolSpec
from repoagent.retry import RetryPolicy
from repoagent.schema import AgentConfig, AgentState, Observation, ToolCall, ToolResult
from repoagent.tools.base import ToolContext


@dataclass(slots=True)
class AgentRuntime:
    root: Path
    registry: ToolRegistry
    model: ModelAdapter
    config: AgentConfig = field(default_factory=AgentConfig)
    tracer: JsonlTracer = field(default_factory=JsonlTracer)
    artifacts: ArtifactStore = field(default_factory=ArtifactStore)
    retry_policy: RetryPolicy = field(default_factory=RetryPolicy)
    rate_limiter: TokenBucketRateLimiter = field(default_factory=TokenBucketRateLimiter)
    registry_factory: Any = None
    checkpoint_store: JsonCheckpointStore | None = None
    parent_session_id: str | None = None
    parent_call_id: str | None = None
    role: str = "lead"

    def run(self, objective: str, *, resume: bool = False) -> AgentState:
        if resume and self.checkpoint_store and self.checkpoint_store.exists():
            state, artifacts = self.checkpoint_store.load()
            self.artifacts = artifacts
            state.status = "running"
            self.tracer.emit(
                "session_resumed",
                session_id=state.session_id,
                objective=state.objective,
                root=str(state.root),
                role=self.role,
                resumed_from_step=state.total_steps,
                parent_session_id=self.parent_session_id,
                parent_call_id=self.parent_call_id,
            )
        else:
            state = AgentState(objective=objective, root=self.root.resolve())
        self.tracer.emit(
            "session_started",
            session_id=state.session_id,
            objective=objective,
            root=str(state.root),
            tool_count=len(self.registry.all()),
            namespaces=sorted(self.registry.namespaces()),
            role=self.role,
            parent_session_id=self.parent_session_id,
            parent_call_id=self.parent_call_id,
            resumed=resume,
        )
        while state.status == "running" and state.step < self.config.max_steps:
            query = " ".join([state.objective, *state.working_memory[-3:]])
            manifest = self.registry.manifest(query, limit=self.config.candidate_tool_count)
            try:
                call = self.model.next_call(state, manifest)
                self._emit_planner_events(state)
            except AgentError as exc:
                self._emit_planner_events(state)
                state.status = "failed"
                self.tracer.emit(
                    "planner_failed",
                    session_id=state.session_id,
                    step=state.step + 1,
                    error=asdict(exc.to_payload()),
                )
                break
            except Exception as exc:  # pragma: no cover - defensive model boundary
                self._emit_planner_events(state)
                state.status = "failed"
                payload = ToolExecutionError(
                    str(exc),
                    details={"type": type(exc).__name__},
                ).to_payload()
                self.tracer.emit(
                    "planner_failed",
                    session_id=state.session_id,
                    step=state.step + 1,
                    error=asdict(payload),
                )
                break
            if call is None:
                state.status = "complete"
                break
            result = self._execute(state, call)
            state.total_steps += 1
            state.observations.append(Observation(call=call, result=result, step=state.total_steps))
            if result.ok:
                state.result_ids_by_tool.setdefault(result.tool_name, []).append(result.result_id)
                self.artifacts.put(result.result_id, result.output)
            state.outputs_by_result_id[result.result_id] = result.output
            self._compact_if_needed(state)
            self._save_checkpoint(state)
            if (
                self.config.interrupt_after_steps is not None
                and state.total_steps >= self.config.interrupt_after_steps
            ):
                state.status = "interrupted"
                self._save_checkpoint(state)
                self.tracer.emit(
                    "session_interrupted",
                    session_id=state.session_id,
                    total_steps=state.total_steps,
                    reason="configured fault injection",
                )
                break
        if state.status == "running":
            state.status = "failed"
        self._save_checkpoint(state)
        self.tracer.emit(
            "session_completed",
            session_id=state.session_id,
            status=state.status,
            total_steps=state.total_steps,
            memory_items=len(state.working_memory),
        )
        return state

    def _execute(self, state: AgentState, call: ToolCall) -> ToolResult:
        self.tracer.emit(
            "tool_started",
            session_id=state.session_id,
            step=state.step + 1,
            tool=call.name,
            call_id=call.call_id,
            reason=call.reason,
        )
        try:
            spec = self.registry.get(call.name)
            resolved_args = self.artifacts.resolve(call.arguments)

            def invoke() -> dict[str, Any]:
                if spec.external:
                    self.rate_limiter.acquire()
                return self._invoke_tool(state, spec, resolved_args, call.call_id)

            if spec.retryable or spec.external:
                output, attempts = self.retry_policy.run(invoke)
            else:
                output = invoke()
                attempts = 1
            result = ToolResult(tool_name=call.name, output=output, call_id=call.call_id)
            self.tracer.emit(
                "tool_succeeded",
                session_id=state.session_id,
                step=state.step + 1,
                tool=call.name,
                call_id=call.call_id,
                result_id=result.result_id,
                attempts=attempts,
                output_keys=sorted(output.keys()),
            )
            return result
        except AgentError as exc:
            return self._error_result(state, call, exc.to_payload())
        except Exception as exc:  # pragma: no cover - defensive boundary
            payload = ToolExecutionError(str(exc), details={"type": type(exc).__name__}).to_payload()
            return self._error_result(state, call, payload)

    def _invoke_tool(
        self,
        state: AgentState,
        spec: ToolSpec,
        args: dict[str, Any],
        call_id: str,
    ) -> dict[str, Any]:
        context = ToolContext(
            root=state.root,
            args=args,
            artifacts=self.artifacts,
            tracer=self.tracer,
            session_id=state.session_id,
            call_id=call_id,
            registry_factory=self.registry_factory,
        )
        return spec.handler(context)

    def _save_checkpoint(self, state: AgentState) -> None:
        if self.checkpoint_store is not None:
            self.checkpoint_store.save(state, self.artifacts)

    def _emit_planner_events(self, state: AgentState) -> None:
        consume = getattr(self.model, "consume_trace_events", None)
        if not callable(consume):
            return
        for event in consume():
            self.tracer.emit(
                "planner_model_attempt",
                session_id=state.session_id,
                step=state.step + 1,
                **event,
            )

    def _error_result(self, state: AgentState, call: ToolCall, payload: ErrorPayload) -> ToolResult:
        result = ToolResult(
            tool_name=call.name,
            output={"error": asdict(payload)},
            call_id=call.call_id,
            ok=False,
            error=payload,
        )
        self.tracer.emit(
            "tool_failed",
            session_id=state.session_id,
            step=state.step + 1,
            tool=call.name,
            call_id=call.call_id,
            result_id=result.result_id,
            error=asdict(payload),
        )
        return result

    def _compact_if_needed(self, state: AgentState) -> None:
        if len(state.observations) <= self.config.compact_after:
            return
        keep = max(3, self.config.compact_after // 2)
        older = state.observations[:-keep]
        state.observations = state.observations[-keep:]
        summary = "; ".join(
            f"{obs.step}:{obs.call.name}->{obs.result.result_id} ok={obs.result.ok}"
            for obs in older
        )
        state.working_memory.append(summary)
        self.tracer.emit(
            "context_compacted",
            session_id=state.session_id,
            compacted=len(older),
            retained=len(state.observations),
            memory_items=len(state.working_memory),
        )
