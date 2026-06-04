"""Durable JSON checkpoints for resumable agent sessions."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from repoagent.artifacts import ArtifactStore
from repoagent.schema import AgentState, Observation, ToolCall, ToolResult
from repoagent.errors import ErrorPayload


@dataclass(slots=True)
class JsonCheckpointStore:
    path: Path
    replace_attempts: int = 5
    replace_base_delay_seconds: float = 0.05

    def save(self, state: AgentState, artifacts: ArtifactStore) -> None:
        payload = {
            "state": {
                "objective": state.objective,
                "root": str(state.root),
                "session_id": state.session_id,
                "working_memory": state.working_memory,
                "result_ids_by_tool": state.result_ids_by_tool,
                "outputs_by_result_id": state.outputs_by_result_id,
                "total_steps": state.total_steps,
                "status": state.status,
                "observations": [self._observation_to_dict(item) for item in state.observations],
            },
            "artifacts": artifacts.export(),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(payload, indent=2, sort_keys=True, default=str)
        temporary = self._temporary_path()
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        self._replace_with_retry(temporary, self.path)

    def load(self) -> tuple[AgentState, ArtifactStore]:
        payload, source = self._load_newest_valid_payload()
        if source == self._temporary_path():
            try:
                self._replace_with_retry(source, self.path)
            except OSError:
                # The valid temporary remains resumable even if another process still holds the target.
                pass
        raw = payload["state"]
        state = AgentState(
            objective=str(raw["objective"]),
            root=Path(raw["root"]),
            session_id=str(raw["session_id"]),
            observations=[self._observation_from_dict(item) for item in raw.get("observations", [])],
            working_memory=list(raw.get("working_memory", [])),
            result_ids_by_tool={
                str(name): [str(result_id) for result_id in result_ids]
                for name, result_ids in raw.get("result_ids_by_tool", {}).items()
            },
            outputs_by_result_id=dict(raw.get("outputs_by_result_id", {})),
            total_steps=int(raw.get("total_steps", 0)),
            status=str(raw.get("status", "running")),
        )
        return state, ArtifactStore.from_export(payload.get("artifacts", {}))

    def exists(self) -> bool:
        return self.path.exists() or self._temporary_path().exists()

    def _temporary_path(self) -> Path:
        return self.path.with_suffix(self.path.suffix + ".tmp")

    def _replace_with_retry(self, source: Path, destination: Path) -> None:
        for attempt in range(1, self.replace_attempts + 1):
            try:
                source.replace(destination)
                return
            except OSError:
                if attempt >= self.replace_attempts:
                    raise
                time.sleep(self.replace_base_delay_seconds * (2 ** (attempt - 1)))

    def _load_newest_valid_payload(self) -> tuple[dict[str, Any], Path]:
        candidates = [path for path in (self.path, self._temporary_path()) if path.exists()]
        candidates.sort(key=lambda path: path.stat().st_mtime_ns, reverse=True)
        errors: list[str] = []
        for candidate in candidates:
            try:
                payload = json.loads(candidate.read_text(encoding="utf-8"))
                if not isinstance(payload, dict) or "state" not in payload:
                    raise ValueError("checkpoint payload is missing state")
                return payload, candidate
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                errors.append(f"{candidate}: {exc}")
        raise ValueError("no valid checkpoint payload found: " + "; ".join(errors))

    def _observation_to_dict(self, observation: Observation) -> dict[str, Any]:
        return {
            "step": observation.step,
            "call": asdict(observation.call),
            "result": {
                **asdict(observation.result),
                "error": asdict(observation.result.error) if observation.result.error else None,
            },
        }

    def _observation_from_dict(self, raw: dict[str, Any]) -> Observation:
        call = ToolCall(**raw["call"])
        result_raw = dict(raw["result"])
        error_raw = result_raw.pop("error", None)
        result = ToolResult(
            **result_raw,
            error=ErrorPayload(**error_raw) if error_raw else None,
        )
        return Observation(call=call, result=result, step=int(raw["step"]))
