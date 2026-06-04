import json
from pathlib import Path

from repoagent.artifacts import ArtifactStore
from repoagent.checkpoint import JsonCheckpointStore
from repoagent.models import ModelAdapter
from repoagent.observability import JsonlTracer
from repoagent.runtime import AgentRuntime
from repoagent.schema import AgentConfig, AgentState, ToolCall, ToolManifestEntry
from repoagent.tools import build_registry


class ResumePlanner(ModelAdapter):
    def next_call(self, state: AgentState, manifest: list[ToolManifestEntry]) -> ToolCall | None:
        if state.step == 0:
            return ToolCall("fs.tree", {"path": "."})
        if state.step == 1:
            result_id = state.result_ids_by_tool["fs.tree"][-1]
            return ToolCall(
                "fs.read_many",
                {"paths": {"$ref": {"id": result_id, "path": "files"}}},
            )
        return None


def test_runtime_resumes_from_durable_checkpoint(tmp_path: Path):
    target = tmp_path / "target"
    target.mkdir()
    (target / "note.txt").write_text("persist me", encoding="utf-8")
    checkpoint = JsonCheckpointStore(tmp_path / "checkpoint.json")
    trace = tmp_path / "trace.jsonl"

    interrupted = AgentRuntime(
        root=target,
        registry=build_registry(),
        model=ResumePlanner(),
        config=AgentConfig(max_steps=4, interrupt_after_steps=1),
        tracer=JsonlTracer(trace),
        checkpoint_store=checkpoint,
    ).run("read files with crash recovery")

    resumed = AgentRuntime(
        root=target,
        registry=build_registry(),
        model=ResumePlanner(),
        config=AgentConfig(max_steps=4),
        tracer=JsonlTracer(trace),
        checkpoint_store=checkpoint,
    ).run("read files with crash recovery", resume=True)

    assert interrupted.status == "interrupted"
    assert resumed.status == "complete"
    assert resumed.session_id == interrupted.session_id
    assert resumed.total_steps == 2
    assert "fs.read_many" in resumed.result_ids_by_tool
    events = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    assert any(event["event"] == "session_resumed" for event in events)


def test_checkpoint_load_recovers_newer_valid_atomic_temporary(tmp_path: Path):
    checkpoint = JsonCheckpointStore(tmp_path / "checkpoint.json")
    original = AgentState(objective="recover", root=tmp_path, total_steps=1, status="failed")
    checkpoint.save(original, ArtifactStore())

    newer_store = JsonCheckpointStore(tmp_path / "newer.json")
    newer = AgentState(objective="recover", root=tmp_path, total_steps=2, status="running")
    newer_store.save(newer, ArtifactStore())
    temporary = checkpoint.path.with_suffix(checkpoint.path.suffix + ".tmp")
    temporary.write_text(newer_store.path.read_text(encoding="utf-8"), encoding="utf-8")
    temporary.touch()

    recovered, _ = checkpoint.load()

    assert recovered.total_steps == 2
    assert recovered.status == "running"
    assert not temporary.exists()


def test_checkpoint_save_retries_transient_atomic_replace_contention(
    tmp_path: Path,
    monkeypatch,
):
    checkpoint = JsonCheckpointStore(
        tmp_path / "checkpoint.json",
        replace_attempts=3,
        replace_base_delay_seconds=0,
    )
    real_replace = Path.replace
    attempts = 0

    def flaky_replace(source: Path, destination: Path):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise PermissionError("simulated Windows file contention")
        return real_replace(source, destination)

    monkeypatch.setattr(Path, "replace", flaky_replace)

    checkpoint.save(
        AgentState(objective="retry", root=tmp_path, total_steps=1),
        ArtifactStore(),
    )

    recovered, _ = checkpoint.load()
    assert attempts == 3
    assert recovered.total_steps == 1
