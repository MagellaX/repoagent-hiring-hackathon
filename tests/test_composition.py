from pathlib import Path

from repoagent.artifacts import ArtifactStore
from repoagent.models import ModelAdapter
from repoagent.observability import JsonlTracer
from repoagent.runtime import AgentRuntime
from repoagent.schema import AgentConfig, AgentState, ToolCall, ToolManifestEntry
from repoagent.tools import build_registry


def test_artifact_store_resolves_nested_references():
    store = ArtifactStore()
    store.put("result_a", {"files": ["a.py", "b.py"], "meta": {"count": 2}})

    resolved = store.resolve(
        {
            "paths": {"$ref": {"id": "result_a", "path": "files"}},
            "count": {"$ref": {"id": "result_a", "path": "meta.count"}},
        }
    )

    assert resolved == {"paths": ["a.py", "b.py"], "count": 2}


class CompositionPlanner(ModelAdapter):
    def next_call(self, state: AgentState, manifest: list[ToolManifestEntry]) -> ToolCall | None:
        if state.step == 0:
            return ToolCall("fs.tree", {"path": "."})
        if state.step == 1:
            result_id = state.result_ids_by_tool["fs.tree"][-1]
            return ToolCall(
                "fs.read_many",
                {"paths": {"$ref": {"id": result_id, "path": "files"}}, "limit": 2},
            )
        return None


def test_runtime_composes_tool_outputs(tmp_path: Path):
    (tmp_path / "a.txt").write_text("alpha", encoding="utf-8")
    (tmp_path / "b.txt").write_text("beta", encoding="utf-8")

    runtime = AgentRuntime(
        root=tmp_path,
        registry=build_registry(),
        model=CompositionPlanner(),
        config=AgentConfig(max_steps=4, compact_after=8, candidate_tool_count=80),
        tracer=JsonlTracer(),
    )
    state = runtime.run("read files from a prior tree result")

    assert state.status == "complete"
    assert state.total_steps == 2
    read_result_id = state.result_ids_by_tool["fs.read_many"][-1]
    assert runtime.artifacts.get(read_result_id)["count"] == 2
