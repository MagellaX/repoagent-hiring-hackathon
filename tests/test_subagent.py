from pathlib import Path

from repoagent.eval import prepare_sample_repo
from repoagent.models import ModelAdapter
from repoagent.observability import JsonlTracer
from repoagent.runtime import AgentRuntime
from repoagent.schema import AgentConfig, AgentState, ToolCall, ToolManifestEntry
from repoagent.tools import build_registry


class SubagentOnlyPlanner(ModelAdapter):
    def next_call(self, state: AgentState, manifest: list[ToolManifestEntry]) -> ToolCall | None:
        if state.step == 0:
            return ToolCall("subagent.code_review", {"focus": "test subagent boundary"})
        return None


def test_subagent_runs_with_isolated_scoped_context(tmp_path: Path):
    target = tmp_path / "target"
    prepare_sample_repo(target)
    runtime = AgentRuntime(
        root=target,
        registry=build_registry(),
        model=SubagentOnlyPlanner(),
        config=AgentConfig(max_steps=3, compact_after=8, candidate_tool_count=80),
        tracer=JsonlTracer(),
    )

    state = runtime.run("delegate review")

    result_id = state.result_ids_by_tool["subagent.code_review"][-1]
    output = runtime.artifacts.get(result_id)
    assert output["isolated_context"] is True
    assert output["tool_calls"] >= 4
    assert output["scoped_tool_count"] < len(build_registry().all())
    assert output["findings"]
