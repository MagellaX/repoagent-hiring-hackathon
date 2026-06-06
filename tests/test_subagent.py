from pathlib import Path

from repoagent.artifacts import ArtifactStore
from repoagent.eval import prepare_sample_repo
from repoagent.models import ModelAdapter
from repoagent.observability import JsonlTracer
from repoagent.runtime import AgentRuntime
from repoagent.schema import AgentConfig, AgentState, ToolCall, ToolManifestEntry
from repoagent.tools import build_registry
from repoagent.tools.base import ToolContext
from repoagent.tools.subagent import _live_planner, _live_worker_registry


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


def test_live_planner_accepts_repair_guard_options(tmp_path: Path):
    planner = _live_planner(
        ToolContext(
            root=tmp_path,
            args={},
            artifacts=ArtifactStore(),
            tracer=JsonlTracer(),
            session_id="test",
        ),
        role_instructions="repair",
        focus_tool_names=("fs.read_text", "fs.write_text"),
        required_tool_counts={},
        repeat_tool_limits={},
        max_tool_calls_before_finish=3,
        required_arguments_by_tool={},
        mutation_tool_names=("fs.write_text",),
        finish_after_successful_post_mutation_validation=True,
        post_mutation_success_tool_names=("quality.run_tests", "quality.run_lint_python"),
        protect_test_files_from_mutation=True,
        require_source_read_before_mutation=True,
        require_imported_source_read_before_mutation=True,
    )

    assert planner.finish_after_successful_post_mutation_validation is True
    assert planner.post_mutation_success_tool_names == (
        "quality.run_tests",
        "quality.run_lint_python",
    )
    assert planner.protect_test_files_from_mutation is True
    assert planner.require_source_read_before_mutation is True
    assert planner.require_imported_source_read_before_mutation is True


def test_live_worker_registry_exposes_semantic_probe():
    names = {tool.name for tool in _live_worker_registry().all()}

    assert "quality.semantic_probe" in names
