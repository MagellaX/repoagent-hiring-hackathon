from pathlib import Path

from repoagent.eval import evaluate


def test_eval_harness_runs_long_horizon_session(tmp_path: Path):
    result = evaluate(
        target=tmp_path / "eval-target",
        output=tmp_path / "eval-report.md",
        trace_path=tmp_path / "eval-trace.jsonl",
    )

    assert result.passed, result.failures
    assert result.tool_count >= 50
    assert result.namespace_count >= 4
    assert result.total_steps >= 20
    assert result.subagent_called
    assert result.composition_seen
    assert result.context_compacted
    assert "RepoAgent Evaluation: PASS" in Path(result.report).read_text(encoding="utf-8")
