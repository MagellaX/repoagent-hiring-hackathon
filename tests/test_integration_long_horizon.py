from pathlib import Path

from repoagent.eval import evaluate, evaluate_repair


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


def test_repair_eval_proves_before_after_patch(tmp_path: Path):
    result = evaluate_repair(
        target=tmp_path / "repair-target",
        output=tmp_path / "repair-eval-report.md",
        trace_path=tmp_path / "repair-eval-trace.jsonl",
    )

    assert result.passed, result.failures
    assert result.tests_before_failed
    assert result.tests_after_passed
    assert result.patch_applied
    assert result.evidence_composed
    assert result.total_steps >= 20
    assert "RepoAgent Repair Evaluation: PASS" in Path(result.report).read_text(encoding="utf-8")
