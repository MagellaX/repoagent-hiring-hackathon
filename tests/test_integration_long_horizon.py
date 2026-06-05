from pathlib import Path

from repoagent.eval import evaluate, evaluate_repair, evaluate_repair_suite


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
    assert not result.rollback_restored
    assert result.evidence_composed
    assert result.total_steps >= 20
    assert "RepoAgent Repair Evaluation: PASS" in Path(result.report).read_text(encoding="utf-8")


def test_repair_suite_runs_multiple_broken_repositories(tmp_path: Path):
    result = evaluate_repair_suite(
        target_root=tmp_path / "suite",
        output=tmp_path / "repair-suite-report.md",
        trace_dir=tmp_path / "traces",
        scenario_names=["slugify", "last-item", "receipt-total"],
    )

    assert result.passed, result.failures
    assert result.case_count == 3
    assert result.passed_cases == 3
    assert all(case.tests_before_failed for case in result.cases)
    assert all(case.tests_after_passed for case in result.cases)


def test_repair_eval_handles_coordinated_multi_file_patch(tmp_path: Path):
    result = evaluate_repair(
        target=tmp_path / "receipt-target",
        output=tmp_path / "receipt-eval-report.md",
        trace_path=tmp_path / "receipt-eval-trace.jsonl",
        scenario_name="receipt-total",
    )

    money = tmp_path / "receipt-target" / "money.py"
    receipt = tmp_path / "receipt-target" / "receipt.py"

    assert result.passed, result.failures
    assert result.total_steps > 30
    assert "Decimal" in money.read_text(encoding="utf-8")
    assert "quantity" in receipt.read_text(encoding="utf-8")
