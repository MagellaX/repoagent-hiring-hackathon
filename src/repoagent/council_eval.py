"""Outcome-based, multi-trial evaluation for the live autonomous repair council."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from repoagent.artifacts import ArtifactStore
from repoagent.checkpoint import JsonCheckpointStore
from repoagent.eval import prepare_repair_repo
from repoagent.models import OpenAICompatiblePlanner, RepairCouncilPlanner
from repoagent.observability import JsonlTracer
from repoagent.runtime import AgentRuntime
from repoagent.schema import AgentConfig
from repoagent.tools import build_registry
from repoagent.tools.base import ToolContext
from repoagent.tools.quality import run_tests


@dataclass(slots=True)
class CouncilTrialResult:
    scenario: str
    trial: int
    passed: bool
    status: str
    parent_steps: int
    final_tests_passed: bool
    investigator_sessions: int
    worker_sessions: int
    verifier_sessions: int
    candidate_count: int
    verified_count: int
    audit_approved: bool
    context_compactions: int
    report_written: bool
    trace: str
    checkpoint: str
    failures: list[str]
    baseline_passed: bool | None = None


@dataclass(slots=True)
class CouncilEvalResult:
    passed: bool
    trials: int
    passed_trials: int
    success_rate: float
    baseline_success_rate: float | None
    report: str
    cases: list[CouncilTrialResult]
    failures: list[str]


def evaluate_council_trials(
    target_root: Path,
    output: Path,
    trace_dir: Path,
    *,
    model: str,
    delegate_model: str | None,
    base_url: str,
    timeout_seconds: float,
    max_tokens: int,
    delegate_max_tokens: int,
    trials_per_scenario: int = 1,
    scenario_names: Iterable[str] = ("slugify", "last-item", "config-bool"),
    include_baseline: bool = False,
) -> CouncilEvalResult:
    cases: list[CouncilTrialResult] = []
    failures: list[str] = []
    trace_dir.mkdir(parents=True, exist_ok=True)
    for scenario in scenario_names:
        for trial in range(1, trials_per_scenario + 1):
            target = target_root / scenario / f"trial-{trial}"
            prepare_repair_repo(target, scenario)
            trace = trace_dir / f"council-{scenario}-trial-{trial}.jsonl"
            checkpoint = trace_dir / f"council-{scenario}-trial-{trial}.checkpoint.json"
            trace.unlink(missing_ok=True)
            checkpoint.unlink(missing_ok=True)
            runtime = AgentRuntime(
                root=target,
                registry=build_registry(),
                model=RepairCouncilPlanner(
                    model=model,
                    delegate_model=delegate_model,
                    base_url=base_url,
                    timeout_seconds=timeout_seconds,
                    max_tokens=max_tokens,
                    delegate_max_tokens=delegate_max_tokens,
                    max_selection_attempts=6,
                    temperature=0.2,
                ),
                config=AgentConfig(max_steps=44, compact_after=8, candidate_tool_count=90),
                tracer=JsonlTracer(trace),
                checkpoint_store=JsonCheckpointStore(checkpoint),
                role="repair-council-lead",
            )
            state = runtime.run(_solution_free_objective())
            baseline_passed = None
            if include_baseline:
                baseline_passed = _run_single_agent_baseline(
                    target_root / scenario / f"baseline-{trial}",
                    scenario,
                    trace_dir / f"baseline-{scenario}-trial-{trial}.jsonl",
                    model=model,
                    base_url=base_url,
                    timeout_seconds=timeout_seconds,
                )
            trial_result = _grade_trial(
                scenario=scenario,
                trial=trial,
                target=target,
                state=state,
                trace=trace,
                checkpoint=checkpoint,
                baseline_passed=baseline_passed,
            )
            cases.append(trial_result)
            if not trial_result.passed:
                failures.extend(
                    f"{scenario} trial {trial}: {failure}" for failure in trial_result.failures
                )
    passed_trials = sum(1 for case in cases if case.passed)
    baseline_cases = [case for case in cases if case.baseline_passed is not None]
    baseline_success_rate = (
        sum(1 for case in baseline_cases if case.baseline_passed) / len(baseline_cases)
        if baseline_cases
        else None
    )
    result = CouncilEvalResult(
        passed=not failures,
        trials=len(cases),
        passed_trials=passed_trials,
        success_rate=passed_trials / len(cases) if cases else 0.0,
        baseline_success_rate=baseline_success_rate,
        report=str(output),
        cases=cases,
        failures=failures,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_render_report(result), encoding="utf-8")
    return result


def council_result_to_json(result: CouncilEvalResult) -> str:
    return json.dumps(asdict(result), indent=2, sort_keys=True)


def _grade_trial(
    *,
    scenario: str,
    trial: int,
    target: Path,
    state,
    trace: Path,
    checkpoint: Path,
    baseline_passed: bool | None,
) -> CouncilTrialResult:
    events = _read_trace(trace)
    final_tests = _grade_repository(target)
    roles = [event.get("role") for event in events if event.get("event") == "session_started"]
    candidate_count = len(state.result_ids_by_tool.get("subagent.repair_candidate", []))
    verified_count = len(state.result_ids_by_tool.get("subagent.verify_candidate", []))
    audits = state.result_ids_by_tool.get("council.audit_decision", [])
    audit = state.outputs_by_result_id.get(audits[-1], {}) if audits else {}
    failures = []
    if state.status != "complete":
        failures.append(f"lead session status was {state.status}")
    if state.total_steps < 20:
        failures.append("lead session completed fewer than 20 tool calls")
    if final_tests.get("returncode") != 0:
        failures.append("final repository state did not pass tests")
    if roles.count("investigator") < 2:
        failures.append("fewer than two isolated investigator sessions")
    if roles.count("repair-worker") < 2:
        failures.append("fewer than two isolated repair-worker sessions")
    if roles.count("verifier") < 2:
        failures.append("fewer than two isolated verifier sessions")
    if audit.get("approved") is not True:
        failures.append("council decision audit did not approve a candidate")
    report_written = (target / "COUNCIL_REPORT.md").exists()
    if not report_written:
        failures.append("council report was not written")
    return CouncilTrialResult(
        scenario=scenario,
        trial=trial,
        passed=not failures,
        status=state.status,
        parent_steps=state.total_steps,
        final_tests_passed=final_tests.get("returncode") == 0,
        investigator_sessions=roles.count("investigator"),
        worker_sessions=roles.count("repair-worker"),
        verifier_sessions=roles.count("verifier"),
        candidate_count=candidate_count,
        verified_count=verified_count,
        audit_approved=audit.get("approved") is True,
        context_compactions=sum(1 for event in events if event.get("event") == "context_compacted"),
        report_written=report_written,
        trace=str(trace),
        checkpoint=str(checkpoint),
        failures=failures,
        baseline_passed=baseline_passed,
    )


def _run_single_agent_baseline(
    target: Path,
    scenario: str,
    trace: Path,
    *,
    model: str,
    base_url: str,
    timeout_seconds: float,
) -> bool:
    prepare_repair_repo(target, scenario)
    planner = OpenAICompatiblePlanner(
        model=model,
        base_url=base_url,
        timeout_seconds=timeout_seconds,
        temperature=0.2,
        max_selection_attempts=6,
        focus_tool_names=(
            "repo.detect",
            "repo.test_discovery",
            "fs.tree",
            "fs.read_text",
            "fs.search_text",
            "fs.write_text",
            "code.api_surface",
            "code.extract_symbols",
            "code.format_python_ast",
            "quality.run_tests",
            "quality.run_lint_python",
            "patch.snapshot_file",
            "patch.replace_function_body",
        ),
        role_instructions=(
            "Act as one autonomous coding agent. Discover and repair the failing tests without "
            "target or solution hints. Author the patch yourself and do not finish before running "
            "tests before and after the change."
        ),
        required_tool_counts_before_finish={"quality.run_tests": 2},
        allow_repeated_tools=("quality.run_tests", "fs.read_text"),
    )
    runtime = AgentRuntime(
        root=target,
        registry=build_registry(),
        model=planner,
        config=AgentConfig(max_steps=28, compact_after=8, candidate_tool_count=90),
        tracer=JsonlTracer(trace),
        role="single-agent-baseline",
    )
    runtime.run(_solution_free_objective())
    return _grade_repository(target).get("returncode") == 0


def _grade_repository(target: Path) -> dict[str, object]:
    return run_tests(
        ToolContext(
            root=target,
            args={"args": ["-q"], "timeout_seconds": 60},
            artifacts=ArtifactStore(),
            tracer=JsonlTracer(),
            session_id="outcome-grader",
        )
    )


def _solution_free_objective() -> str:
    return (
        "Autonomously repair the failing tests in this unknown repository. Discover the root cause "
        "and author the repair without target or solution hints. Use independent investigators, "
        "repair workers, and adversarial verifiers; apply only an audited candidate."
    )


def _read_trace(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _render_report(result: CouncilEvalResult) -> str:
    lines = [
        f"# RepoAgent Live Council Evaluation: {'PASS' if result.passed else 'FAIL'}",
        "",
        f"- Trials: `{result.trials}`",
        f"- Passed trials: `{result.passed_trials}`",
        f"- Council success rate: `{result.success_rate:.1%}`",
        f"- Single-agent baseline success rate: `{result.baseline_success_rate if result.baseline_success_rate is not None else 'not run'}`",
        "- Solution hints supplied to agents: `False`",
        "",
        "| Scenario | Trial | Pass | Parent Steps | Investigators | Workers | Verifiers | Audit | Baseline |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for case in result.cases:
        lines.append(
            f"| {case.scenario} | {case.trial} | {case.passed} | {case.parent_steps} | "
            f"{case.investigator_sessions} | {case.worker_sessions} | {case.verifier_sessions} | "
            f"{case.audit_approved} | {case.baseline_passed} |"
        )
    if result.failures:
        lines.extend(["", "## Failures", ""])
        lines.extend(f"- {failure}" for failure in result.failures)
    return "\n".join(lines) + "\n"
