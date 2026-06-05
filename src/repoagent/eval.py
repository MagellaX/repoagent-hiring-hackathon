"""Evaluation harness for RepoAgent."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from repoagent.models import BenchmarkRepairPlanner, BenchmarkReviewPlanner
from repoagent.observability import JsonlTracer
from repoagent.runtime import AgentRuntime
from repoagent.schema import AgentConfig, AgentState
from repoagent.tools import build_registry


@dataclass(slots=True)
class EvalResult:
    passed: bool
    target: str
    trace: str
    report: str
    tool_count: int
    namespace_count: int
    total_steps: int
    subagent_called: bool
    composition_seen: bool
    context_compacted: bool
    failures: list[str]


@dataclass(slots=True)
class RepairEvalResult:
    passed: bool
    scenario: str
    target: str
    trace: str
    report: str
    generated_repair_report: str
    tool_count: int
    namespace_count: int
    total_steps: int
    tests_before_failed: bool
    tests_after_passed: bool
    patch_applied: bool
    rollback_restored: bool
    subagent_called: bool
    evidence_composed: bool
    failures: list[str]


@dataclass(frozen=True, slots=True)
class RepairEdit:
    target_file: str
    target_function: str
    replacement_body: str
    removed_marker: str


@dataclass(frozen=True, slots=True)
class RepairScenario:
    name: str
    description: str
    target_file: str
    target_function: str
    replacement_body: str
    removed_marker: str
    files: dict[str, str]
    edits: tuple[RepairEdit, ...] = ()

    def repair_edits(self) -> tuple[RepairEdit, ...]:
        if self.edits:
            return self.edits
        return (
            RepairEdit(
                target_file=self.target_file,
                target_function=self.target_function,
                replacement_body=self.replacement_body,
                removed_marker=self.removed_marker,
            ),
        )


@dataclass(slots=True)
class RepairSuiteResult:
    passed: bool
    report: str
    case_count: int
    passed_cases: int
    cases: list[RepairEvalResult]
    failures: list[str]


REPAIR_SCENARIOS: dict[str, RepairScenario] = {
    "slugify": RepairScenario(
        name="slugify",
        description="Normalize text into URL slugs by collapsing punctuation and whitespace.",
        target_file="slugify.py",
        target_function="normalize_slug",
        replacement_body="\n".join(
            [
                "value = text.strip().lower()",
                "value = re.sub(r\"[^a-z0-9]+\", \"-\", value)",
                "return value.strip(\"-\")",
            ]
        ),
        removed_marker="return text.strip().lower()",
        files={
            "slugify.py": "\n".join(
                [
                    '"""Slug normalization utilities."""',
                    "",
                    "import re",
                    "",
                    "",
                    "def normalize_slug(text: str) -> str:",
                    "    # TODO: collapse punctuation and whitespace into one separator.",
                    "    return text.strip().lower()",
                    "",
                ]
            ),
            "test_slugify.py": "\n".join(
                [
                    "from slugify import normalize_slug",
                    "",
                    "",
                    "def test_normalize_slug_replaces_spaces():",
                    "    assert normalize_slug('Hello World') == 'hello-world'",
                    "",
                    "",
                    "def test_normalize_slug_collapses_punctuation():",
                    "    assert normalize_slug('  Ship: It!! Now  ') == 'ship-it-now'",
                    "",
                ]
            ),
        },
    ),
    "last-item": RepairScenario(
        name="last-item",
        description="Fix an off-by-one sequence helper and define empty-list behavior.",
        target_file="sequence_tools.py",
        target_function="last_item",
        replacement_body="\n".join(
            [
                "if not items:",
                "    raise ValueError(\"items must not be empty\")",
                "return items[-1]",
            ]
        ),
        removed_marker="return items[len(items)]",
        files={
            "sequence_tools.py": "\n".join(
                [
                    '"""Sequence helpers."""',
                    "",
                    "",
                    "def last_item(items):",
                    "    # TODO: this helper breaks on every non-empty list.",
                    "    return items[len(items)]",
                    "",
                ]
            ),
            "test_sequence_tools.py": "\n".join(
                [
                    "import pytest",
                    "",
                    "from sequence_tools import last_item",
                    "",
                    "",
                    "def test_last_item_returns_final_value():",
                    "    assert last_item([1, 2, 3]) == 3",
                    "",
                    "",
                    "def test_last_item_rejects_empty_list():",
                    "    with pytest.raises(ValueError):",
                    "        last_item([])",
                    "",
                ]
            ),
        },
    ),
    "config-bool": RepairScenario(
        name="config-bool",
        description="Parse common boolean-like config values instead of using Python truthiness.",
        target_file="config_flags.py",
        target_function="feature_enabled",
        replacement_body="\n".join(
            [
                "if value is None:",
                "    return False",
                "if isinstance(value, bool):",
                "    return value",
                "normalized = str(value).strip().lower()",
                "return normalized in {\"1\", \"true\", \"yes\", \"on\"}",
            ]
        ),
        removed_marker="return bool(value)",
        files={
            "config_flags.py": "\n".join(
                [
                    '"""Feature-flag parsing helpers."""',
                    "",
                    "",
                    "def feature_enabled(value) -> bool:",
                    "    # TODO: string values like 'false' should not be enabled.",
                    "    return bool(value)",
                    "",
                ]
            ),
            "test_config_flags.py": "\n".join(
                [
                    "from config_flags import feature_enabled",
                    "",
                    "",
                    "def test_false_like_values_are_disabled():",
                    "    assert feature_enabled('false') is False",
                    "    assert feature_enabled('0') is False",
                    "    assert feature_enabled('') is False",
                    "    assert feature_enabled(None) is False",
                    "",
                    "",
                    "def test_true_like_values_are_enabled():",
                    "    assert feature_enabled('true') is True",
                    "    assert feature_enabled('YES') is True",
                    "    assert feature_enabled(True) is True",
                    "",
                ]
            ),
        },
    ),
    "receipt-total": RepairScenario(
        name="receipt-total",
        description="Repair a cross-module receipt total that needs exact cent conversion and quantity handling.",
        target_file="money.py",
        target_function="cents",
        replacement_body="\n".join(
            [
                "from decimal import Decimal, ROUND_HALF_UP",
                "value = Decimal(str(amount))",
                "return int((value * 100).quantize(Decimal(\"1\"), rounding=ROUND_HALF_UP))",
            ]
        ),
        removed_marker="return int(float(amount) * 100)",
        edits=(
            RepairEdit(
                target_file="money.py",
                target_function="cents",
                replacement_body="\n".join(
                    [
                        "from decimal import Decimal, ROUND_HALF_UP",
                        "value = Decimal(str(amount))",
                        "return int((value * 100).quantize(Decimal(\"1\"), rounding=ROUND_HALF_UP))",
                    ]
                ),
                removed_marker="return int(float(amount) * 100)",
            ),
            RepairEdit(
                target_file="receipt.py",
                target_function="receipt_total",
                replacement_body="\n".join(
                    [
                        "total = 0",
                        "for line in lines:",
                        "    total += cents(line[\"price\"]) * int(line.get(\"quantity\", 1))",
                        "return total",
                    ]
                ),
                removed_marker="return sum(cents(line[\"price\"]) for line in lines)",
            ),
        ),
        files={
            "money.py": "\n".join(
                [
                    '"""Money conversion helpers."""',
                    "",
                    "",
                    "def cents(amount: str) -> int:",
                    "    # TODO: binary float truncation loses cents at receipt boundaries.",
                    "    return int(float(amount) * 100)",
                    "",
                ]
            ),
            "receipt.py": "\n".join(
                [
                    '"""Receipt total helpers."""',
                    "",
                    "from money import cents",
                    "",
                    "",
                    "def receipt_total(lines):",
                    "    # TODO: quantity is ignored when calculating totals.",
                    "    return sum(cents(line[\"price\"]) for line in lines)",
                    "",
                ]
            ),
            "test_receipt.py": "\n".join(
                [
                    "from money import cents",
                    "from receipt import receipt_total",
                    "",
                    "",
                    "def test_cent_conversion_rounds_half_up_without_float_truncation():",
                    "    assert cents(\"10.015\") == 1002",
                    "",
                    "",
                    "def test_receipt_total_respects_quantity():",
                    "    lines = [",
                    "        {\"price\": \"2.50\", \"quantity\": 3},",
                    "        {\"price\": \"1.25\", \"quantity\": 2},",
                    "    ]",
                    "    assert receipt_total(lines) == 1000",
                    "",
                ]
            ),
        },
    ),
}


def prepare_sample_repo(target: Path) -> None:
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    (target / "README.md").write_text(
        "# Demo Target\n\nSmall repository used by RepoAgent's evaluation harness.\n",
        encoding="utf-8",
    )
    (target / "pyproject.toml").write_text(
        "[project]\nname = \"demo-target\"\nversion = \"0.1.0\"\n",
        encoding="utf-8",
    )
    (target / ".gitignore").write_text("__pycache__/\n.pytest_cache/\n", encoding="utf-8")
    (target / "calculator.py").write_text(
        "\n".join(
            [
                '"""Tiny module for evaluation."""',
                "",
                "import subprocess",
                "",
                "",
                "def add(left: int, right: int) -> int:",
                "    return left + right",
                "",
                "",
                "def risky_echo(value: str) -> str:",
                "    # TODO: replace subprocess use with a pure-Python implementation.",
                "    completed = subprocess.run(",
                "        [\"python\", \"-c\", f\"print({value!r})\"],",
                "        check=True,",
                "        text=True,",
                "        capture_output=True,",
                "    )",
                "    return completed.stdout.strip()",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (target / "test_calculator.py").write_text(
        "\n".join(
            [
                "from calculator import add, risky_echo",
                "",
                "",
                "def test_add():",
                "    assert add(2, 3) == 5",
                "",
                "",
                "def test_risky_echo():",
                "    assert risky_echo('hello') == 'hello'",
                "",
            ]
        ),
        encoding="utf-8",
    )


def prepare_repair_repo(target: Path, scenario_name: str = "slugify") -> RepairScenario:
    scenario = REPAIR_SCENARIOS[scenario_name]
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    (target / "README.md").write_text(
        f"# Broken {scenario.name} Repo\n\n{scenario.description}\n",
        encoding="utf-8",
    )
    (target / "pyproject.toml").write_text(
        f"[project]\nname = \"broken-{scenario.name}\"\nversion = \"0.1.0\"\n",
        encoding="utf-8",
    )
    (target / ".gitignore").write_text("__pycache__/\n.pytest_cache/\n", encoding="utf-8")
    for relative, text in scenario.files.items():
        path = target / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return scenario


def run_agent(target: Path, trace_path: Path, *, report_name: str = "REPOAGENT_REPORT.md") -> AgentState:
    if trace_path.exists():
        trace_path.unlink()
    registry = build_registry()
    runtime = AgentRuntime(
        root=target,
        registry=registry,
        model=BenchmarkReviewPlanner(report_path=report_name),
        config=AgentConfig(max_steps=32, compact_after=8, candidate_tool_count=80),
        tracer=JsonlTracer(trace_path),
    )
    return runtime.run("Review this repository and produce a risk triage report.")


def run_repair_agent(
    target: Path,
    trace_path: Path,
    *,
    report_name: str = "REPAIR_REPORT.md",
    scenario_name: str = "slugify",
) -> AgentState:
    if trace_path.exists():
        trace_path.unlink()
    registry = build_registry()
    scenario = REPAIR_SCENARIOS[scenario_name]
    runtime = AgentRuntime(
        root=target,
        registry=registry,
        model=BenchmarkRepairPlanner(
            report_path=report_name,
            target_file=scenario.target_file,
            target_function=scenario.target_function,
            replacement_body=scenario.replacement_body,
            removed_marker=scenario.removed_marker,
            edits=tuple(
                {
                    "path": edit.target_file,
                    "function_name": edit.target_function,
                    "body": edit.replacement_body,
                    "marker": edit.removed_marker,
                }
                for edit in scenario.repair_edits()
            ),
        ),
        config=AgentConfig(
            max_steps=max(34, 24 + (8 * len(scenario.repair_edits()))),
            compact_after=8,
            candidate_tool_count=90,
        ),
        tracer=JsonlTracer(trace_path),
    )
    return runtime.run(
        f"Repair the failing {scenario.name} tests with a minimal, evidence-backed code change."
    )


def evaluate(target: Path, output: Path, trace_path: Path | None = None) -> EvalResult:
    prepare_sample_repo(target)
    trace = trace_path or output.with_suffix(".trace.jsonl")
    state = run_agent(target, trace)
    registry = build_registry()
    report_path = target / "REPOAGENT_REPORT.md"
    failures: list[str] = []
    if len(registry.all()) < 50:
        failures.append("registry exposed fewer than 50 tools")
    if len(registry.namespaces()) < 4:
        failures.append("registry exposed fewer than 4 namespaces")
    if state.total_steps < 20:
        failures.append("session completed fewer than 20 tool calls")
    if "subagent.code_review" not in state.result_ids_by_tool:
        failures.append("subagent was not called")
    if "fs.read_many" not in state.result_ids_by_tool or "fs.tree" not in state.result_ids_by_tool:
        failures.append("structured composition chain was not observed")
    trace_events = _read_trace(trace)
    if not any(event.get("event") == "context_compacted" for event in trace_events):
        failures.append("context compaction did not occur")
    if not report_path.exists():
        failures.append("report was not written")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_render_eval_markdown(state, registry, failures, trace, report_path), encoding="utf-8")
    return EvalResult(
        passed=not failures,
        target=str(target),
        trace=str(trace),
        report=str(output),
        tool_count=len(registry.all()),
        namespace_count=len(registry.namespaces()),
        total_steps=state.total_steps,
        subagent_called="subagent.code_review" in state.result_ids_by_tool,
        composition_seen="fs.read_many" in state.result_ids_by_tool,
        context_compacted=any(event.get("event") == "context_compacted" for event in trace_events),
        failures=failures,
    )


def evaluate_repair(
    target: Path,
    output: Path,
    trace_path: Path | None = None,
    *,
    scenario_name: str = "slugify",
) -> RepairEvalResult:
    scenario = prepare_repair_repo(target, scenario_name)
    trace = trace_path or output.with_suffix(".trace.jsonl")
    state = run_repair_agent(target, trace, scenario_name=scenario.name)
    registry = build_registry()
    report_path = target / "REPAIR_REPORT.md"
    failures: list[str] = []
    tests_results = state.result_ids_by_tool.get("quality.run_tests", [])
    tests_before = _artifact_or_empty(state, tests_results[0]) if len(tests_results) >= 1 else {}
    tests_after = _artifact_or_empty(state, tests_results[-1]) if len(tests_results) >= 2 else {}
    rollback_results = state.result_ids_by_tool.get("patch.rollback_if_regressed", [])
    rollback = _artifact_or_empty(state, rollback_results[-1]) if rollback_results else {}
    tests_before_failed = tests_before.get("returncode") not in (0, None)
    tests_after_passed = tests_after.get("returncode") == 0
    patch_applied = "patch.replace_function_body" in state.result_ids_by_tool
    rollback_restored = bool(rollback.get("restored"))
    evidence_composed = "patch.summarize_change" in state.result_ids_by_tool
    if state.status != "complete":
        failures.append("repair session did not complete")
    if state.total_steps < 20:
        failures.append("repair session completed fewer than 20 tool calls")
    if not tests_before_failed:
        failures.append("repair benchmark did not establish failing tests before edit")
    if not tests_after_passed:
        failures.append("tests did not pass after repair")
    if not patch_applied:
        failures.append("patch tool was not applied")
    if "subagent.code_review" not in state.result_ids_by_tool:
        failures.append("subagent was not called during repair")
    if not evidence_composed:
        failures.append("patch/test evidence was not composed")
    for edit in scenario.repair_edits():
        repaired_text = (target / edit.target_file).read_text(encoding="utf-8")
        if edit.removed_marker in repaired_text:
            failures.append(f"broken implementation marker remained in {edit.target_file}")
    if rollback_restored:
        failures.append("rollback restored snapshot during expected-success repair")
    if not report_path.exists():
        failures.append("repair report was not written")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        _render_repair_eval_markdown(state, registry, failures, trace, report_path),
        encoding="utf-8",
    )
    return RepairEvalResult(
        passed=not failures,
        scenario=scenario.name,
        target=str(target),
        trace=str(trace),
        report=str(output),
        generated_repair_report=str(report_path),
        tool_count=len(registry.all()),
        namespace_count=len(registry.namespaces()),
        total_steps=state.total_steps,
        tests_before_failed=tests_before_failed,
        tests_after_passed=tests_after_passed,
        patch_applied=patch_applied,
        rollback_restored=rollback_restored,
        subagent_called="subagent.code_review" in state.result_ids_by_tool,
        evidence_composed=evidence_composed,
        failures=failures,
    )


def evaluate_repair_suite(
    target_root: Path,
    output: Path,
    trace_dir: Path,
    *,
    scenario_names: Iterable[str] | None = None,
) -> RepairSuiteResult:
    names = list(scenario_names or REPAIR_SCENARIOS)
    cases: list[RepairEvalResult] = []
    failures: list[str] = []
    trace_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        case_output = output.parent / f"repair-eval-{name}.md"
        case_trace = trace_dir / f"repair-eval-{name}.jsonl"
        result = evaluate_repair(
            target=target_root / name,
            output=case_output,
            trace_path=case_trace,
            scenario_name=name,
        )
        cases.append(result)
        if not result.passed:
            failures.extend(f"{name}: {failure}" for failure in result.failures)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_render_repair_suite_markdown(cases, failures), encoding="utf-8")
    return RepairSuiteResult(
        passed=not failures,
        report=str(output),
        case_count=len(cases),
        passed_cases=sum(1 for case in cases if case.passed),
        cases=cases,
        failures=failures,
    )


def _read_trace(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _artifact_or_empty(state: AgentState, result_id: str) -> dict[str, object]:
    return state.outputs_by_result_id.get(result_id, {})


def _render_eval_markdown(
    state: AgentState,
    registry,
    failures: list[str],
    trace: Path,
    report_path: Path,
) -> str:
    status = "PASS" if not failures else "FAIL"
    lines = [
        f"# RepoAgent Evaluation: {status}",
        "",
        f"- Runtime status: `{state.status}`",
        f"- Tool calls: `{state.total_steps}`",
        f"- Registered tools: `{len(registry.all())}`",
        f"- Namespaces: `{len(registry.namespaces())}` ({', '.join(sorted(registry.namespaces()))})",
        f"- Trace: `{trace}`",
        f"- Generated review: `{report_path}`",
        "",
        "## Requirement Checks",
        "",
        f"- 50+ tools across 4+ namespaces: `{len(registry.all()) >= 50 and len(registry.namespaces()) >= 4}`",
        f"- Subagent called: `{'subagent.code_review' in state.result_ids_by_tool}`",
        f"- Long-horizon 20+ calls: `{state.total_steps >= 20}`",
        f"- Tool composition observed: `{'fs.read_many' in state.result_ids_by_tool}`",
        "- Context compaction configured in runtime: `True`",
        "",
    ]
    if failures:
        lines.extend(["## Failures", ""])
        lines.extend(f"- {failure}" for failure in failures)
        lines.append("")
    return "\n".join(lines)


def _render_repair_eval_markdown(
    state: AgentState,
    registry,
    failures: list[str],
    trace: Path,
    report_path: Path,
) -> str:
    status = "PASS" if not failures else "FAIL"
    lines = [
        f"# RepoAgent Repair Evaluation: {status}",
        "",
        f"- Runtime status: `{state.status}`",
        f"- Tool calls: `{state.total_steps}`",
        f"- Registered tools: `{len(registry.all())}`",
        f"- Namespaces: `{len(registry.namespaces())}` ({', '.join(sorted(registry.namespaces()))})",
        f"- Trace: `{trace}`",
        f"- Generated repair report: `{report_path}`",
        "",
        "## Depth Checks",
        "",
        f"- Failing baseline established: `{_repair_tests_before_failed(state)}`",
        f"- Patch applied by tool: `{'patch.replace_function_body' in state.result_ids_by_tool}`",
        f"- Tests passing after patch: `{_repair_tests_after_passed(state)}`",
        f"- Subagent cross-check: `{'subagent.code_review' in state.result_ids_by_tool}`",
        f"- Evidence composition: `{'patch.summarize_change' in state.result_ids_by_tool}`",
        "",
    ]
    if failures:
        lines.extend(["## Failures", ""])
        lines.extend(f"- {failure}" for failure in failures)
        lines.append("")
    return "\n".join(lines)


def _render_repair_suite_markdown(cases: list[RepairEvalResult], failures: list[str]) -> str:
    status = "PASS" if not failures else "FAIL"
    lines = [
        f"# RepoAgent Repair Suite: {status}",
        "",
        f"- Cases: `{len(cases)}`",
        f"- Passed: `{sum(1 for case in cases if case.passed)}`",
        "",
        "| Scenario | Steps | Before Failed | After Passed | Patch | Rollback | Subagent |",
        "| --- | ---: | --- | --- | --- | --- | --- |",
    ]
    for case in cases:
        lines.append(
            "| "
            + " | ".join(
                [
                    case.scenario,
                    str(case.total_steps),
                    str(case.tests_before_failed),
                    str(case.tests_after_passed),
                    str(case.patch_applied),
                    str(case.rollback_restored),
                    str(case.subagent_called),
                ]
            )
            + " |"
        )
    if failures:
        lines.extend(["", "## Failures", ""])
        lines.extend(f"- {failure}" for failure in failures)
    return "\n".join(lines) + "\n"


def result_to_json(result: EvalResult) -> str:
    return json.dumps(asdict(result), indent=2, sort_keys=True)


def _repair_tests_before_failed(state: AgentState) -> bool:
    test_ids = state.result_ids_by_tool.get("quality.run_tests", [])
    if not test_ids:
        return False
    return _artifact_or_empty(state, test_ids[0]).get("returncode") not in (0, None)


def _repair_tests_after_passed(state: AgentState) -> bool:
    test_ids = state.result_ids_by_tool.get("quality.run_tests", [])
    if len(test_ids) < 2:
        return False
    return _artifact_or_empty(state, test_ids[-1]).get("returncode") == 0
