"""Evaluation harness for RepoAgent."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

from repoagent.models import DeterministicRepoPlanner, RepoRepairPlanner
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
    subagent_called: bool
    evidence_composed: bool
    failures: list[str]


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


def prepare_repair_repo(target: Path) -> None:
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    (target / "README.md").write_text(
        "# Broken Slug Repo\n\nA benchmark fixture for autonomous repair.\n",
        encoding="utf-8",
    )
    (target / "pyproject.toml").write_text(
        "[project]\nname = \"broken-slug\"\nversion = \"0.1.0\"\n",
        encoding="utf-8",
    )
    (target / ".gitignore").write_text("__pycache__/\n.pytest_cache/\n", encoding="utf-8")
    (target / "slugify.py").write_text(
        "\n".join(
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
        encoding="utf-8",
    )
    (target / "test_slugify.py").write_text(
        "\n".join(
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
        encoding="utf-8",
    )


def run_agent(target: Path, trace_path: Path, *, report_name: str = "REPOAGENT_REPORT.md") -> AgentState:
    if trace_path.exists():
        trace_path.unlink()
    registry = build_registry()
    runtime = AgentRuntime(
        root=target,
        registry=registry,
        model=DeterministicRepoPlanner(report_path=report_name),
        config=AgentConfig(max_steps=32, compact_after=8, candidate_tool_count=80),
        tracer=JsonlTracer(trace_path),
    )
    return runtime.run("Review this repository and produce a risk triage report.")


def run_repair_agent(target: Path, trace_path: Path, *, report_name: str = "REPAIR_REPORT.md") -> AgentState:
    if trace_path.exists():
        trace_path.unlink()
    registry = build_registry()
    runtime = AgentRuntime(
        root=target,
        registry=registry,
        model=RepoRepairPlanner(report_path=report_name),
        config=AgentConfig(max_steps=34, compact_after=8, candidate_tool_count=90),
        tracer=JsonlTracer(trace_path),
    )
    return runtime.run(
        "Repair the failing slug normalization tests with a minimal, evidence-backed code change."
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


def evaluate_repair(target: Path, output: Path, trace_path: Path | None = None) -> RepairEvalResult:
    prepare_repair_repo(target)
    trace = trace_path or output.with_suffix(".trace.jsonl")
    state = run_repair_agent(target, trace)
    registry = build_registry()
    report_path = target / "REPAIR_REPORT.md"
    failures: list[str] = []
    tests_results = state.result_ids_by_tool.get("quality.run_tests", [])
    tests_before = _artifact_or_empty(state, tests_results[0]) if len(tests_results) >= 1 else {}
    tests_after = _artifact_or_empty(state, tests_results[-1]) if len(tests_results) >= 2 else {}
    tests_before_failed = tests_before.get("returncode") not in (0, None)
    tests_after_passed = tests_after.get("returncode") == 0
    patch_applied = "patch.replace_function_body" in state.result_ids_by_tool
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
    if "return value.strip(\"-\")" not in (target / "slugify.py").read_text(encoding="utf-8"):
        failures.append("expected repaired slug implementation was not present")
    if not report_path.exists():
        failures.append("repair report was not written")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        _render_repair_eval_markdown(state, registry, failures, trace, report_path),
        encoding="utf-8",
    )
    return RepairEvalResult(
        passed=not failures,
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
        subagent_called="subagent.code_review" in state.result_ids_by_tool,
        evidence_composed=evidence_composed,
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
        f"- Context compaction configured in runtime: `True`",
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
