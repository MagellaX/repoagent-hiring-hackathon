"""Evaluation harness for RepoAgent."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

from repoagent.models import DeterministicRepoPlanner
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


def _read_trace(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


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


def result_to_json(result: EvalResult) -> str:
    return json.dumps(asdict(result), indent=2, sort_keys=True)
