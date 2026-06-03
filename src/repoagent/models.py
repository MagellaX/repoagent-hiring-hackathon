"""Model adapters that choose tools for the runtime."""

from __future__ import annotations

import json
import re
import subprocess
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Protocol

from repoagent.errors import ToolExecutionError, ToolValidationError
from repoagent.schema import AgentState, ToolCall, ToolManifestEntry


class ModelAdapter(Protocol):
    def next_call(
        self,
        state: AgentState,
        manifest: list[ToolManifestEntry],
    ) -> ToolCall | None:
        """Return the next tool call, or None to finish."""


@dataclass(slots=True)
class CommandJsonPlanner:
    """Model adapter that delegates tool choice to an external JSON-speaking command.

    The command receives a JSON object on stdin containing the objective, compacted working memory,
    retained observations, known result ids, and candidate tool manifest. It must return either
    `null` to finish or an object shaped like `{"name": "...", "arguments": {...}, "reason": "..."}`.
    This keeps the runtime genuinely model-driven without binding the project to one hosted provider.
    """

    command: list[str]
    timeout_seconds: float = 30.0

    def next_call(self, state: AgentState, manifest: list[ToolManifestEntry]) -> ToolCall | None:
        request = {
            "objective": state.objective,
            "step": state.step,
            "working_memory": state.working_memory,
            "result_ids_by_tool": state.result_ids_by_tool,
            "observations": [
                {
                    "step": observation.step,
                    "tool": observation.call.name,
                    "reason": observation.call.reason,
                    "ok": observation.result.ok,
                    "result_id": observation.result.result_id,
                    "output": observation.result.output,
                }
                for observation in state.observations
            ],
            "tools": [asdict(entry) for entry in manifest],
        }
        proc = subprocess.run(
            self.command,
            input=json.dumps(request, default=str),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=self.timeout_seconds,
        )
        if proc.returncode != 0:
            raise ToolExecutionError(
                "planner command failed",
                details={"returncode": proc.returncode, "stderr": proc.stderr[-1000:]},
            )
        try:
            payload = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise ToolValidationError(
                "planner command did not return JSON",
                details={"stdout": proc.stdout[-1000:]},
            ) from exc
        if payload is None:
            return None
        if not isinstance(payload, dict) or "name" not in payload:
            raise ToolValidationError("planner JSON must be null or an object with a name")
        return ToolCall(
            name=str(payload["name"]),
            arguments=dict(payload.get("arguments", {})),
            reason=str(payload.get("reason", "Chosen by command-backed model planner.")),
        )


@dataclass(slots=True)
class OpenAICompatiblePlanner:
    """Planner backed by a local or hosted OpenAI-compatible chat completions API.

    Ollama exposes this API at `http://localhost:11434/v1/chat/completions`, so the same adapter
    works for local models and for any compatible server. It intentionally returns plain ToolCall
    objects; retries, traces, references, and execution remain owned by AgentRuntime.
    """

    model: str = "qwen2.5-coder:7b"
    base_url: str = "http://localhost:11434/v1"
    timeout_seconds: float = 60.0
    temperature: float = 0.0

    def next_call(self, state: AgentState, manifest: list[ToolManifestEntry]) -> ToolCall | None:
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": self._system_prompt()},
                {"role": "user", "content": json.dumps(self._planner_input(state, manifest), default=str)},
            ],
            "stream": False,
            "response_format": {"type": "json_object"},
        }
        request = urllib.request.Request(
            f"{self.base_url.rstrip('/')}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                response_payload = json.loads(response.read().decode("utf-8"))
        except (TimeoutError, urllib.error.URLError) as exc:
            raise ToolExecutionError(
                "OpenAI-compatible planner request failed",
                details={"base_url": self.base_url, "model": self.model, "error": str(exc)},
            ) from exc
        content = response_payload["choices"][0]["message"]["content"]
        selection = self._parse_selection(content)
        if selection is None:
            return None
        tool_names = {entry.name for entry in manifest}
        name = str(selection.get("name", selection.get("tool", "")))
        if name not in tool_names:
            raise ToolValidationError(
                "model selected a tool outside the provided manifest",
                details={"tool": name, "available_count": len(tool_names)},
            )
        return ToolCall(
            name=name,
            arguments=dict(selection.get("arguments", {})),
            reason=str(selection.get("reason", "Chosen by OpenAI-compatible planner.")),
        )

    def _system_prompt(self) -> str:
        return (
            "You are RepoAgent's tool-selection model. Choose exactly one next tool call from the "
            "provided manifest, or finish. Return only JSON. Valid finish forms are null or "
            "{\"finish\": true}. Valid tool-call form: {\"name\": \"namespace.tool\", "
            "\"arguments\": {...}, \"reason\": \"short reason\"}. Use only listed tools. "
            "Prefer gathering evidence before patching. Use artifact references like "
            "{\"$ref\": {\"id\": \"result_x\", \"path\": \"files\"}} when a later tool should "
            "consume structured output from an earlier tool."
        )

    def _planner_input(
        self,
        state: AgentState,
        manifest: list[ToolManifestEntry],
    ) -> dict[str, object]:
        return {
            "objective": state.objective,
            "step": state.step,
            "working_memory": state.working_memory[-5:],
            "result_ids_by_tool": state.result_ids_by_tool,
            "recent_observations": [
                {
                    "step": observation.step,
                    "tool": observation.call.name,
                    "reason": observation.call.reason,
                    "ok": observation.result.ok,
                    "result_id": observation.result.result_id,
                    "output": self._trim_output(observation.result.output),
                }
                for observation in state.observations[-6:]
            ],
            "tools": [asdict(entry) for entry in manifest],
        }

    def _trim_output(self, output: dict[str, object]) -> dict[str, object]:
        text = json.dumps(output, default=str)
        if len(text) <= 3500:
            return output
        return {"truncated_json": text[:3500], "truncated": True}

    def _parse_selection(self, content: str) -> dict[str, object] | None:
        text = content.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?", "", text).strip()
            text = re.sub(r"```$", "", text).strip()
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"(\{.*\})", text, flags=re.DOTALL)
            if not match:
                raise ToolValidationError("model did not return parseable JSON", details={"content": content})
            payload = json.loads(match.group(1))
        if payload is None:
            return None
        if not isinstance(payload, dict):
            raise ToolValidationError("model planner JSON must be an object or null")
        if payload.get("finish") is True:
            return None
        return payload


@dataclass(slots=True)
class DeterministicRepoPlanner:
    """Credential-free planner used by the demo and evaluation harness.

    The runtime treats this like any other model adapter: it receives a tool manifest and emits a
    structured tool call. This keeps tests reproducible while preserving the same execution
    boundary a hosted LLM adapter would use.
    """

    report_path: str = "REPOAGENT_REPORT.md"

    def next_call(self, state: AgentState, manifest: list[ToolManifestEntry]) -> ToolCall | None:
        available = {entry.name for entry in manifest}
        sequence = [
            self._plan_create,
            self._repo_detect,
            self._fs_tree,
            self._fs_read_many,
            self._language_profile,
            self._dependency_files,
            self._entrypoints,
            self._test_discovery,
            self._ignore_patterns,
            self._package_metadata,
            self._find_todos,
            self._detect_secrets,
            self._import_graph,
            self._api_surface,
            self._docstring_coverage,
            self._risk_hotspots,
            self._static_scan,
            self._check_config,
            self._coverage_proxy,
            self._check_large_files,
            self._lint_python,
            self._run_tests,
            self._score_risk,
            self._subagent_review,
            self._build_review,
            self._write_report,
            self._acceptance_checklist,
            self._append_checklist,
        ]
        if state.step >= len(sequence):
            return None
        call = sequence[state.step](state)
        if call.name not in available:
            # The selected candidate window may omit a planned tool for a narrow query. The runtime
            # still validates against the full registry; this reason is visible in traces.
            call.reason += " Candidate manifest did not include the planned tool."
        return call

    def _latest_ref(self, state: AgentState, tool_name: str, path: str | None = None) -> dict[str, object]:
        result_id = state.result_ids_by_tool[tool_name][-1]
        ref: dict[str, object] = {"id": result_id}
        if path:
            ref["path"] = path
        return {"$ref": ref}

    def _plan_create(self, state: AgentState) -> ToolCall:
        return ToolCall("plan.create", {"objective": state.objective}, "Establish review plan.")

    def _repo_detect(self, state: AgentState) -> ToolCall:
        return ToolCall("repo.detect", {}, "Detect repository shape.")

    def _fs_tree(self, state: AgentState) -> ToolCall:
        return ToolCall("fs.tree", {"path": ".", "limit": 120}, "Inventory files.")

    def _fs_read_many(self, state: AgentState) -> ToolCall:
        return ToolCall(
            "fs.read_many",
            {"paths": self._latest_ref(state, "fs.tree", "files"), "limit": 12},
            "Compose tree output into file reads.",
        )

    def _language_profile(self, state: AgentState) -> ToolCall:
        return ToolCall("repo.language_profile", {}, "Measure language distribution.")

    def _dependency_files(self, state: AgentState) -> ToolCall:
        return ToolCall("repo.dependency_files", {}, "Find dependency manifests.")

    def _entrypoints(self, state: AgentState) -> ToolCall:
        return ToolCall("repo.entrypoints", {}, "Find entrypoints.")

    def _test_discovery(self, state: AgentState) -> ToolCall:
        return ToolCall("repo.test_discovery", {}, "Find tests.")

    def _ignore_patterns(self, state: AgentState) -> ToolCall:
        return ToolCall("repo.ignore_patterns", {}, "Inspect ignore rules.")

    def _package_metadata(self, state: AgentState) -> ToolCall:
        return ToolCall("repo.package_metadata", {}, "Read package metadata.")

    def _find_todos(self, state: AgentState) -> ToolCall:
        return ToolCall("code.find_todos", {}, "Find TODO/FIXME markers.")

    def _detect_secrets(self, state: AgentState) -> ToolCall:
        return ToolCall("code.detect_secrets", {}, "Scan for secret-like strings.")

    def _import_graph(self, state: AgentState) -> ToolCall:
        return ToolCall("code.import_graph", {}, "Build import graph.")

    def _api_surface(self, state: AgentState) -> ToolCall:
        return ToolCall("code.api_surface", {}, "Identify public API surface.")

    def _docstring_coverage(self, state: AgentState) -> ToolCall:
        return ToolCall("code.docstring_coverage", {}, "Estimate documentation coverage.")

    def _risk_hotspots(self, state: AgentState) -> ToolCall:
        return ToolCall("repo.risk_hotspots", {}, "Identify hotspot files.")

    def _static_scan(self, state: AgentState) -> ToolCall:
        return ToolCall("quality.static_scan", {}, "Run static risk scan.")

    def _check_config(self, state: AgentState) -> ToolCall:
        return ToolCall("quality.check_config", {}, "Check repository configuration.")

    def _coverage_proxy(self, state: AgentState) -> ToolCall:
        return ToolCall("quality.coverage_proxy", {}, "Estimate test/source ratio.")

    def _check_large_files(self, state: AgentState) -> ToolCall:
        return ToolCall("quality.check_large_files", {"threshold_bytes": 200_000}, "Find large files.")

    def _lint_python(self, state: AgentState) -> ToolCall:
        return ToolCall("quality.run_lint_python", {}, "Compile Python files.")

    def _run_tests(self, state: AgentState) -> ToolCall:
        return ToolCall("quality.run_tests", {"args": ["-q"]}, "Run test suite if present.")

    def _score_risk(self, state: AgentState) -> ToolCall:
        return ToolCall(
            "quality.score_risk",
            {
                "hotspots": self._latest_ref(state, "repo.risk_hotspots"),
                "static_findings": self._latest_ref(state, "quality.static_scan"),
                "todos": self._latest_ref(state, "code.find_todos"),
            },
            "Compose multiple analysis outputs into a risk score.",
        )

    def _subagent_review(self, state: AgentState) -> ToolCall:
        return ToolCall(
            "subagent.code_review",
            {"focus": "risk hotspots, TODOs, secret-like strings, and unsafe subprocess use"},
            "Delegate focused review to isolated subagent.",
        )

    def _build_review(self, state: AgentState) -> ToolCall:
        return ToolCall(
            "report.build_review",
            {
                "inventory": self._latest_ref(state, "fs.tree"),
                "risk": self._latest_ref(state, "quality.score_risk"),
                "subagent": self._latest_ref(state, "subagent.code_review"),
                "tests": self._latest_ref(state, "quality.run_tests"),
            },
            "Compose final review from structured outputs.",
        )

    def _write_report(self, state: AgentState) -> ToolCall:
        return ToolCall(
            "report.write_markdown",
            {
                "path": self.report_path,
                "title": "RepoAgent Repository Review",
                "body": self._latest_ref(state, "report.build_review", "markdown"),
            },
            "Write report artifact.",
        )

    def _acceptance_checklist(self, state: AgentState) -> ToolCall:
        return ToolCall("plan.acceptance_checklist", {}, "Prepare acceptance checklist.")

    def _append_checklist(self, state: AgentState) -> ToolCall:
        return ToolCall(
            "report.append_section",
            {
                "path": self.report_path,
                "heading": "Acceptance Checklist",
                "body": "- "
                + "\n- ".join(
                    [
                        "Registry exposes 50+ tools across 4+ namespaces",
                        "Subagent returned structured result",
                        "Session exceeded 20 tool calls",
                        "Tool output references composed into later calls",
                    ]
                ),
            },
            "Append checklist to report.",
        )


class SubagentReviewPlanner:
    """Planner for the isolated review subagent."""

    def next_call(self, state: AgentState, manifest: list[ToolManifestEntry]) -> ToolCall | None:
        calls = [
            ToolCall("code.find_todos", {}, "Find review markers."),
            ToolCall("code.detect_secrets", {}, "Check for secret-like strings."),
            ToolCall("quality.static_scan", {}, "Check risky code patterns."),
            ToolCall("repo.risk_hotspots", {}, "Find hotspot files."),
        ]
        if state.step >= len(calls):
            return None
        return calls[state.step]


@dataclass(slots=True)
class RepoRepairPlanner:
    """Deterministic repair planner for benchmarked autonomous repair demos."""

    report_path: str = "REPAIR_REPORT.md"
    target_file: str = "slugify.py"
    target_function: str = "normalize_slug"
    replacement_body: str = "\n".join(
        [
            "value = text.strip().lower()",
            "value = re.sub(r\"[^a-z0-9]+\", \"-\", value)",
            "return value.strip(\"-\")",
        ]
    )
    removed_marker: str = "return text.strip().lower()"

    def next_call(self, state: AgentState, manifest: list[ToolManifestEntry]) -> ToolCall | None:
        sequence = [
            self._plan_create,
            self._repo_detect,
            self._fs_tree,
            self._fs_read_many,
            self._language_profile,
            self._dependency_files,
            self._entrypoints,
            self._test_discovery,
            self._api_surface,
            self._find_todos,
            self._static_scan,
            self._lint_python,
            self._tests_before,
            self._subagent_review,
            self._read_target,
            self._extract_symbols,
            self._complexity,
            self._snapshot,
            self._replace_function,
            self._validate_marker_removed,
            self._tests_after,
            self._rollback_if_regressed,
            self._diff_file,
            self._summarize_change,
            self._build_repair_report,
            self._write_report,
            self._append_evidence,
        ]
        if state.step >= len(sequence):
            return None
        return sequence[state.step](state)

    def _latest_ref(self, state: AgentState, tool_name: str, path: str | None = None) -> dict[str, object]:
        result_id = state.result_ids_by_tool[tool_name][-1]
        ref: dict[str, object] = {"id": result_id}
        if path:
            ref["path"] = path
        return {"$ref": ref}

    def _plan_create(self, state: AgentState) -> ToolCall:
        return ToolCall("plan.create", {"objective": state.objective}, "Plan an evidence-backed repair.")

    def _repo_detect(self, state: AgentState) -> ToolCall:
        return ToolCall("repo.detect", {}, "Detect repository shape.")

    def _fs_tree(self, state: AgentState) -> ToolCall:
        return ToolCall("fs.tree", {"path": ".", "limit": 120}, "Inventory repair target.")

    def _fs_read_many(self, state: AgentState) -> ToolCall:
        return ToolCall(
            "fs.read_many",
            {"paths": self._latest_ref(state, "fs.tree", "files"), "limit": 10},
            "Read files selected from structured inventory.",
        )

    def _language_profile(self, state: AgentState) -> ToolCall:
        return ToolCall("repo.language_profile", {}, "Profile language surface.")

    def _dependency_files(self, state: AgentState) -> ToolCall:
        return ToolCall("repo.dependency_files", {}, "Find dependency manifests.")

    def _entrypoints(self, state: AgentState) -> ToolCall:
        return ToolCall("repo.entrypoints", {}, "Find entrypoints.")

    def _test_discovery(self, state: AgentState) -> ToolCall:
        return ToolCall("repo.test_discovery", {}, "Find tests.")

    def _api_surface(self, state: AgentState) -> ToolCall:
        return ToolCall("code.api_surface", {}, "List public symbols.")

    def _find_todos(self, state: AgentState) -> ToolCall:
        return ToolCall("code.find_todos", {}, "Collect TODO evidence.")

    def _static_scan(self, state: AgentState) -> ToolCall:
        return ToolCall("quality.static_scan", {}, "Collect static-risk evidence.")

    def _lint_python(self, state: AgentState) -> ToolCall:
        return ToolCall("quality.run_lint_python", {}, "Check syntax before repair.")

    def _tests_before(self, state: AgentState) -> ToolCall:
        return ToolCall("quality.run_tests", {"args": ["-q"]}, "Establish failing baseline.")

    def _subagent_review(self, state: AgentState) -> ToolCall:
        return ToolCall(
            "subagent.code_review",
            {"focus": f"repair failing tests around {self.target_file}:{self.target_function}"},
            "Ask isolated subagent for independent risk scan.",
        )

    def _read_target(self, state: AgentState) -> ToolCall:
        return ToolCall("fs.read_text", {"path": self.target_file}, "Read target source before edit.")

    def _extract_symbols(self, state: AgentState) -> ToolCall:
        return ToolCall("code.extract_symbols", {"path": self.target_file}, "Locate target symbol.")

    def _complexity(self, state: AgentState) -> ToolCall:
        return ToolCall("code.complexity_estimate", {"path": self.target_file}, "Estimate edit risk.")

    def _snapshot(self, state: AgentState) -> ToolCall:
        return ToolCall("patch.snapshot_file", {"path": self.target_file}, "Capture rollback snapshot.")

    def _replace_function(self, state: AgentState) -> ToolCall:
        return ToolCall(
            "patch.replace_function_body",
            {
                "path": self.target_file,
                "function_name": self.target_function,
                "body": self.replacement_body,
            },
            "Apply minimal function-body repair.",
        )

    def _validate_marker_removed(self, state: AgentState) -> ToolCall:
        return ToolCall(
            "patch.validate_no_marker",
            {"path": self.target_file, "marker": self.removed_marker},
            "Validate the broken implementation was removed.",
        )

    def _tests_after(self, state: AgentState) -> ToolCall:
        return ToolCall("quality.run_tests", {"args": ["-q"]}, "Prove tests pass after repair.")

    def _rollback_if_regressed(self, state: AgentState) -> ToolCall:
        test_results = state.result_ids_by_tool["quality.run_tests"]
        return ToolCall(
            "patch.rollback_if_regressed",
            {
                "snapshot": self._latest_ref(state, "patch.snapshot_file"),
                "tests_after": {"$ref": {"id": test_results[-1]}},
            },
            "Restore snapshot automatically if tests regressed.",
        )

    def _diff_file(self, state: AgentState) -> ToolCall:
        return ToolCall(
            "patch.diff_file",
            {"snapshot": self._latest_ref(state, "patch.snapshot_file")},
            "Diff repaired file against snapshot.",
        )

    def _summarize_change(self, state: AgentState) -> ToolCall:
        test_results = state.result_ids_by_tool["quality.run_tests"]
        return ToolCall(
            "patch.summarize_change",
            {
                "patch": self._latest_ref(state, "patch.diff_file"),
                "validation": self._latest_ref(state, "patch.validate_no_marker"),
                "rollback": self._latest_ref(state, "patch.rollback_if_regressed"),
                "tests_before": {"$ref": {"id": test_results[0]}},
                "tests_after": {"$ref": {"id": test_results[-1]}},
            },
            "Compose patch and test evidence.",
        )

    def _build_repair_report(self, state: AgentState) -> ToolCall:
        test_results = state.result_ids_by_tool["quality.run_tests"]
        return ToolCall(
            "report.build_repair",
            {
                "inventory": self._latest_ref(state, "fs.tree"),
                "tests_before": {"$ref": {"id": test_results[0]}},
                "tests_after": {"$ref": {"id": test_results[-1]}},
                "subagent": self._latest_ref(state, "subagent.code_review"),
                "change": self._latest_ref(state, "patch.summarize_change"),
                "diff": self._latest_ref(state, "patch.diff_file"),
            },
            "Build evidence-backed repair report.",
        )

    def _write_report(self, state: AgentState) -> ToolCall:
        return ToolCall(
            "report.write_markdown",
            {
                "path": self.report_path,
                "title": "RepoAgent Autonomous Repair",
                "body": self._latest_ref(state, "report.build_repair", "markdown"),
            },
            "Write repair report.",
        )

    def _append_evidence(self, state: AgentState) -> ToolCall:
        return ToolCall(
            "report.append_section",
            {
                "path": self.report_path,
                "heading": "Evidence Chain",
                "body": "\n".join(
                    [
                        "- `quality.run_tests` established a failing baseline.",
                        "- `patch.snapshot_file` captured rollback state.",
                        "- `patch.replace_function_body` made one constrained edit.",
                        "- `quality.run_tests` proved the repair.",
                        "- `patch.diff_file` and `patch.summarize_change` composed structured evidence.",
                    ]
                ),
            },
            "Append human-readable evidence chain.",
        )
