"""Model adapters that choose tools for the runtime."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from repoagent.schema import AgentState, ToolCall, ToolManifestEntry


class ModelAdapter(Protocol):
    def next_call(
        self,
        state: AgentState,
        manifest: list[ToolManifestEntry],
    ) -> ToolCall | None:
        """Return the next tool call, or None to finish."""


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
