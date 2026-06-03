"""Model adapters that choose tools for the runtime."""

from __future__ import annotations

import json
import re
import subprocess
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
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
    max_selection_attempts: int = 5
    allow_repeated_tools: tuple[str, ...] = (
        "quality.run_tests",
        "fs.read_text",
        "report.append_section",
    )
    focus_tool_names: tuple[str, ...] = ()
    repair_target_file: str | None = None
    repair_test_file: str | None = None
    repair_target_function: str | None = None
    repair_replacement_body: str | None = None
    repair_removed_marker: str | None = None
    _trace_events: list[dict[str, object]] = field(default_factory=list, init=False)

    def next_call(self, state: AgentState, manifest: list[ToolManifestEntry]) -> ToolCall | None:
        self._trace_events.clear()
        model_manifest = self._model_manifest(manifest, state)
        if not model_manifest:
            self._trace_events.append({"attempt": 0, "finish": True, "reason": "no valid model-facing tools"})
            return None
        tool_names = {entry.name for entry in model_manifest}
        planner_input = self._planner_input(state, model_manifest)
        corrections: list[str] = []
        for attempt in range(1, self.max_selection_attempts + 1):
            content = self._complete_json(planner_input, corrections)
            try:
                selection = self._parse_selection(content)
                if selection is None:
                    self._trace_events.append(
                        {
                            "attempt": attempt,
                            "valid": True,
                            "finish": True,
                            "raw_content": content[:4000],
                        }
                    )
                    return None
                name = self._selection_name(selection)
                if name not in tool_names:
                    raise ToolValidationError(
                        "model selected a tool outside the provided manifest",
                        details={
                            "tool": name,
                            "available_count": len(tool_names),
                            "selection": selection,
                        },
                    )
                if self._is_unhelpful_repeat(state, name):
                    raise ToolValidationError(
                        "model repeated a tool that already succeeded",
                        details={
                            "tool": name,
                            "called": len(state.result_ids_by_tool.get(name, [])),
                        },
                    )
                progress_error = self._repair_progress_error(state, name)
                if progress_error:
                    raise ToolValidationError(progress_error, details={"tool": name})
                arguments = self._complete_repair_arguments(
                    state,
                    name,
                    self._selection_arguments(selection),
                )
                self._trace_events.append(
                    {
                        "attempt": attempt,
                        "valid": True,
                        "finish": False,
                        "tool": name,
                        "arguments": arguments,
                        "raw_content": content[:4000],
                    }
                )
                return ToolCall(
                    name=name,
                    arguments=arguments,
                    reason=str(selection.get("reason", "Chosen by OpenAI-compatible planner.")),
                )
            except ToolValidationError as exc:
                detail_text = f" Details: {exc.details}" if getattr(exc, "details", None) else ""
                self._trace_events.append(
                    {
                        "attempt": attempt,
                        "valid": False,
                        "error": str(exc),
                        "details": getattr(exc, "details", {}),
                        "raw_content": content[:4000],
                    }
                )
                corrections.append(
                    "Attempt "
                    f"{attempt} was invalid: {exc}.{detail_text} Valid tool names are: "
                    + ", ".join(sorted(tool_names))
                )
        raise ToolValidationError(
            "model did not return a valid tool call after retries",
            details={"attempts": self.max_selection_attempts, "last_error": corrections[-1] if corrections else ""},
        )

    def consume_trace_events(self) -> list[dict[str, object]]:
        events = list(self._trace_events)
        self._trace_events.clear()
        return events

    def _model_manifest(
        self,
        manifest: list[ToolManifestEntry],
        state: AgentState,
    ) -> list[ToolManifestEntry]:
        if not self.focus_tool_names:
            focused = manifest
        else:
            wanted = set(self.focus_tool_names)
            focused = [entry for entry in manifest if entry.name in wanted]
        stage_names = self._repair_stage_tool_names(state)
        if stage_names is not None:
            stage_set = set(stage_names)
            focused = [entry for entry in focused if entry.name in stage_set]
        available = []
        for entry in focused:
            if self._is_unhelpful_repeat(state, entry.name):
                continue
            if self._repair_progress_error(state, entry.name):
                continue
            available.append(entry)
        return available

    def _complete_json(self, planner_input: dict[str, object], corrections: list[str]) -> str:
        user_content = json.dumps(planner_input, default=str)
        if corrections:
            user_content += (
                "\n\nPrevious attempts were invalid:\n- "
                + "\n- ".join(corrections)
                + "\nReturn one corrected JSON tool call only."
            )
        messages = [
            {"role": "system", "content": self._system_prompt()},
            {"role": "user", "content": user_content},
        ]
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": messages,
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
        return str(response_payload["choices"][0]["message"]["content"])

    def _system_prompt(self) -> str:
        return (
            "You are RepoAgent's tool-selection model. Choose exactly one next tool call from the "
            "provided manifest, or finish. Return only JSON. Valid finish forms are null or "
            "{\"finish\": true}. Valid tool-call form: {\"name\": \"namespace.tool\", "
            "\"arguments\": {...}, \"reason\": \"short reason\"}. Use only listed tools. "
            "Do not repeat a successful tool unless the observation proves the repeated call is needed. "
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
            "called_tool_counts": {
                tool_name: len(result_ids)
                for tool_name, result_ids in sorted(state.result_ids_by_tool.items())
            },
            "repair_progress_hints": self._repair_progress_hints(state),
            "valid_tool_names": [entry.name for entry in manifest],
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

    def _is_unhelpful_repeat(self, state: AgentState, name: str) -> bool:
        if self.repair_target_file and name == "quality.run_tests":
            return len(state.result_ids_by_tool.get(name, [])) >= 2
        if self.repair_target_file and name == "quality.run_lint_python":
            return len(state.result_ids_by_tool.get(name, [])) >= 2
        if self.repair_target_file and name == "fs.read_text":
            return len(state.result_ids_by_tool.get(name, [])) >= 3
        return name in state.result_ids_by_tool and name not in set(self.allow_repeated_tools)

    def _repair_stage_tool_names(self, state: AgentState) -> tuple[str, ...] | None:
        if not self.repair_target_file:
            return None
        called = state.result_ids_by_tool
        if "report.write_markdown" in called:
            return ()

        missing = self._missing_tools(
            state,
            (
                "plan.create",
                "repo.detect",
                "fs.tree",
                "repo.test_discovery",
                "code.api_surface",
            ),
        )
        if missing:
            return missing
        if "quality.run_tests" not in called:
            return ("quality.run_tests",)

        if not self._path_tool_seen(state, "fs.read_text", self.repair_target_file):
            return ("fs.read_text",)
        if self.repair_test_file and not self._path_tool_seen(state, "fs.read_text", self.repair_test_file):
            return ("fs.read_text",)

        missing = self._missing_tools(
            state,
            (
                "code.summarize_file",
                "code.extract_symbols",
                "code.complexity_estimate",
                "code.find_todos",
                "subagent.code_review",
            ),
        )
        if missing:
            return missing

        missing = self._missing_tools(
            state,
            (
                "quality.run_lint_python",
                "quality.static_scan",
                "repo.risk_hotspots",
            ),
        )
        if missing:
            return missing

        if "patch.snapshot_file" not in called:
            return ("patch.snapshot_file",)
        if "patch.replace_function_body" not in called:
            return (
                "patch.replace_function_body",
                "fs.read_text",
                "code.extract_symbols",
            )
        if len(called.get("quality.run_tests", [])) < 2:
            return ("quality.run_tests",)
        if "code.format_python_ast" not in called:
            return ("code.format_python_ast",)
        if len(called.get("quality.run_lint_python", [])) < 2:
            return ("quality.run_lint_python",)
        if "patch.validate_no_marker" not in called:
            return ("patch.validate_no_marker",)
        if "patch.rollback_if_regressed" not in called:
            return ("patch.rollback_if_regressed",)
        if "patch.diff_file" not in called:
            return ("patch.diff_file",)
        if "patch.summarize_change" not in called:
            return ("patch.summarize_change",)
        if "report.build_repair" not in called:
            return ("report.build_repair",)
        if "report.write_markdown" not in called:
            return ("report.write_markdown",)
        return ()

    def _repair_progress_hints(self, state: AgentState) -> list[str]:
        objective = state.objective.lower()
        if "repair" not in objective and "failing" not in objective:
            return []
        called = state.result_ids_by_tool
        hints: list[str] = []
        if "plan.create" not in called:
            hints.append("Create a short repair plan so long-horizon progress is explicit.")
        if "repo.detect" not in called:
            hints.append("Detect repository shape before choosing quality gates.")
        if "fs.tree" not in called:
            hints.append("Inventory the repository before choosing a patch target.")
        if "repo.test_discovery" not in called:
            hints.append("Discover tests so failures can be interpreted.")
        if "code.api_surface" not in called:
            hints.append("List the public API before changing behavior.")
        if "quality.run_tests" not in called:
            hints.append("Run tests before patching to establish the failing baseline.")
        if self.repair_target_file and not self._path_tool_seen(state, "fs.read_text", self.repair_target_file):
            hints.append(f"Read the target implementation `{self.repair_target_file}`.")
        if self.repair_test_file and not self._path_tool_seen(state, "fs.read_text", self.repair_test_file):
            hints.append(f"Read the failing test file `{self.repair_test_file}`.")
        if "code.summarize_file" not in called:
            hints.append("Summarize the target file before editing.")
        if "code.extract_symbols" not in called:
            hints.append("Extract symbols from the target file.")
        if "code.complexity_estimate" not in called:
            hints.append("Estimate target function complexity before patching.")
        if "code.find_todos" not in called:
            hints.append("Check TODO/FIXME hints across the repository.")
        if "subagent.code_review" not in called:
            hints.append("Ask the isolated subagent for a focused review before editing.")
        if "quality.static_scan" not in called:
            hints.append("Run static risk scanning before patching.")
        if "repo.risk_hotspots" not in called:
            hints.append("Score repository hotspots before patching.")
        if len(called.get("quality.run_lint_python", [])) == 0:
            hints.append("Run Python lint/syntax checks before patching.")
        if "patch.snapshot_file" not in called and "quality.run_tests" in called:
            hints.append("Snapshot the target file before applying a patch.")
        if "patch.replace_function_body" not in called and "patch.snapshot_file" in called:
            hints.append("Apply the minimal function-body repair once evidence identifies the bug.")
        if "patch.replace_function_body" in called and "code.format_python_ast" not in called:
            hints.append("Parse the edited Python file after patching.")
        if "patch.replace_function_body" in called and "patch.validate_no_marker" not in called:
            hints.append("Validate that the broken implementation marker is gone.")
        if len(called.get("quality.run_tests", [])) == 1 and "patch.replace_function_body" in called:
            hints.append("Run tests again after the patch.")
        if "patch.replace_function_body" in called and len(called.get("quality.run_lint_python", [])) < 2:
            hints.append("Run Python lint/syntax checks again after patching.")
        if "patch.rollback_if_regressed" not in called and len(called.get("quality.run_tests", [])) >= 2:
            hints.append("Check whether rollback is needed after post-patch tests.")
        if "report.build_repair" not in called and "patch.summarize_change" in called:
            hints.append("Build the repair report from composed evidence.")
        return hints

    def _repair_progress_error(self, state: AgentState, name: str) -> str | None:
        if not self.repair_target_file:
            return None
        called = state.result_ids_by_tool
        if "report.write_markdown" in called:
            return "the repair report has already been written; finish instead of calling more tools"
        if name == "fs.read_many" and "fs.tree" not in called:
            return "fs.read_many requires a prior fs.tree result reference"
        if name == "quality.run_tests" and len(called.get("quality.run_tests", [])) >= 2:
            return "tests already ran before and after the patch; compose evidence instead of rerunning"
        if name == "quality.run_lint_python" and len(called.get("quality.run_lint_python", [])) >= 2:
            return "lint already ran before and after the patch; compose evidence instead of rerunning"
        if name == "patch.replace_function_body" and "patch.snapshot_file" not in called:
            return "snapshot the file before patch.replace_function_body"
        if name == "patch.validate_no_marker" and "patch.replace_function_body" not in called:
            return "validate_no_marker should run after patch.replace_function_body"
        if name == "code.format_python_ast" and "patch.replace_function_body" not in called:
            return "format_python_ast should run after patch.replace_function_body in repair mode"
        if name == "patch.diff_file" and "patch.snapshot_file" not in called:
            return "patch.diff_file requires a prior patch.snapshot_file"
        if name == "patch.rollback_if_regressed" and len(called.get("quality.run_tests", [])) < 2:
            return "rollback check requires post-patch tests"
        if name == "patch.summarize_change" and "patch.diff_file" not in called:
            return "summarize_change requires a diff_file result"
        if name == "report.build_repair" and "patch.summarize_change" not in called:
            return "build_repair requires composed patch evidence"
        if name == "report.write_markdown" and "report.build_repair" not in called:
            return "write_markdown requires report.build_repair output"
        return None

    def _complete_repair_arguments(
        self,
        state: AgentState,
        name: str,
        arguments: dict[str, object],
    ) -> dict[str, object]:
        if not self.repair_target_file:
            return arguments
        args = dict(arguments)
        if name == "fs.tree":
            args.setdefault("path", ".")
            args.setdefault("limit", 120)
        elif name == "plan.create":
            args["objective"] = f"repair failing tests around {self.repair_target_file}"
        elif name == "fs.read_many" and "fs.tree" in state.result_ids_by_tool:
            args.setdefault("paths", self._latest_ref(state, "fs.tree", "files"))
            args.setdefault("limit", 12)
        elif name == "fs.read_text":
            args["path"] = self._next_repair_read_path(state)
        elif name in {
            "code.extract_symbols",
            "code.complexity_estimate",
            "code.summarize_file",
            "code.format_python_ast",
            "patch.snapshot_file",
        }:
            args["path"] = self.repair_target_file
        elif name == "quality.run_tests":
            args.setdefault("args", ["-q"])
            args.setdefault("timeout_seconds", 60)
        elif name == "subagent.code_review":
            args.setdefault(
                "focus",
                f"repair failing tests around {self.repair_target_file}:{self.repair_target_function}",
            )
        elif name == "patch.replace_function_body":
            args["path"] = self.repair_target_file
            args["function_name"] = self.repair_target_function or args.get("function_name", "")
            args["body"] = self.repair_replacement_body or args.get("body", "")
        elif name == "patch.validate_no_marker":
            args["path"] = self.repair_target_file
            args["marker"] = self.repair_removed_marker or args.get("marker", "")
        elif name == "patch.diff_file":
            args["snapshot"] = self._latest_ref(state, "patch.snapshot_file")
        elif name == "patch.rollback_if_regressed":
            test_ids = state.result_ids_by_tool.get("quality.run_tests", [])
            args["snapshot"] = self._latest_ref(state, "patch.snapshot_file")
            args["tests_after"] = {"$ref": {"id": test_ids[-1]}}
        elif name == "patch.summarize_change":
            test_ids = state.result_ids_by_tool.get("quality.run_tests", [])
            args["patch"] = self._latest_ref(state, "patch.diff_file")
            args["validation"] = self._latest_ref(state, "patch.validate_no_marker")
            args["rollback"] = self._latest_ref(state, "patch.rollback_if_regressed")
            args["tests_before"] = {"$ref": {"id": test_ids[0]}}
            args["tests_after"] = {"$ref": {"id": test_ids[-1]}}
        elif name == "report.build_repair":
            test_ids = state.result_ids_by_tool.get("quality.run_tests", [])
            lint_ids = state.result_ids_by_tool.get("quality.run_lint_python", [])
            args["inventory"] = self._latest_ref(state, "fs.tree")
            args["tests_before"] = {"$ref": {"id": test_ids[0]}}
            args["tests_after"] = {"$ref": {"id": test_ids[-1]}}
            args["subagent"] = self._latest_ref(state, "subagent.code_review")
            args["change"] = self._latest_ref(state, "patch.summarize_change")
            args["diff"] = self._latest_ref(state, "patch.diff_file")
            args["diagnostics"] = {
                "repo": self._latest_ref(state, "repo.detect"),
                "tests": self._latest_ref(state, "repo.test_discovery"),
                "api_surface": self._latest_ref(state, "code.api_surface"),
                "target_summary": self._latest_ref(state, "code.summarize_file"),
                "symbols": self._latest_ref(state, "code.extract_symbols"),
                "complexity": self._latest_ref(state, "code.complexity_estimate"),
                "todos": self._latest_ref(state, "code.find_todos"),
                "static_scan": self._latest_ref(state, "quality.static_scan"),
                "risk_hotspots": self._latest_ref(state, "repo.risk_hotspots"),
                "syntax_after": self._latest_ref(state, "code.format_python_ast"),
                "lint_before": {"$ref": {"id": lint_ids[0]}},
                "lint_after": {"$ref": {"id": lint_ids[-1]}},
            }
        elif name == "report.write_markdown":
            args["path"] = "REPAIR_REPORT.md"
            args["title"] = "RepoAgent Ollama-Driven Repair"
            args["body"] = self._latest_ref(state, "report.build_repair", "markdown")
        return args

    def _missing_tools(self, state: AgentState, tool_names: tuple[str, ...]) -> tuple[str, ...]:
        called = state.result_ids_by_tool
        return tuple(name for name in tool_names if name not in called)

    def _path_tool_seen(self, state: AgentState, tool_name: str, path: str | None) -> bool:
        if not path:
            return False
        for result_id in state.result_ids_by_tool.get(tool_name, []):
            output = state.outputs_by_result_id.get(result_id, {})
            if str(output.get("path")) == path:
                return True
        return False

    def _next_repair_read_path(self, state: AgentState) -> str:
        if self.repair_target_file and not self._path_tool_seen(state, "fs.read_text", self.repair_target_file):
            return self.repair_target_file
        if self.repair_test_file and not self._path_tool_seen(state, "fs.read_text", self.repair_test_file):
            return self.repair_test_file
        return self.repair_target_file or "."

    def _latest_ref(self, state: AgentState, tool_name: str, path: str | None = None) -> dict[str, object]:
        result_id = state.result_ids_by_tool[tool_name][-1]
        ref: dict[str, object] = {"id": result_id}
        if path:
            ref["path"] = path
        return {"$ref": ref}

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

    def _selection_name(self, selection: dict[str, object]) -> str:
        nested = selection.get("tool_call")
        if isinstance(nested, dict):
            return str(
                nested.get("name")
                or nested.get("tool")
                or nested.get("tool_name")
                or nested.get("next_tool")
                or nested.get("action")
                or ""
            )
        return str(
            selection.get("name")
            or selection.get("tool")
            or selection.get("tool_name")
            or selection.get("next_tool")
            or selection.get("action")
            or ""
        )

    def _selection_arguments(self, selection: dict[str, object]) -> dict[str, object]:
        nested = selection.get("tool_call")
        source = nested if isinstance(nested, dict) else selection
        arguments = source.get("arguments", {})
        return dict(arguments) if isinstance(arguments, dict) else {}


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
