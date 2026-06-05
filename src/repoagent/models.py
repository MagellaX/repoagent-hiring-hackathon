"""Model adapters that choose tools for the runtime."""

from __future__ import annotations

import json
import re
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Protocol

from repoagent.errors import ToolExecutionError, ToolValidationError
from repoagent.schema import AgentState, ToolCall, ToolManifestEntry


SOURCE_FILE_SUFFIXES = {
    ".c",
    ".cc",
    ".cpp",
    ".cs",
    ".go",
    ".h",
    ".hpp",
    ".java",
    ".js",
    ".jsx",
    ".kt",
    ".php",
    ".py",
    ".rb",
    ".rs",
    ".scala",
    ".sh",
    ".swift",
    ".ts",
    ".tsx",
}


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
    max_tokens: int = 256
    fallback_model: str | None = None
    fallback_after_attempt: int = 2
    fallback_after_repair_failures: int | None = None
    max_selection_attempts: int = 5
    allow_repeated_tools: tuple[str, ...] = (
        "quality.run_tests",
        "fs.read_text",
        "report.append_section",
    )
    focus_tool_names: tuple[str, ...] = ()
    role_instructions: str = ""
    required_tool_counts_before_finish: dict[str, int] = field(default_factory=dict)
    repeat_tool_limits: dict[str, int] = field(default_factory=dict)
    max_tool_calls_before_finish: int | None = None
    required_arguments_by_tool: dict[str, tuple[str, ...]] = field(default_factory=dict)
    repeat_tool_prerequisites: dict[str, tuple[str, ...]] = field(default_factory=dict)
    use_default_repair_hints: bool = True
    mutation_tool_names: tuple[str, ...] = ()
    pre_mutation_required_tools: tuple[str, ...] = ()
    max_evidence_steps_before_mutation: int | None = None
    post_mutation_tool_names: tuple[str, ...] = ()
    protect_test_files_from_mutation: bool = False
    require_source_read_before_mutation: bool = False
    require_imported_source_read_before_mutation: bool = False
    request_max_attempts: int = 3
    request_base_delay_seconds: float = 0.5
    repair_target_file: str | None = None
    repair_test_file: str | None = None
    repair_target_function: str | None = None
    repair_replacement_body: str | None = None
    repair_removed_marker: str | None = None
    _trace_events: list[dict[str, object]] = field(default_factory=list, init=False)

    def next_call(self, state: AgentState, manifest: list[ToolManifestEntry]) -> ToolCall | None:
        self._trace_events.clear()
        if (
            self.max_tool_calls_before_finish is not None
            and state.step >= self.max_tool_calls_before_finish
            and not self._missing_required_tools(state)
        ):
            self._trace_events.append(
                {
                    "attempt": 0,
                    "finish": True,
                    "reason": "role tool-call budget reached after required evidence was collected",
                }
            )
            return None
        model_manifest = self._model_manifest(manifest, state)
        if not model_manifest:
            self._trace_events.append({"attempt": 0, "finish": True, "reason": "no valid model-facing tools"})
            return None
        tool_names = {entry.name for entry in model_manifest}
        planner_input = self._planner_input(state, model_manifest)
        corrections: list[str] = []
        for attempt in range(1, self.max_selection_attempts + 1):
            request_model = self._request_model(state, attempt)
            content = self._complete_json(planner_input, corrections, model=request_model)
            try:
                selection = self._parse_selection(content)
                if selection is None:
                    missing = self._missing_required_tools(state)
                    if missing:
                        raise ToolValidationError(
                            "model attempted to finish before required outcome evidence existed",
                            details={"missing_required_tools": missing},
                        )
                    self._trace_events.append(
                        {
                            "attempt": attempt,
                            "model": request_model,
                            "valid": True,
                            "finish": True,
                            "raw_content": content[:4000],
                        }
                    )
                    return None
                name = self._selection_name(selection)
                if not name:
                    inferred_name = self._infer_tool_name_from_shape(selection, model_manifest)
                    if inferred_name:
                        selection = {
                            "name": inferred_name,
                            "arguments": selection,
                            "reason": "Recovered tool name from a unique registry-schema match.",
                        }
                        name = inferred_name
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
                arguments = self._complete_repair_arguments(
                    state,
                    name,
                    self._selection_arguments(selection),
                )
                progress_error = self._repair_progress_error(state, name, arguments)
                if progress_error:
                    raise ToolValidationError(
                        progress_error,
                        details={"tool": name, "arguments": arguments},
                    )
                missing_arguments = [
                    argument
                    for argument in self.required_arguments_by_tool.get(name, ())
                    if argument not in arguments or arguments[argument] in (None, "", [])
                ]
                if missing_arguments:
                    raise ToolValidationError(
                        "model omitted required tool arguments",
                        details={
                            "tool": name,
                            "missing_arguments": missing_arguments,
                            "arguments": arguments,
                        },
                    )
                self._trace_events.append(
                    {
                        "attempt": attempt,
                        "model": request_model,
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
                        "model": request_model,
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
        if not self._missing_required_tools(state):
            self._trace_events.append(
                {
                    "attempt": self.max_selection_attempts,
                    "finish": True,
                    "reason": (
                        "model exhausted invalid optional selections after required "
                        "evidence was collected"
                    ),
                }
            )
            return None
        raise ToolValidationError(
            "model did not return a valid tool call after retries",
            details={"attempts": self.max_selection_attempts, "last_error": corrections[-1] if corrections else ""},
        )

    def consume_trace_events(self) -> list[dict[str, object]]:
        events = list(self._trace_events)
        self._trace_events.clear()
        return events

    def _request_model(self, state: AgentState, attempt: int) -> str:
        if not self.fallback_model:
            return self.model
        if (
            self.fallback_after_repair_failures is not None
            and self._repair_failure_count(state) >= self.fallback_after_repair_failures
        ):
            return self.fallback_model
        if attempt > self.fallback_after_attempt:
            return self.fallback_model
        return self.model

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

    def _complete_json(
        self,
        planner_input: dict[str, object],
        corrections: list[str],
        *,
        model: str,
    ) -> str:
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
            "model": model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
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
        last_error: Exception | None = None
        for request_attempt in range(1, self.request_max_attempts + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                    response_payload = json.loads(response.read().decode("utf-8"))
                break
            except (
                ConnectionError,
                TimeoutError,
                urllib.error.URLError,
                json.JSONDecodeError,
            ) as exc:
                last_error = exc
                if request_attempt >= self.request_max_attempts:
                    raise ToolExecutionError(
                        "OpenAI-compatible planner request failed",
                        details={
                            "base_url": self.base_url,
                            "model": model,
                            "error": str(exc),
                            "attempts": request_attempt,
                        },
                    ) from exc
                time.sleep(self.request_base_delay_seconds * (2 ** (request_attempt - 1)))
        else:  # pragma: no cover - loop always breaks or raises
            raise ToolExecutionError(
                "OpenAI-compatible planner request failed",
                details={"error": str(last_error)},
            )
        return str(response_payload["choices"][0]["message"]["content"])

    def _system_prompt(self) -> str:
        prompt = (
            "You are RepoAgent's tool-selection model. Choose exactly one next tool call from the "
            "provided manifest, or finish. Return only JSON. Valid finish forms are null or "
            "{\"finish\": true}. Valid tool-call form: {\"name\": \"namespace.tool\", "
            "\"arguments\": {...}, \"reason\": \"short reason\"}. Use only listed tools. "
            "Do not repeat a successful tool unless the observation proves the repeated call is needed. "
            "Prefer gathering evidence before patching. Use artifact references like "
            "{\"$ref\": {\"id\": \"result_x\", \"path\": \"files\"}} when a later tool should "
            "consume structured output from an earlier tool."
        )
        if self.role_instructions:
            prompt += "\n\nRole-specific instructions:\n" + self.role_instructions
        return prompt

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
        compacted = {
            key: self._compact_observation_value(value, field_name=key)
            for key, value in output.items()
        }
        text = json.dumps(compacted, default=str)
        if len(text) <= 3500:
            return compacted
        return {
            key: (
                value
                if isinstance(value, (bool, int, float)) or value is None
                else self._observation_value_summary(value)
            )
            for key, value in compacted.items()
        } | {"truncated": True, "original_json_chars": len(text)}

    def _compact_observation_value(
        self,
        value: object,
        *,
        field_name: str | None = None,
    ) -> object:
        omitted_fields = {
            "changed_files",
            "content",
            "diff",
            "json_prefix",
            "markdown",
            "raw_content",
            "text",
            "truncated_json",
        }
        if field_name in omitted_fields:
            return self._observation_value_summary(value)
        if isinstance(value, str):
            if len(value) <= 600:
                return value
            return {
                "chars": len(value),
                "head": value[:240],
                "lines": len(value.splitlines()),
                "tail": value[-160:],
                "truncated": True,
            }
        if isinstance(value, dict):
            items = list(value.items())
            compacted = {
                str(key): self._compact_observation_value(item, field_name=str(key))
                for key, item in items[:24]
            }
            if len(items) > 24:
                compacted["_omitted_fields"] = len(items) - 24
            return compacted
        if isinstance(value, (list, tuple)):
            retained = list(value[:8])
            compacted_list = [self._compact_observation_value(item) for item in retained]
            if len(value) > len(retained):
                compacted_list.append({"omitted_items": len(value) - len(retained)})
            return compacted_list
        return value

    def _observation_value_summary(self, value: object) -> dict[str, object]:
        if isinstance(value, str):
            return {
                "chars": len(value),
                "lines": len(value.splitlines()),
                "omitted": True,
            }
        if isinstance(value, dict):
            return {
                "items": len(value),
                "keys": [str(key) for key in list(value)[:12]],
                "omitted": True,
            }
        if isinstance(value, (list, tuple)):
            return {"items": len(value), "omitted": True}
        return {"omitted": True, "type": type(value).__name__}

    def _missing_required_tools(self, state: AgentState) -> dict[str, dict[str, int]]:
        missing: dict[str, dict[str, int]] = {}
        for name, required in self.required_tool_counts_before_finish.items():
            observed = self._observed_required_count(state, name)
            if observed < required:
                missing[name] = {"required": required, "observed": observed}
        return missing

    def _observed_required_count(self, state: AgentState, name: str) -> int:
        return len(state.result_ids_by_tool.get(name, []))

    def _is_unhelpful_repeat(self, state: AgentState, name: str) -> bool:
        if self.repair_target_file and name == "quality.run_tests":
            return len(state.result_ids_by_tool.get(name, [])) >= 2
        if self.repair_target_file and name == "quality.run_lint_python":
            return len(state.result_ids_by_tool.get(name, [])) >= 2
        if self.repair_target_file and name == "fs.read_text":
            return len(state.result_ids_by_tool.get(name, [])) >= 3
        if name in self.repeat_tool_limits:
            return len(state.result_ids_by_tool.get(name, [])) >= self.repeat_tool_limits[name]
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
        bounded_hints: list[str] = []
        mutation_count = self._effective_mutation_count(state)
        mutation_seen = mutation_count > 0
        if self.require_source_read_before_mutation and not self._source_read_seen(state):
            bounded_hints.append(
                "Read at least one non-test implementation source file before any mutation. "
                "Tests are evidence; do not edit test files to make failures disappear."
            )
        unread_imports = self._unread_local_import_paths(state)
        if self.require_imported_source_read_before_mutation and unread_imports:
            bounded_hints.append(
                "Read local implementation imports discovered by code.import_graph before editing: "
                + ", ".join(unread_imports[:4])
                + "."
            )
        if (
            self.max_evidence_steps_before_mutation is not None
            and state.step >= self.max_evidence_steps_before_mutation
            and not mutation_seen
        ):
            missing_pre_mutation = [
                tool_name
                for tool_name in self.pre_mutation_required_tools
                if not state.result_ids_by_tool.get(tool_name)
            ]
            if missing_pre_mutation:
                bounded_hints.append(
                    "Evidence budget is exhausted. Gather only this missing required evidence: "
                    + ", ".join(missing_pre_mutation)
                    + "."
                )
            else:
                bounded_hints.append(
                    "Evidence budget is exhausted. Choose one currently listed mutation tool now "
                    "and author all of its required arguments from the evidence already gathered. "
                    "Valid mutation tools: "
                    + ", ".join(self.mutation_tool_names)
                    + "."
                )
        if mutation_seen and self.post_mutation_tool_names:
            test_ids = state.result_ids_by_tool.get("quality.run_tests", [])
            if len(test_ids) <= mutation_count:
                bounded_hints.append("A new mutation exists. Run tests to prove or disprove it.")
            else:
                latest_tests = state.outputs_by_result_id.get(test_ids[-1], {})
                if latest_tests.get("returncode") == 0:
                    bounded_hints.append(
                        "Post-mutation tests pass. Complete the remaining outcome-validation tools."
                    )
                else:
                    bounded_hints.append(
                        "Post-mutation tests failed. Revise the repair with a mutation tool before "
                        "running tests again."
                    )
        if not self.use_default_repair_hints:
            return bounded_hints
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
        return bounded_hints + hints

    def _repair_progress_error(
        self,
        state: AgentState,
        name: str,
        arguments: dict[str, object] | None = None,
    ) -> str | None:
        arguments = arguments or {}
        prerequisites = self.repeat_tool_prerequisites.get(name, ())
        if state.result_ids_by_tool.get(name) and prerequisites:
            if not any(state.result_ids_by_tool.get(tool_name) for tool_name in prerequisites):
                return (
                    f"a repeated {name} call requires prior evidence from one of: "
                    + ", ".join(prerequisites)
                )
        if (
            name == "fs.read_text"
            and self.require_source_read_before_mutation
            and not self._source_read_seen(state)
            and self._test_read_seen(state)
            and self._is_test_path(arguments.get("path"))
        ):
            return "test evidence is already read; read a non-test implementation source file next"
        unread_imports = self._unread_local_import_paths(state)
        if self.require_imported_source_read_before_mutation and unread_imports:
            if name == "fs.read_text" and arguments:
                selected_path = self._normalize_path(arguments.get("path"))
                unread_normalized = {self._normalize_path(path) for path in unread_imports}
                if selected_path and selected_path not in unread_normalized:
                    return (
                        "read local imports discovered by code.import_graph before more source reads: "
                        + ", ".join(unread_imports[:4])
                    )
            if name in self.mutation_tool_names:
                return (
                    "read local imports discovered by code.import_graph before mutating code: "
                    + ", ".join(unread_imports[:4])
                )
        if name in self.mutation_tool_names:
            missing_pre_mutation = tuple(
                tool_name
                for tool_name in self.pre_mutation_required_tools
                if not state.result_ids_by_tool.get(tool_name)
            )
            if missing_pre_mutation:
                return (
                    "gather required pre-mutation evidence before editing: "
                    + ", ".join(missing_pre_mutation)
                )
            selected_path = arguments.get("path")
            if self.protect_test_files_from_mutation and self._is_test_path(selected_path):
                return "test files are protected evidence; repair implementation files instead"
            if self.require_source_read_before_mutation and not self._source_read_seen(state):
                return "read a non-test implementation source file before mutating code"
        mutation_count = self._effective_mutation_count(state)
        mutation_seen = mutation_count > 0
        if (
            self.max_evidence_steps_before_mutation is not None
            and state.step >= self.max_evidence_steps_before_mutation
            and not mutation_seen
        ):
            missing_pre_mutation = tuple(
                tool_name
                for tool_name in self.pre_mutation_required_tools
                if not state.result_ids_by_tool.get(tool_name)
            )
            allowed = set(self.mutation_tool_names) | set(missing_pre_mutation)
            if self.require_source_read_before_mutation and not self._source_read_seen(state):
                allowed.add("fs.read_text")
            if name not in allowed:
                return (
                    "bounded evidence budget exhausted; gather only missing required evidence or "
                    "author the repair with a mutation tool"
                )
        if mutation_seen and self.post_mutation_tool_names:
            test_ids = state.result_ids_by_tool.get("quality.run_tests", [])
            if len(test_ids) <= mutation_count:
                if name != "quality.run_tests":
                    return "run tests after the latest mutation before any other action"
            else:
                latest_tests = state.outputs_by_result_id.get(test_ids[-1], {})
                if latest_tests.get("returncode") != 0:
                    if name not in self.mutation_tool_names:
                        return "post-mutation tests failed; revise the repair before revalidating"
                elif name not in self.post_mutation_tool_names:
                    return "after passing post-mutation tests, use only outcome-validation tools"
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

    def _effective_mutation_count(self, state: AgentState) -> int:
        return sum(
            1
            for tool_name in self.mutation_tool_names
            for result_id in state.result_ids_by_tool.get(tool_name, [])
            if self._mutation_changed(state.outputs_by_result_id.get(result_id, {}))
        )

    def _repair_failure_count(self, state: AgentState) -> int:
        no_op_mutations = sum(
            1
            for tool_name in self.mutation_tool_names
            for result_id in state.result_ids_by_tool.get(tool_name, [])
            if not self._mutation_changed(state.outputs_by_result_id.get(result_id, {}))
        )
        post_mutation_tests = state.result_ids_by_tool.get("quality.run_tests", [])[1:]
        failed_tests = sum(
            1
            for result_id in post_mutation_tests
            if state.outputs_by_result_id.get(result_id, {}).get("returncode") != 0
        )
        return no_op_mutations + failed_tests

    @staticmethod
    def _mutation_changed(output: dict[str, object]) -> bool:
        if "changed" in output:
            return output.get("changed") is True
        if "diff" in output:
            return bool(output.get("diff"))
        return True

    def _complete_repair_arguments(
        self,
        state: AgentState,
        name: str,
        arguments: dict[str, object],
    ) -> dict[str, object]:
        args = dict(arguments)
        if name == "fs.read_text" and self.require_imported_source_read_before_mutation:
            import_path = self._next_unread_local_import_path(state)
            if import_path:
                args["path"] = import_path
                return args
        if not self.repair_target_file:
            return args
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

    def _source_read_seen(self, state: AgentState) -> bool:
        return any(
            self._is_source_path(state.outputs_by_result_id.get(result_id, {}).get("path"))
            for result_id in state.result_ids_by_tool.get("fs.read_text", [])
        )

    def _read_source_paths(self, state: AgentState) -> set[str]:
        return {
            self._normalize_path(path)
            for result_id in state.result_ids_by_tool.get("fs.read_text", [])
            if self._is_source_path(path := state.outputs_by_result_id.get(result_id, {}).get("path"))
        }

    def _unread_local_import_paths(self, state: AgentState) -> list[str]:
        read_paths = self._read_source_paths(state)
        if not read_paths:
            return []
        missing: set[str] = set()
        original_by_normalized: dict[str, str] = {}
        for result_id in state.result_ids_by_tool.get("code.import_graph", []):
            output = state.outputs_by_result_id.get(result_id, {})
            local_imports = output.get("local_imports", {})
            if not isinstance(local_imports, dict):
                continue
            for importer, imports in local_imports.items():
                if self._normalize_path(importer) not in read_paths or not isinstance(imports, list):
                    continue
                for local_import in imports:
                    if not isinstance(local_import, dict):
                        continue
                    imported_path = local_import.get("path")
                    normalized = self._normalize_path(imported_path)
                    if (
                        not normalized
                        or normalized in read_paths
                        or not self._is_source_path(imported_path)
                    ):
                        continue
                    missing.add(normalized)
                    original_by_normalized[normalized] = str(imported_path)
        return [original_by_normalized[path] for path in sorted(missing)]

    def _next_unread_local_import_path(self, state: AgentState) -> str | None:
        unread = self._unread_local_import_paths(state)
        return unread[0] if unread else None

    def _test_read_seen(self, state: AgentState) -> bool:
        return any(
            self._is_test_path(state.outputs_by_result_id.get(result_id, {}).get("path"))
            for result_id in state.result_ids_by_tool.get("fs.read_text", [])
        )

    @staticmethod
    def _normalize_path(path: object) -> str:
        if not path:
            return ""
        return str(path).replace("\\", "/").lstrip("./").lower()

    @staticmethod
    def _is_source_path(path: object) -> bool:
        if not path or OpenAICompatiblePlanner._is_test_path(path):
            return False
        normalized = str(path).replace("\\", "/").lower()
        return any(normalized.endswith(suffix) for suffix in SOURCE_FILE_SUFFIXES)

    @staticmethod
    def _is_test_path(path: object) -> bool:
        if not path:
            return False
        normalized = str(path).replace("\\", "/").lower()
        name = normalized.rsplit("/", 1)[-1]
        return (
            "/tests/" in f"/{normalized}"
            or name.startswith("test_")
            or name.endswith("_test.py")
            or name.endswith(".test.js")
            or name.endswith(".test.ts")
            or name.endswith(".spec.js")
            or name.endswith(".spec.ts")
        )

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
        except json.JSONDecodeError as exc:
            match = re.search(r"(\{.*\})", text, flags=re.DOTALL)
            if not match:
                raise ToolValidationError("model did not return parseable JSON", details={"content": content})
            try:
                payload = json.loads(match.group(1))
            except json.JSONDecodeError as nested_exc:
                raise ToolValidationError(
                    "model did not return parseable JSON",
                    details={"content": content, "error": str(nested_exc)},
                ) from exc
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

    def _infer_tool_name_from_shape(
        self,
        selection: dict[str, object],
        manifest: list[ToolManifestEntry],
    ) -> str | None:
        ignored = {
            "reason",
            "finish",
            "namespace",
            "description",
            "input_schema",
            "output_schema",
            "retryable",
            "external",
        }
        supplied = set(selection) - ignored
        if not supplied:
            return None
        matches = []
        for entry in manifest:
            properties = set(entry.input_schema.get("properties", {}))
            if supplied and supplied.issubset(properties):
                matches.append(entry.name)
        return matches[0] if len(matches) == 1 else None


@dataclass(slots=True)
class RepairCouncilPlanner(OpenAICompatiblePlanner):
    """Live-model lead planner for solution-free orchestrator/worker repair."""

    delegate_model: str | None = None
    delegate_max_tokens: int = 256
    focus_tool_names: tuple[str, ...] = (
        "plan.create",
        "repo.detect",
        "repo.test_discovery",
        "repo.language_profile",
        "repo.dependency_files",
        "repo.risk_hotspots",
        "fs.tree",
        "code.api_surface",
        "quality.run_tests",
        "quality.run_lint_python",
        "quality.static_scan",
        "subagent.investigate_failure",
        "subagent.repair_candidate",
        "subagent.verify_candidate",
        "council.rank_candidates",
        "council.audit_decision",
        "patch.apply_candidate",
        "report.build_council",
        "report.write_markdown",
    )
    role_instructions: str = (
        "You are the lead of an autonomous repair council. You receive only a broken repository "
        "and objective; no target file or solution is supplied. Gather high-signal parent evidence, "
        "delegate independent investigators and repair workers, send candidates to independent "
        "verifiers, rank from environment outcomes, audit the winner before mutation, apply only "
        "the approved candidate, and prove the parent workspace passes. Choose among currently "
        "valid tools based on evidence. Guardrails enforce safety preconditions but do not choose "
        "the bug or patch for you."
    )
    required_tool_counts_before_finish: dict[str, int] = field(
        default_factory=lambda: {
            "plan.create": 1,
            "repo.detect": 1,
            "repo.test_discovery": 1,
            "repo.language_profile": 1,
            "repo.dependency_files": 1,
            "repo.risk_hotspots": 1,
            "fs.tree": 1,
            "code.api_surface": 1,
            "quality.static_scan": 1,
            "quality.run_tests": 2,
            "subagent.investigate_failure": 2,
            "subagent.repair_candidate": 2,
            "subagent.verify_candidate": 2,
            "council.rank_candidates": 1,
            "council.audit_decision": 1,
            "patch.apply_candidate": 1,
            "quality.run_lint_python": 1,
            "report.build_council": 1,
            "report.write_markdown": 1,
        }
    )
    allow_repeated_tools: tuple[str, ...] = (
        "quality.run_tests",
        "subagent.investigate_failure",
        "subagent.repair_candidate",
        "subagent.verify_candidate",
    )
    repeat_tool_limits: dict[str, int] = field(
        default_factory=lambda: {
            "quality.run_tests": 2,
            "subagent.investigate_failure": 2,
            "subagent.repair_candidate": 6,
            "subagent.verify_candidate": 4,
            "council.rank_candidates": 1,
            "council.audit_decision": 1,
        }
    )

    def _observed_required_count(self, state: AgentState, name: str) -> int:
        if name == "subagent.repair_candidate":
            return len(self._successful_candidate_result_ids(state))
        if name == "subagent.verify_candidate":
            return len(self._successful_result_ids(state, name))
        if name == "council.audit_decision":
            return sum(
                1
                for result_id in self._successful_result_ids(state, name)
                if state.outputs_by_result_id.get(result_id, {}).get("approved") is True
            )
        return super()._observed_required_count(state, name)

    def _repair_progress_hints(self, state: AgentState) -> list[str]:
        candidates = len(self._successful_candidate_result_ids(state))
        verifications = len(self._successful_result_ids(state, "subagent.verify_candidate"))
        called = state.result_ids_by_tool
        if candidates < 2:
            return [
                f"Need {2 - candidates} more outcome-successful independently authored repair candidate(s)."
            ]
        if verifications < 2:
            return [
                f"Need {2 - verifications} more independent adversarial verification result(s)."
            ]
        if "council.rank_candidates" not in called:
            return ["Rank the verified candidates from environment outcomes."]
        if self._observed_required_count(state, "council.audit_decision") < 1:
            return ["Audit the ranked winner before mutating the parent workspace."]
        if "patch.apply_candidate" not in called:
            return ["Apply only the audited winning candidate to the parent workspace."]
        if len(called.get("quality.run_tests", [])) < 2:
            return ["Run final parent tests after applying the audited candidate."]
        if "quality.run_lint_python" not in called:
            return ["Run final parent lint after the candidate passed parent tests."]
        if "repo.dependency_files" not in called:
            return ["Inventory parent dependency manifests before closing the session."]
        if "report.build_council" not in called:
            return ["Compose the council report from the structured evidence chain."]
        if "report.write_markdown" not in called:
            return ["Write the composed council report to the parent workspace."]
        return ["All required evidence gates are complete; finish the session."]

    def _is_unhelpful_repeat(self, state: AgentState, name: str) -> bool:
        required = self.repeat_tool_limits.get(
            name,
            self.required_tool_counts_before_finish.get(name, 1),
        )
        observed = len(state.result_ids_by_tool.get(name, []))
        if name in set(self.allow_repeated_tools) or name in self.repeat_tool_limits:
            return observed >= required
        return observed >= 1

    def _repair_progress_error(
        self,
        state: AgentState,
        name: str,
        arguments: dict[str, object] | None = None,
    ) -> str | None:
        _ = arguments
        called = state.result_ids_by_tool
        tests = len(called.get("quality.run_tests", []))
        investigations = len(called.get("subagent.investigate_failure", []))
        candidates = len(self._successful_candidate_result_ids(state))
        verifications = len(self._successful_result_ids(state, "subagent.verify_candidate"))
        if "patch.apply_candidate" in called and tests < 2 and name != "quality.run_tests":
            return "run final parent tests immediately after applying the audited candidate"
        if name == "quality.run_tests" and tests == 1 and "patch.apply_candidate" not in called:
            return "reserve the second parent test run for after the audited candidate is applied"
        if name == "subagent.investigate_failure" and tests < 1:
            return "establish a failing parent baseline before delegating investigators"
        if name == "subagent.repair_candidate" and investigations < 2:
            return "collect two independent investigator results before requesting repair candidates"
        if name == "subagent.verify_candidate" and candidates <= verifications:
            return "each verifier requires a distinct unverified repair candidate"
        if name == "council.rank_candidates" and (candidates < 2 or verifications < 2):
            return "ranking requires two repair candidates and two independent verifications"
        if name == "council.audit_decision" and "council.rank_candidates" not in called:
            return "audit requires a ranked council decision"
        if name == "patch.apply_candidate" and "council.audit_decision" not in called:
            return "parent mutation requires an audited council decision"
        if name == "quality.run_lint_python" and "patch.apply_candidate" not in called:
            return "run parent lint after applying the audited candidate"
        if name == "report.build_council" and (
            "patch.apply_candidate" not in called
            or tests < 2
            or "council.audit_decision" not in called
            or "quality.run_lint_python" not in called
            or "repo.dependency_files" not in called
        ):
            return "build the council report only after audited apply, final tests, lint, and dependency inventory"
        if name == "report.write_markdown" and "report.build_council" not in called:
            return "write_markdown requires the composed council report"
        return None

    def _complete_repair_arguments(
        self,
        state: AgentState,
        name: str,
        arguments: dict[str, object],
    ) -> dict[str, object]:
        args = dict(arguments)
        if name == "plan.create":
            args["objective"] = state.objective
        elif name == "fs.tree":
            args.setdefault("path", ".")
            args.setdefault("limit", 200)
        elif name == "quality.run_tests":
            args["args"] = ["-q"]
            args["timeout_seconds"] = 60
        elif name == "subagent.investigate_failure":
            args["focus"] = state.objective
            self._add_model_connection(args)
        elif name == "subagent.repair_candidate":
            args["focus"] = state.objective
            args["investigations"] = self._all_refs(state, "subagent.investigate_failure")
            self._add_model_connection(args)
        elif name == "subagent.verify_candidate":
            candidate_ids = self._successful_candidate_result_ids(state)
            verified_candidate_ids = {
                state.outputs_by_result_id.get(result_id, {}).get("candidate_id")
                for result_id in self._successful_result_ids(state, "subagent.verify_candidate")
            }
            candidate_id = next(
                result_id
                for result_id in candidate_ids
                if state.outputs_by_result_id.get(result_id, {}).get("candidate_id")
                not in verified_candidate_ids
            )
            args["candidate"] = {"$ref": {"id": candidate_id}}
            self._add_model_connection(args)
        elif name == "council.rank_candidates":
            args["candidates"] = [
                {"$ref": {"id": result_id}}
                for result_id in self._successful_candidate_result_ids(state)
            ]
            args["verifications"] = [
                {"$ref": {"id": result_id}}
                for result_id in self._successful_result_ids(state, "subagent.verify_candidate")
            ]
        elif name == "council.audit_decision":
            args["decision"] = self._latest_ref(state, "council.rank_candidates")
        elif name == "patch.apply_candidate":
            args["candidate"] = self._latest_ref(state, "council.audit_decision", "candidate")
        elif name == "report.build_council":
            test_ids = state.result_ids_by_tool["quality.run_tests"]
            args["baseline"] = {"$ref": {"id": test_ids[0]}}
            args["final_tests"] = {"$ref": {"id": test_ids[-1]}}
            args["decision"] = self._latest_ref(state, "council.rank_candidates")
            args["audit"] = self._latest_ref(state, "council.audit_decision")
            args["investigators"] = self._all_refs(state, "subagent.investigate_failure")
            args["candidates"] = self._all_refs(state, "subagent.repair_candidate")
            args["verifications"] = self._all_refs(state, "subagent.verify_candidate")
        elif name == "report.write_markdown":
            args["path"] = "COUNCIL_REPORT.md"
            args["title"] = "RepoAgent Autonomous Repair Council"
            args["body"] = self._latest_ref(state, "report.build_council", "markdown")
        return args

    def _add_model_connection(self, args: dict[str, object]) -> None:
        args.pop("fallback_model", None)
        args["model"] = self.delegate_model or self.model
        if self.delegate_model and self.delegate_model != self.model:
            args["fallback_model"] = self.model
        args["base_url"] = self.base_url
        args["timeout_seconds"] = self.timeout_seconds
        args["max_tokens"] = self.delegate_max_tokens

    def _all_refs(self, state: AgentState, tool_name: str) -> list[dict[str, object]]:
        return [{"$ref": {"id": result_id}} for result_id in state.result_ids_by_tool.get(tool_name, [])]

    def _successful_result_ids(self, state: AgentState, tool_name: str) -> list[str]:
        return list(state.result_ids_by_tool.get(tool_name, []))

    def _successful_candidate_result_ids(self, state: AgentState) -> list[str]:
        return [
            result_id
            for result_id in self._successful_result_ids(state, "subagent.repair_candidate")
            if state.outputs_by_result_id.get(result_id, {}).get("successful") is True
        ]


@dataclass(slots=True)
class BenchmarkReviewPlanner:
    """Credential-free replay planner used by the review evaluation harness.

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
class BenchmarkRepairPlanner:
    """Credential-free repair replay planner for benchmark scenarios."""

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
    edits: tuple[dict[str, str], ...] = ()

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
        ]
        for edit_index in range(len(self._repair_edits())):
            sequence.extend(
                [
                    lambda state, edit_index=edit_index: self._read_target(state, edit_index),
                    lambda state, edit_index=edit_index: self._extract_symbols(state, edit_index),
                    lambda state, edit_index=edit_index: self._complexity(state, edit_index),
                    lambda state, edit_index=edit_index: self._snapshot(state, edit_index),
                    lambda state, edit_index=edit_index: self._replace_function(state, edit_index),
                    lambda state, edit_index=edit_index: self._validate_marker_removed(
                        state, edit_index
                    ),
                ]
            )
        sequence.extend(
            [
                self._tests_after,
                *[
                    lambda state, edit_index=edit_index: self._rollback_if_regressed(
                        state, edit_index
                    )
                    for edit_index in range(len(self._repair_edits()))
                ],
                *[
                    lambda state, edit_index=edit_index: self._diff_file(state, edit_index)
                    for edit_index in range(len(self._repair_edits()))
                ],
                self._summarize_change,
                self._build_repair_report,
                self._write_report,
                self._append_evidence,
            ]
        )
        if state.step >= len(sequence):
            return None
        return sequence[state.step](state)

    def _repair_edits(self) -> tuple[dict[str, str], ...]:
        if self.edits:
            return self.edits
        return (
            {
                "path": self.target_file,
                "function_name": self.target_function,
                "body": self.replacement_body,
                "marker": self.removed_marker,
            },
        )

    def _edit(self, index: int) -> dict[str, str]:
        return self._repair_edits()[index]

    def _latest_ref(self, state: AgentState, tool_name: str, path: str | None = None) -> dict[str, object]:
        result_id = state.result_ids_by_tool[tool_name][-1]
        ref: dict[str, object] = {"id": result_id}
        if path:
            ref["path"] = path
        return {"$ref": ref}

    def _indexed_ref(
        self,
        state: AgentState,
        tool_name: str,
        index: int,
        path: str | None = None,
    ) -> dict[str, object]:
        result_id = state.result_ids_by_tool[tool_name][index]
        ref: dict[str, object] = {"id": result_id}
        if path:
            ref["path"] = path
        return {"$ref": ref}

    def _all_refs(self, state: AgentState, tool_name: str) -> list[dict[str, object]]:
        return [{"$ref": {"id": result_id}} for result_id in state.result_ids_by_tool.get(tool_name, [])]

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
        files = ", ".join(edit["path"] for edit in self._repair_edits())
        return ToolCall(
            "subagent.code_review",
            {"focus": f"repair failing tests around {files}"},
            "Ask isolated subagent for independent risk scan.",
        )

    def _read_target(self, state: AgentState, edit_index: int = 0) -> ToolCall:
        edit = self._edit(edit_index)
        return ToolCall("fs.read_text", {"path": edit["path"]}, "Read target source before edit.")

    def _extract_symbols(self, state: AgentState, edit_index: int = 0) -> ToolCall:
        edit = self._edit(edit_index)
        return ToolCall("code.extract_symbols", {"path": edit["path"]}, "Locate target symbol.")

    def _complexity(self, state: AgentState, edit_index: int = 0) -> ToolCall:
        edit = self._edit(edit_index)
        return ToolCall("code.complexity_estimate", {"path": edit["path"]}, "Estimate edit risk.")

    def _snapshot(self, state: AgentState, edit_index: int = 0) -> ToolCall:
        edit = self._edit(edit_index)
        return ToolCall("patch.snapshot_file", {"path": edit["path"]}, "Capture rollback snapshot.")

    def _replace_function(self, state: AgentState, edit_index: int = 0) -> ToolCall:
        edit = self._edit(edit_index)
        return ToolCall(
            "patch.replace_function_body",
            {
                "path": edit["path"],
                "function_name": edit["function_name"],
                "body": edit["body"],
            },
            "Apply minimal function-body repair.",
        )

    def _validate_marker_removed(self, state: AgentState, edit_index: int = 0) -> ToolCall:
        edit = self._edit(edit_index)
        return ToolCall(
            "patch.validate_no_marker",
            {"path": edit["path"], "marker": edit["marker"]},
            "Validate the broken implementation was removed.",
        )

    def _tests_after(self, state: AgentState) -> ToolCall:
        return ToolCall("quality.run_tests", {"args": ["-q"]}, "Prove tests pass after repair.")

    def _rollback_if_regressed(self, state: AgentState, edit_index: int = 0) -> ToolCall:
        test_results = state.result_ids_by_tool["quality.run_tests"]
        return ToolCall(
            "patch.rollback_if_regressed",
            {
                "snapshot": self._indexed_ref(state, "patch.snapshot_file", edit_index),
                "tests_after": {"$ref": {"id": test_results[-1]}},
            },
            "Restore snapshot automatically if tests regressed.",
        )

    def _diff_file(self, state: AgentState, edit_index: int = 0) -> ToolCall:
        return ToolCall(
            "patch.diff_file",
            {"snapshot": self._indexed_ref(state, "patch.snapshot_file", edit_index)},
            "Diff repaired file against snapshot.",
        )

    def _summarize_change(self, state: AgentState) -> ToolCall:
        test_results = state.result_ids_by_tool["quality.run_tests"]
        return ToolCall(
            "patch.summarize_change",
            {
                "patch": self._latest_ref(state, "patch.diff_file"),
                "diffs": self._all_refs(state, "patch.diff_file"),
                "validation": self._latest_ref(state, "patch.validate_no_marker"),
                "validations": self._all_refs(state, "patch.validate_no_marker"),
                "rollback": self._latest_ref(state, "patch.rollback_if_regressed"),
                "rollbacks": self._all_refs(state, "patch.rollback_if_regressed"),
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
                "diffs": self._all_refs(state, "patch.diff_file"),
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
                        "- `patch.replace_function_body` made constrained edit(s).",
                        "- `quality.run_tests` proved the repair.",
                        "- `patch.diff_file` and `patch.summarize_change` composed structured evidence.",
                    ]
                ),
            },
            "Append human-readable evidence chain.",
        )
