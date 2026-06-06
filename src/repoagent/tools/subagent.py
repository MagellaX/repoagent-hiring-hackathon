"""Subagent namespace tools."""

from __future__ import annotations

import difflib
import json
import shutil
import tempfile
from pathlib import Path
from uuid import uuid4

from repoagent.artifacts import ArtifactStore
from repoagent.models import OpenAICompatiblePlanner, SubagentReviewPlanner
from repoagent.observability import JsonlTracer
from repoagent.registry import ToolRegistry, ToolSpec
from repoagent.runtime import AgentRuntime
from repoagent.schema import AgentConfig
from repoagent.tools.base import ToolContext, read_text_lossy, relpath, sha256_file, text_files
from repoagent.tools.patching import apply_candidate
from repoagent.tools.quality import run_lint_python, run_tests, semantic_probe, static_scan


def _schema(**properties: str) -> dict[str, object]:
    return {
        "type": "object",
        "properties": {key: {"type": value} for key, value in properties.items()},
    }


def register(registry: ToolRegistry) -> None:
    registry.register(
        ToolSpec(
            name="subagent.code_review",
            namespace="subagent",
            description="Spawn an isolated read-only code-review subagent with a scoped tool set.",
            input_schema=_schema(focus="string"),
            output_schema={"type": "object"},
            handler=code_review,
            tags={"subagent", "review", "isolated"},
        )
    )
    registry.register(
        ToolSpec(
            name="subagent.investigate_failure",
            namespace="subagent",
            description=(
                "Spawn an isolated live-model investigator that explores a copied workspace and "
                "returns structured failure evidence without modifying the parent repository."
            ),
            input_schema=_schema(
                focus="string",
                model="string",
                base_url="string",
                timeout_seconds="number",
                max_tokens="integer",
                fallback_model="string",
            ),
            output_schema={"type": "object"},
            handler=investigate_failure,
            tags={"subagent", "live-model", "investigate", "isolated"},
        )
    )
    registry.register(
        ToolSpec(
            name="subagent.repair_candidate",
            namespace="subagent",
            description=(
                "Spawn an isolated live-model repair worker that discovers and authors a candidate "
                "patch in a copied workspace, then returns changed files and test evidence."
            ),
            input_schema=_schema(
                focus="string",
                investigations="array",
                prior_candidates="array",
                prior_verifications="array",
                model="string",
                base_url="string",
                timeout_seconds="number",
                max_tokens="integer",
                fallback_model="string",
            ),
            output_schema={"type": "object"},
            handler=repair_candidate,
            tags={"subagent", "live-model", "repair", "candidate", "isolated"},
        )
    )
    registry.register(
        ToolSpec(
            name="subagent.verify_candidate",
            namespace="subagent",
            description=(
                "Spawn an isolated live-model verifier that applies one structured candidate in a "
                "copied workspace and attempts to disprove it with scoped quality tools."
            ),
            input_schema=_schema(
                candidate="object",
                model="string",
                base_url="string",
                timeout_seconds="number",
                max_tokens="integer",
                fallback_model="string",
            ),
            output_schema={"type": "object"},
            handler=verify_candidate,
            tags={"subagent", "live-model", "verify", "candidate", "isolated"},
        )
    )
    registry.register(
        ToolSpec(
            name="subagent.impact_analysis",
            namespace="subagent",
            description="Spawn an isolated impact-analysis subagent with repository/code tools.",
            input_schema=_schema(paths="array"),
            output_schema={"type": "object"},
            handler=impact_analysis,
            tags={"subagent", "impact", "isolated"},
        )
    )


def _scoped_registry() -> ToolRegistry:
    from repoagent.tools import build_registry

    return build_registry(include_subagents=False).scoped(
        namespaces=["repo", "code", "quality", "report"],
        names=[
            "repo.risk_hotspots",
            "code.find_todos",
            "code.detect_secrets",
            "quality.static_scan",
            "report.emit_artifact",
        ],
    )


def code_review(ctx: ToolContext) -> dict[str, object]:
    scoped = _scoped_registry()
    runtime = AgentRuntime(
        root=ctx.root,
        registry=scoped,
        model=SubagentReviewPlanner(),
        config=AgentConfig(max_steps=8, compact_after=8, candidate_tool_count=8, session_name="review-subagent"),
        tracer=ctx.tracer,
        parent_session_id=ctx.session_id,
        parent_call_id=ctx.call_id,
        role="review-subagent",
    )
    focus = str(ctx.args.get("focus", "focused code review"))
    state = runtime.run(f"Subagent review: {focus}")
    findings = _collect_findings(state)
    return {
        "subagent_session_id": state.session_id,
        "isolated_context": True,
        "scoped_tool_count": len(scoped.all()),
        "scoped_namespaces": sorted(scoped.namespaces()),
        "tool_calls": state.total_steps,
        "status": state.status,
        "findings": findings,
    }


def investigate_failure(ctx: ToolContext) -> dict[str, object]:
    with tempfile.TemporaryDirectory(prefix="repoagent-investigator-") as temporary:
        workspace = Path(temporary) / "workspace"
        _copy_workspace(ctx.root, workspace)
        planner = _live_planner(
            ctx,
            role_instructions=(
                "You are an independent failure investigator. Explore the unknown repository, run "
                "the failing tests, read the most relevant source and tests, and gather evidence for "
                "a repair worker. Do not modify files. Do not finish before running tests and reading "
                "at least one relevant file."
            ),
            focus_tool_names=(
                "repo.detect",
                "repo.test_discovery",
                "repo.language_profile",
                "fs.tree",
                "fs.read_text",
                "fs.search_text",
                "code.api_surface",
                "code.import_graph",
                "code.summarize_file",
                "code.extract_symbols",
                "code.complexity_estimate",
                "code.find_todos",
                "quality.run_tests",
                "quality.run_lint_python",
                "quality.static_scan",
                "report.emit_artifact",
            ),
            required_tool_counts={"quality.run_tests": 1, "fs.read_text": 1},
            repeat_tool_limits={"quality.run_tests": 1, "fs.read_text": 3},
            max_tool_calls_before_finish=8,
            use_default_repair_hints=False,
            required_arguments_by_tool={
                "fs.read_text": ("path",),
                "code.summarize_file": ("path",),
                "code.extract_symbols": ("path",),
                "code.complexity_estimate": ("path",),
            },
        )
        runtime = AgentRuntime(
            root=workspace,
            registry=_live_investigator_registry(),
            model=planner,
            config=AgentConfig(max_steps=14, compact_after=8, candidate_tool_count=90),
            tracer=ctx.tracer,
            parent_session_id=ctx.session_id,
            parent_call_id=ctx.call_id,
            role="investigator",
        )
        state = runtime.run(str(ctx.args.get("focus", "Investigate the failing tests and likely root cause.")))
        return {
            "subagent_session_id": state.session_id,
            "parent_session_id": ctx.session_id,
            "isolated_context": True,
            "isolated_workspace": True,
            "scoped_tool_count": len(runtime.registry.all()),
            "status": state.status,
            "tool_calls": state.total_steps,
            "tests": _latest_output(state, "quality.run_tests"),
            "files_read": [
                output.get("path")
                for output in _outputs_for(state, "fs.read_text")
                if output.get("path")
            ],
            "evidence": _compact_evidence(state),
        }


def repair_candidate(ctx: ToolContext) -> dict[str, object]:
    candidate_id = f"candidate_{uuid4().hex[:10]}"
    with tempfile.TemporaryDirectory(prefix="repoagent-repair-worker-") as temporary:
        workspace = Path(temporary) / "workspace"
        _copy_workspace(ctx.root, workspace)
        baseline = _quality_output(workspace, run_tests, {"args": ["-q"], "timeout_seconds": 60})
        planner = _live_planner(
            ctx,
            role_instructions=(
                "You are an autonomous repair worker in an isolated copied workspace. The parent "
                "did not provide a target file, function, or patch. Discover the root cause from "
                "tests and repository evidence, author the smallest correct code change yourself, "
                "and run tests after editing. You may use patch.replace_function_body when changing "
                "one Python function; its body argument contains only body statements, never the def "
                "line. Never return tool schema JSON, placeholder text, or comments standing in for "
                "code; every mutation must be concrete executable implementation. Use fs.write_text "
                "for other minimal implementation edits. Tests are protected "
                "evidence: do not edit test files, assertions, or fixtures to make failures disappear. "
                "Before any edit, read the test file and at least one non-test source file imported "
                "or exercised by the tests, then use code.import_graph to follow local imports to "
                "additional implementation files, and inspect TODO/FIXME implementation hints before "
                "choosing a patch target. After source/import/TODO evidence, run quality.run_tests "
                "inside this worker before taking snapshots or editing. After tests, import graph, and TODO evidence, call "
                "code.repair_context to compose the current repair dossier. Use that dossier to patch "
                "all independent implementation defects needed for the failing tests, including "
                "multi-file failures. Prefer patch.replace_function_body for Python functions; use "
                "fs.write_text only when a function-body patch cannot express the minimal repair. Do "
                "not reread files after code.repair_context unless a typed tool error names a new "
                "candidate path. Python mutation tools validate parseability and simple undefined "
                "locals; if they reject an edit, use the typed error details to repair the edit rather "
                "than repeating the same body. Do not finish until you have run tests before and after "
                "your attempted repair. Treat prior candidate and verifier semantic failures as hard "
                "failing specimens, not advisory text. If quality.semantic_probe is listed, run it after "
                "visible tests pass; if it fails, repair the semantic contract before returning. "
                "Do not repeat implementation patterns that verifier counterexamples already "
                "disproved, such as binary float rounding in decimal-money code. If a tool is no "
                "longer listed, choose a different currently listed tool."
            ),
            focus_tool_names=(
                "repo.detect",
                "repo.test_discovery",
                "fs.tree",
                "fs.read_text",
                "fs.search_text",
                "fs.write_text",
                "code.api_surface",
                "code.import_graph",
                "code.repair_context",
                "code.summarize_file",
                "code.extract_symbols",
                "code.complexity_estimate",
                "code.find_todos",
                "code.format_python_ast",
                "quality.run_tests",
                "quality.run_lint_python",
                "quality.semantic_probe",
                "patch.snapshot_file",
                "patch.replace_function_body",
                "patch.diff_file",
            ),
            required_tool_counts={
                "quality.run_tests": 1,
                "fs.read_text": 1,
                "code.import_graph": 1,
                "code.find_todos": 1,
                "code.repair_context": 1,
                "quality.semantic_probe": 1,
            },
            repeat_tool_limits={
                "quality.run_tests": 7,
                "quality.run_lint_python": 4,
                "quality.semantic_probe": 4,
                "code.format_python_ast": 4,
                "fs.read_text": 5,
                "fs.write_text": 4,
                "patch.replace_function_body": 5,
            },
            max_tool_calls_before_finish=28,
            use_default_repair_hints=False,
            mutation_tool_names=("patch.replace_function_body", "fs.write_text"),
            pre_mutation_required_tools=(
                "quality.run_tests",
                "fs.read_text",
                "code.import_graph",
                "code.find_todos",
                "code.repair_context",
            ),
            max_evidence_steps_before_mutation=8,
            fallback_after_repair_failures=1,
            protect_test_files_from_mutation=True,
            require_source_read_before_mutation=True,
            require_imported_source_read_before_mutation=True,
            post_mutation_tool_names=(
                "quality.run_tests",
                "quality.run_lint_python",
                "quality.semantic_probe",
                "code.format_python_ast",
            ),
            finish_after_successful_post_mutation_validation=True,
            post_mutation_success_tool_names=(
                "quality.run_tests",
                "quality.run_lint_python",
                "quality.semantic_probe",
            ),
            required_arguments_by_tool={
                "fs.read_text": ("path",),
                "fs.search_text": ("pattern",),
                "fs.write_text": ("path", "text"),
                "code.summarize_file": ("path",),
                "code.extract_symbols": ("path",),
                "code.complexity_estimate": ("path",),
                "code.format_python_ast": ("path",),
                "patch.snapshot_file": ("path",),
                "patch.replace_function_body": ("path", "function_name", "body"),
            },
            repeat_tool_prerequisites={
                "quality.run_tests": ("patch.replace_function_body", "fs.write_text"),
            },
        )
        investigations = list(ctx.args.get("investigations", []))
        prior_candidates = list(ctx.args.get("prior_candidates", []))
        prior_verifications = list(ctx.args.get("prior_verifications", []))
        objective = (
            str(ctx.args.get("focus", "Repair the failing tests without solution hints."))
            + "\nCompact independent investigator handoff:\n"
            + _investigator_handoff(investigations)
            + "\nPrior rejected candidate feedback:\n"
            + _candidate_handoff(prior_candidates)
            + "\nPrior rejected verification feedback:\n"
            + _verification_handoff(prior_verifications)
        )
        runtime = AgentRuntime(
            root=workspace,
            registry=_live_worker_registry(),
            model=planner,
            config=AgentConfig(max_steps=28, compact_after=8, candidate_tool_count=90),
            tracer=ctx.tracer,
            parent_session_id=ctx.session_id,
            parent_call_id=ctx.call_id,
            role="repair-worker",
        )
        state = runtime.run(objective)
        final_tests = _quality_output(workspace, run_tests, {"args": ["-q"], "timeout_seconds": 60})
        final_semantic = _quality_output(workspace, semantic_probe, {})
        changes = _workspace_changes(ctx.root, workspace)
        protected_changed_files = _protected_test_paths(changes["changed_files"])
        rejection_reasons = []
        if final_tests.get("returncode") != 0:
            rejection_reasons.append("candidate tests failed")
        if final_semantic.get("ok") is not True:
            rejection_reasons.append("candidate semantic probe failed")
        if not changes["changed_files"]:
            rejection_reasons.append("candidate made no changes")
        if protected_changed_files:
            rejection_reasons.append("candidate modified protected test files")
        return {
            "candidate_id": candidate_id,
            "subagent_session_id": state.session_id,
            "parent_session_id": ctx.session_id,
            "isolated_context": True,
            "isolated_workspace": True,
            "status": state.status,
            "tool_calls": state.total_steps,
            "tests_before": baseline,
            "tests_after": final_tests,
            "semantic_after": final_semantic,
            **changes,
            "protected_changed_files": protected_changed_files,
            "source_changed_files": _source_paths(changes["changed_files"]),
            "rejection_reasons": rejection_reasons,
            "successful": not rejection_reasons,
            "worker_evidence": _compact_evidence(state),
        }


def verify_candidate(ctx: ToolContext) -> dict[str, object]:
    candidate = dict(ctx.args.get("candidate", {}))
    with tempfile.TemporaryDirectory(prefix="repoagent-verifier-") as temporary:
        workspace = Path(temporary) / "workspace"
        _copy_workspace(ctx.root, workspace)
        apply_context = ToolContext(
            root=workspace,
            args={"candidate": candidate},
            artifacts=ctx.artifacts,
            tracer=ctx.tracer,
            session_id=ctx.session_id,
            call_id=ctx.call_id,
        )
        application = apply_candidate(apply_context)
        planner = _live_planner(
            ctx,
            role_instructions=(
                "You are an adversarial repair verifier. A candidate patch is already applied in an "
                "isolated workspace. Attempt to disprove it: run tests, inspect the changed files, "
                "and run static or syntax checks. Do not edit files. Finish only after tests and a "
                "static scan have run. Prefer quality.semantic_probe when it is available; it "
                "runs adversarial behavior checks that can disprove patches which merely satisfy "
                "the visible tests."
            ),
            focus_tool_names=(
                "repo.test_discovery",
                "fs.tree",
                "fs.read_text",
                "code.extract_symbols",
                "code.complexity_estimate",
                "code.format_python_ast",
                "quality.run_tests",
                "quality.run_lint_python",
                "quality.static_scan",
                "quality.semantic_probe",
            ),
            required_tool_counts={
                "quality.run_tests": 1,
                "quality.static_scan": 1,
                "quality.semantic_probe": 1,
            },
            repeat_tool_limits={
                "quality.run_tests": 1,
                "quality.static_scan": 1,
                "quality.semantic_probe": 1,
                "fs.read_text": 3,
            },
            max_tool_calls_before_finish=7,
            use_default_repair_hints=False,
            required_arguments_by_tool={
                "fs.read_text": ("path",),
                "code.extract_symbols": ("path",),
                "code.complexity_estimate": ("path",),
                "code.format_python_ast": ("path",),
            },
        )
        runtime = AgentRuntime(
            root=workspace,
            registry=_live_verifier_registry(),
            model=planner,
            config=AgentConfig(max_steps=12, compact_after=8, candidate_tool_count=90),
            tracer=ctx.tracer,
            parent_session_id=ctx.session_id,
            parent_call_id=ctx.call_id,
            role="verifier",
        )
        state = runtime.run(
            f"Adversarially verify repair candidate {candidate.get('candidate_id', 'unknown')}."
        )
        tests = _quality_output(workspace, run_tests, {"args": ["-q"], "timeout_seconds": 60})
        lint = _quality_output(workspace, run_lint_python, {})
        scan = _quality_output(workspace, static_scan, {})
        semantic = _quality_output(workspace, semantic_probe, {})
        protected_changed_files = _protected_test_paths(candidate.get("changed_files", {}))
        rejection_reasons = []
        if tests.get("returncode") != 0:
            rejection_reasons.append("verification tests failed")
        if lint.get("ok") is not True:
            rejection_reasons.append("verification lint failed")
        if int(scan.get("count", 0)) != 0:
            rejection_reasons.append("verification static scan found issues")
        if semantic.get("ok") is not True:
            rejection_reasons.append("verification semantic probe failed")
        if protected_changed_files:
            rejection_reasons.append("candidate modified protected test files")
        approved = (
            tests.get("returncode") == 0
            and lint.get("ok") is True
            and int(scan.get("count", 0)) == 0
            and semantic.get("ok") is True
            and not protected_changed_files
        )
        return {
            "candidate_id": candidate.get("candidate_id"),
            "subagent_session_id": state.session_id,
            "parent_session_id": ctx.session_id,
            "isolated_context": True,
            "isolated_workspace": True,
            "status": state.status,
            "tool_calls": state.total_steps,
            "application": application,
            "tests": tests,
            "lint": lint,
            "static_scan": scan,
            "semantic_probe": semantic,
            "protected_changed_files": protected_changed_files,
            "rejection_reasons": rejection_reasons,
            "approved": approved,
            "verifier_evidence": _compact_evidence(state),
        }


def impact_analysis(ctx: ToolContext) -> dict[str, object]:
    scoped = _scoped_registry()
    paths = list(ctx.args.get("paths", []))
    return {
        "isolated_context": True,
        "scoped_tool_count": len(scoped.all()),
        "paths": paths,
        "impact": [
            {"path": str(path), "risk": "unknown", "reason": "Impact planner cut for demo scope"}
            for path in paths
        ],
    }


def _collect_findings(state) -> list[dict[str, object]]:
    findings: list[dict[str, object]] = []
    for observation in state.observations:
        output = observation.result.output
        if observation.call.name == "code.detect_secrets":
            for item in output.get("findings", []):
                findings.append(
                    {
                        "severity": "high",
                        "confidence": 0.8,
                        "path": item.get("path"),
                        "line": item.get("line"),
                        "message": "Secret-like string requires human review.",
                    }
                )
        if observation.call.name == "quality.static_scan":
            for item in output.get("findings", []):
                findings.append(
                    {
                        "severity": "medium",
                        "confidence": 0.65,
                        "path": item.get("path"),
                        "line": item.get("line"),
                        "message": f"Risky pattern `{item.get('marker')}` should be reviewed.",
                    }
                )
        if observation.call.name == "code.find_todos":
            for item in output.get("todos", [])[:5]:
                findings.append(
                    {
                        "severity": "low",
                        "confidence": 0.6,
                        "path": item.get("path"),
                        "line": item.get("line"),
                        "message": item.get("text", "TODO marker found."),
                    }
                )
    if not findings:
        findings.append(
            {
                "severity": "low",
                "confidence": 0.5,
                "path": "",
                "message": "No focused review findings surfaced by the subagent.",
            }
        )
    return findings


def _live_planner(
    ctx: ToolContext,
    *,
    role_instructions: str,
    focus_tool_names: tuple[str, ...],
    required_tool_counts: dict[str, int],
    repeat_tool_limits: dict[str, int],
    max_tool_calls_before_finish: int,
    required_arguments_by_tool: dict[str, tuple[str, ...]],
    repeat_tool_prerequisites: dict[str, tuple[str, ...]] | None = None,
    use_default_repair_hints: bool = False,
    mutation_tool_names: tuple[str, ...] = (),
    pre_mutation_required_tools: tuple[str, ...] = (),
    max_evidence_steps_before_mutation: int | None = None,
    fallback_after_repair_failures: int | None = None,
    post_mutation_tool_names: tuple[str, ...] = (),
    finish_after_successful_post_mutation_validation: bool = False,
    post_mutation_success_tool_names: tuple[str, ...] = ("quality.run_tests",),
    protect_test_files_from_mutation: bool = False,
    require_source_read_before_mutation: bool = False,
    require_imported_source_read_before_mutation: bool = False,
) -> OpenAICompatiblePlanner:
    return OpenAICompatiblePlanner(
        model=str(ctx.args.get("model", "qwen2.5-coder:7b")),
        fallback_model=(
            str(ctx.args["fallback_model"])
            if ctx.args.get("fallback_model")
            else None
        ),
        fallback_after_repair_failures=fallback_after_repair_failures,
        base_url=str(ctx.args.get("base_url", "http://localhost:11434/v1")),
        timeout_seconds=float(ctx.args.get("timeout_seconds", 180)),
        max_tokens=int(ctx.args.get("max_tokens", 256)),
        max_selection_attempts=6,
        focus_tool_names=focus_tool_names,
        role_instructions=role_instructions,
        required_tool_counts_before_finish=required_tool_counts,
        repeat_tool_limits=repeat_tool_limits,
        max_tool_calls_before_finish=max_tool_calls_before_finish,
        required_arguments_by_tool=required_arguments_by_tool,
        repeat_tool_prerequisites=repeat_tool_prerequisites or {},
        use_default_repair_hints=use_default_repair_hints,
        mutation_tool_names=mutation_tool_names,
        pre_mutation_required_tools=pre_mutation_required_tools,
        max_evidence_steps_before_mutation=max_evidence_steps_before_mutation,
        post_mutation_tool_names=post_mutation_tool_names,
        finish_after_successful_post_mutation_validation=finish_after_successful_post_mutation_validation,
        post_mutation_success_tool_names=post_mutation_success_tool_names,
        protect_test_files_from_mutation=protect_test_files_from_mutation,
        require_source_read_before_mutation=require_source_read_before_mutation,
        require_imported_source_read_before_mutation=require_imported_source_read_before_mutation,
        allow_repeated_tools=("quality.run_tests", "fs.read_text", *mutation_tool_names),
    )


def _live_investigator_registry() -> ToolRegistry:
    from repoagent.tools import build_registry

    return build_registry(include_subagents=False).scoped(
        names=[
            "repo.detect",
            "repo.test_discovery",
            "repo.language_profile",
            "fs.tree",
            "fs.read_text",
            "fs.search_text",
            "code.api_surface",
            "code.import_graph",
            "code.repair_context",
            "code.summarize_file",
            "code.extract_symbols",
            "code.complexity_estimate",
            "code.find_todos",
            "quality.run_tests",
            "quality.run_lint_python",
            "quality.static_scan",
            "report.emit_artifact",
        ]
    )


def _live_worker_registry() -> ToolRegistry:
    from repoagent.tools import build_registry

    return build_registry(include_subagents=False).scoped(
        names=[
            "repo.detect",
            "repo.test_discovery",
            "fs.tree",
            "fs.read_text",
            "fs.search_text",
            "fs.write_text",
            "code.api_surface",
            "code.import_graph",
            "code.repair_context",
            "code.summarize_file",
            "code.extract_symbols",
            "code.complexity_estimate",
            "code.find_todos",
            "code.format_python_ast",
            "quality.run_tests",
            "quality.run_lint_python",
            "quality.semantic_probe",
            "patch.snapshot_file",
            "patch.replace_function_body",
            "patch.diff_file",
        ]
    )


def _live_verifier_registry() -> ToolRegistry:
    from repoagent.tools import build_registry

    return build_registry(include_subagents=False).scoped(
        names=[
            "repo.test_discovery",
            "fs.tree",
            "fs.read_text",
            "code.extract_symbols",
            "code.complexity_estimate",
            "code.format_python_ast",
            "quality.run_tests",
            "quality.run_lint_python",
            "quality.static_scan",
            "quality.semantic_probe",
        ]
    )


def _copy_workspace(source: Path, destination: Path) -> None:
    shutil.copytree(
        source,
        destination,
        ignore=shutil.ignore_patterns(".git", ".repoagent", "__pycache__", ".pytest_cache", ".venv"),
    )


def _quality_output(root: Path, handler, args: dict[str, object]) -> dict[str, object]:
    context = ToolContext(
        root=root,
        args=args,
        artifacts=ArtifactStore(),
        tracer=JsonlTracer(),
        session_id="quality-probe",
    )
    return handler(context)


def _outputs_for(state, tool_name: str) -> list[dict[str, object]]:
    return [
        state.outputs_by_result_id[result_id]
        for result_id in state.result_ids_by_tool.get(tool_name, [])
        if result_id in state.outputs_by_result_id
    ]


def _latest_output(state, tool_name: str) -> dict[str, object]:
    outputs = _outputs_for(state, tool_name)
    return outputs[-1] if outputs else {}


def _compact_evidence(state) -> list[dict[str, object]]:
    return [
        {
            "step": observation.step,
            "tool": observation.call.name,
            "ok": observation.result.ok,
            "reason": observation.call.reason,
            "output": _bounded_output(observation.result.output),
        }
        for observation in state.observations[-10:]
    ]


def _investigator_handoff(investigations: list[object]) -> str:
    summaries = []
    for raw in investigations[:4]:
        if not isinstance(raw, dict):
            continue
        tests = raw.get("tests", {})
        if not isinstance(tests, dict):
            tests = {}
        evidence = raw.get("evidence", [])
        summaries.append(
            {
                "status": raw.get("status"),
                "tool_calls": raw.get("tool_calls"),
                "files_read": list(raw.get("files_read", []))[:8],
                "test_returncode": tests.get("returncode"),
                "test_failure_tail": str(tests.get("stdout_tail", ""))[-1200:],
                "evidence": [
                    {
                        "tool": item.get("tool"),
                        "ok": item.get("ok"),
                        "reason": item.get("reason"),
                    }
                    for item in evidence[-6:]
                    if isinstance(item, dict)
                ],
            }
        )
    return json.dumps(summaries, default=str, sort_keys=True)[:3500]


def _candidate_handoff(candidates: list[object]) -> str:
    summaries = []
    for raw in candidates[-4:]:
        if not isinstance(raw, dict):
            continue
        semantic = raw.get("semantic_after", {})
        if not isinstance(semantic, dict):
            semantic = {}
        semantic_contracts = semantic.get("contracts", [])
        if not isinstance(semantic_contracts, list):
            semantic_contracts = []
        semantic_failures = semantic.get("failures", [])
        if not isinstance(semantic_failures, list):
            semantic_failures = []
        tests = raw.get("tests_after", {})
        if not isinstance(tests, dict):
            tests = {}
        changed_files = raw.get("changed_files", {})
        if isinstance(changed_files, dict):
            changed_file_names = sorted(str(path) for path in changed_files)[:8]
        else:
            changed_file_names = []
        summaries.append(
            {
                "candidate_id": raw.get("candidate_id"),
                "successful": raw.get("successful"),
                "rejection_reasons": list(raw.get("rejection_reasons", []))[:8],
                "changed_files": changed_file_names,
                "test_returncode": tests.get("returncode"),
                "semantic_ok": semantic.get("ok"),
                "semantic_contracts": semantic_contracts[:6],
                "semantic_failures": semantic_failures[:6],
            }
        )
    return json.dumps(summaries, default=str, sort_keys=True)[:3500]


def _verification_handoff(verifications: list[object]) -> str:
    summaries = []
    for raw in verifications[-4:]:
        if not isinstance(raw, dict):
            continue
        semantic = raw.get("semantic_probe", {})
        if not isinstance(semantic, dict):
            semantic = {}
        semantic_contracts = semantic.get("contracts", [])
        if not isinstance(semantic_contracts, list):
            semantic_contracts = []
        semantic_failures = semantic.get("failures", [])
        if not isinstance(semantic_failures, list):
            semantic_failures = []
        tests = raw.get("tests", {})
        if not isinstance(tests, dict):
            tests = {}
        summaries.append(
            {
                "candidate_id": raw.get("candidate_id"),
                "approved": raw.get("approved"),
                "rejection_reasons": list(raw.get("rejection_reasons", []))[:8],
                "test_returncode": tests.get("returncode"),
                "semantic_ok": semantic.get("ok"),
                "semantic_contracts": semantic_contracts[:6],
                "semantic_failures": semantic_failures[:6],
            }
        )
    return json.dumps(summaries, default=str, sort_keys=True)[:3500]


def _bounded_output(output: dict[str, object], *, limit: int = 1400) -> dict[str, object]:
    encoded = json.dumps(output, default=str, sort_keys=True)
    if len(encoded) <= limit:
        return output
    return {"truncated": True, "json_prefix": encoded[:limit]}


def _workspace_changes(source: Path, workspace: Path) -> dict[str, object]:
    source_files = {relpath(source, path): path for path in text_files(source, limit=2000)}
    workspace_files = {relpath(workspace, path): path for path in text_files(workspace, limit=2000)}
    changed_files: dict[str, str] = {}
    original_hashes: dict[str, str] = {}
    diffs = []
    patch_lines = 0
    for relative in sorted(set(source_files) | set(workspace_files)):
        before_path = source_files.get(relative)
        after_path = workspace_files.get(relative)
        before = read_text_lossy(before_path) if before_path else ""
        after = read_text_lossy(after_path) if after_path else ""
        if before == after:
            continue
        changed_files[relative] = after
        if before_path:
            original_hashes[relative] = sha256_file(before_path)
        diff = "\n".join(
            difflib.unified_diff(
                before.splitlines(),
                after.splitlines(),
                fromfile=f"a/{relative}",
                tofile=f"b/{relative}",
                lineterm="",
            )
        )
        diffs.append(diff)
        patch_lines += sum(1 for line in diff.splitlines() if line.startswith(("+", "-")) and not line.startswith(("+++", "---")))
    return {
        "changed_files": changed_files,
        "original_hashes": original_hashes,
        "diff": "\n".join(diffs),
        "patch_lines": patch_lines,
    }


def _protected_test_paths(changed_files: object) -> list[str]:
    if not isinstance(changed_files, dict):
        return []
    return sorted(path for path in changed_files if _is_test_path(path))


def _source_paths(changed_files: object) -> list[str]:
    if not isinstance(changed_files, dict):
        return []
    return sorted(path for path in changed_files if _is_source_path(path))


def _is_source_path(path: object) -> bool:
    if not path or _is_test_path(path):
        return False
    normalized = str(path).replace("\\", "/").lower()
    return any(
        normalized.endswith(suffix)
        for suffix in (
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
        )
    )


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
