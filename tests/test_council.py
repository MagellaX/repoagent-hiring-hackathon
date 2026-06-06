from pathlib import Path

import pytest

from repoagent.artifacts import ArtifactStore
from repoagent.errors import ErrorPayload, ToolValidationError
from repoagent.models import OpenAICompatiblePlanner, RepairCouncilPlanner
from repoagent.observability import JsonlTracer
from repoagent.schema import AgentState, Observation, ToolCall, ToolManifestEntry, ToolResult
from repoagent.tools.base import ToolContext, sha256_file
from repoagent.tools.council import audit_decision, rank_candidates
from repoagent.tools.patching import apply_candidate
from repoagent.tools.reporting import build_council


def _context(tmp_path: Path, args: dict) -> ToolContext:
    return ToolContext(
        root=tmp_path,
        args=args,
        artifacts=ArtifactStore(),
        tracer=JsonlTracer(),
        session_id="test",
    )


def _manifest(name: str) -> ToolManifestEntry:
    namespace = name.split(".", 1)[0]
    return ToolManifestEntry(
        name=name,
        namespace=namespace,
        description=f"{name} test manifest",
        input_schema={"type": "object", "properties": {}},
        output_schema={"type": "object"},
    )


def _record(
    state: AgentState,
    *,
    step: int,
    tool: str,
    result_id: str,
    output: dict[str, object],
) -> None:
    state.result_ids_by_tool.setdefault(tool, []).append(result_id)
    state.outputs_by_result_id[result_id] = output
    state.observations.append(
        Observation(
            call=ToolCall(tool, {}),
            result=ToolResult(
                tool_name=tool,
                output=output,
                call_id=f"call-{result_id}",
                result_id=result_id,
            ),
            step=step,
        )
    )
    state.total_steps = max(state.total_steps, step)


def test_council_ranks_audits_and_applies_verified_candidate(tmp_path: Path):
    target = tmp_path / "module.py"
    target.write_text("def value():\n    return 'broken'\n", encoding="utf-8")
    original_hash = sha256_file(target)
    winner = {
        "candidate_id": "winner",
        "changed_files": {"module.py": "def value():\n    return 'fixed'\n"},
        "original_hashes": {"module.py": original_hash},
        "tests_after": {"returncode": 0},
        "patch_lines": 2,
        "diff": "- broken\n+ fixed",
    }
    loser = {
        "candidate_id": "loser",
        "changed_files": {},
        "original_hashes": {},
        "tests_after": {"returncode": 1},
        "patch_lines": 0,
    }
    decision = rank_candidates(
        _context(
            tmp_path,
            {
                "candidates": [loser, winner],
                "verifications": [
                    {"candidate_id": "loser", "approved": False},
                    {"candidate_id": "winner", "approved": True},
                ],
            },
        )
    )
    audit = audit_decision(_context(tmp_path, {"decision": decision}))
    applied = apply_candidate(_context(tmp_path, {"candidate": audit["candidate"]}))

    assert decision["selected_candidate_id"] == "winner"
    assert audit["approved"] is True
    assert applied["changed_file_count"] == 1
    assert "fixed" in target.read_text(encoding="utf-8")


def test_council_rejects_test_edit_candidates(tmp_path: Path):
    test_file = tmp_path / "test_module.py"
    test_file.write_text("def test_value():\n    assert value() == 'fixed'\n", encoding="utf-8")
    original_hash = sha256_file(test_file)
    candidate = {
        "candidate_id": "test-editor",
        "changed_files": {"test_module.py": "def test_value():\n    assert value() == 'broken'\n"},
        "original_hashes": {"test_module.py": original_hash},
        "tests_after": {"returncode": 0},
        "successful": True,
        "patch_lines": 2,
    }

    decision = rank_candidates(
        _context(
            tmp_path,
            {
                "candidates": [candidate],
                "verifications": [{"candidate_id": "test-editor", "approved": True}],
            },
        )
    )
    audit = audit_decision(_context(tmp_path, {"decision": decision}))

    assert audit["approved"] is False
    assert audit["checks"]["candidate_left_tests_unchanged"] is False
    with pytest.raises(ToolValidationError, match="protected test files"):
        apply_candidate(_context(tmp_path, {"candidate": candidate}))


def test_council_report_removes_trailing_whitespace_from_patch(tmp_path: Path):
    report = build_council(
        _context(
            tmp_path,
            {
                "baseline": {"returncode": 1},
                "final_tests": {"returncode": 0},
                "decision": {
                    "selected_candidate_id": "winner",
                    "selected_candidate": {"diff": "--- a/module.py\n+++ b/module.py\n \n+fixed  "},
                    "scoreboard": [],
                },
                "audit": {"approved": True, "checks": {}},
                "investigators": [],
                "candidates": [],
                "verifications": [],
            },
        )
    )

    assert not any(line.endswith(" ") for line in report["markdown"].splitlines())


def test_council_routes_delegates_to_role_model(tmp_path: Path):
    planner = RepairCouncilPlanner(
        model="lead-model",
        delegate_model="fast-worker-model",
        delegate_max_tokens=144,
    )
    state = AgentState(objective="repair without hints", root=tmp_path)

    arguments = planner._complete_repair_arguments(state, "subagent.investigate_failure", {})

    assert arguments["model"] == "fast-worker-model"
    assert arguments["max_tokens"] == 144


def test_council_sanitizes_model_supplied_fallbacks(tmp_path: Path):
    planner = RepairCouncilPlanner(model="local-lead", delegate_model="local-worker")
    state = AgentState(objective="repair without hints", root=tmp_path)
    state.result_ids_by_tool["subagent.repair_candidate"] = ["failed-candidate"]
    state.outputs_by_result_id["failed-candidate"] = {"successful": False}

    arguments = planner._complete_repair_arguments(
        state,
        "subagent.repair_candidate",
        {
            "model": "gpt-4",
            "base_url": "https://api.openai.com/v1",
            "fallback_model": "gpt-3.5-turbo-instruct",
            "timeout_seconds": 20,
        },
    )

    assert arguments["model"] == "local-worker"
    assert arguments["fallback_model"] == "local-lead"
    assert arguments["base_url"] == planner.base_url
    assert arguments["prior_candidates"] == [{"$ref": {"id": "failed-candidate"}}]


def test_council_planner_progress_guard_accepts_completed_arguments(tmp_path: Path):
    planner = RepairCouncilPlanner()
    state = AgentState(objective="repair without hints", root=tmp_path)

    assert planner._repair_progress_error(state, "repo.test_discovery", {}) is None


def test_council_counts_only_outcome_successful_candidates(tmp_path: Path):
    planner = RepairCouncilPlanner()
    state = AgentState(objective="repair without hints", root=tmp_path)
    state.result_ids_by_tool["subagent.repair_candidate"] = ["failed", "passed"]
    state.outputs_by_result_id["failed"] = {"successful": False}
    state.outputs_by_result_id["passed"] = {"successful": True}

    assert planner._observed_required_count(state, "subagent.repair_candidate") == 1


def test_council_retry_budget_survives_three_failed_candidates(tmp_path: Path):
    planner = RepairCouncilPlanner()
    state = AgentState(objective="repair without hints", root=tmp_path)
    state.result_ids_by_tool["subagent.repair_candidate"] = [
        "failed_one",
        "failed_two",
        "failed_three",
        "passed",
    ]
    for result_id in state.result_ids_by_tool["subagent.repair_candidate"]:
        state.outputs_by_result_id[result_id] = {
            "successful": result_id == "passed"
        }

    assert planner._is_unhelpful_repeat(state, "subagent.repair_candidate") is False


def _seed_council_parent_evidence(state: AgentState) -> None:
    state.result_ids_by_tool.update(
        {
            "plan.create": ["plan"],
            "repo.detect": ["repo"],
            "fs.tree": ["tree"],
            "repo.test_discovery": ["tests"],
            "repo.language_profile": ["languages"],
            "repo.dependency_files": ["deps"],
            "repo.risk_hotspots": ["hotspots"],
            "code.api_surface": ["api"],
            "quality.static_scan": ["scan"],
            "quality.run_tests": ["baseline"],
            "subagent.investigate_failure": ["investigator-one", "investigator-two"],
        }
    )


def test_council_ladder_ranks_after_one_approved_verified_candidate(tmp_path: Path):
    planner = RepairCouncilPlanner()
    state = AgentState(objective="repair without hints", root=tmp_path)
    _seed_council_parent_evidence(state)
    state.result_ids_by_tool["subagent.repair_candidate"] = ["candidate-one"]
    state.outputs_by_result_id["candidate-one"] = {
        "candidate_id": "candidate-one",
        "successful": True,
    }
    state.result_ids_by_tool["subagent.verify_candidate"] = ["verification-one"]
    state.outputs_by_result_id["verification-one"] = {
        "candidate_id": "candidate-one",
        "approved": True,
    }

    assert planner._repair_stage_tool_names(state) == ("council.rank_candidates",)
    assert planner._repair_progress_error(state, "council.rank_candidates") is None


def test_council_ladder_retries_candidate_after_rejected_verification(tmp_path: Path):
    planner = RepairCouncilPlanner()
    state = AgentState(objective="repair without hints", root=tmp_path)
    _seed_council_parent_evidence(state)
    state.result_ids_by_tool["subagent.repair_candidate"] = ["candidate-one"]
    state.outputs_by_result_id["candidate-one"] = {
        "candidate_id": "candidate-one",
        "successful": True,
    }
    state.result_ids_by_tool["subagent.verify_candidate"] = ["verification-one"]
    state.outputs_by_result_id["verification-one"] = {
        "candidate_id": "candidate-one",
        "approved": False,
    }

    assert planner._repair_stage_tool_names(state) == ("subagent.repair_candidate",)
    assert planner._repair_progress_error(state, "council.rank_candidates") is not None


def test_council_passes_rejected_verifier_feedback_to_next_worker(tmp_path: Path):
    planner = RepairCouncilPlanner()
    state = AgentState(objective="repair without hints", root=tmp_path)
    _seed_council_parent_evidence(state)
    state.result_ids_by_tool["subagent.verify_candidate"] = ["verification-one"]
    state.outputs_by_result_id["verification-one"] = {
        "candidate_id": "candidate-one",
        "approved": False,
        "rejection_reasons": ["verification semantic probe failed"],
    }

    args = planner._complete_repair_arguments(state, "subagent.repair_candidate", {})

    assert args["investigations"] == [
        {"$ref": {"id": "investigator-one"}},
        {"$ref": {"id": "investigator-two"}},
    ]
    assert args["prior_verifications"] == [{"$ref": {"id": "verification-one"}}]


def test_council_auto_advances_unambiguous_post_verification_gate(tmp_path: Path):
    planner = RepairCouncilPlanner()
    state = AgentState(objective="repair without hints", root=tmp_path)
    _seed_council_parent_evidence(state)
    state.result_ids_by_tool["subagent.repair_candidate"] = ["candidate-one"]
    state.outputs_by_result_id["candidate-one"] = {
        "candidate_id": "candidate-one",
        "successful": True,
    }
    state.result_ids_by_tool["subagent.verify_candidate"] = ["verification-one"]
    state.outputs_by_result_id["verification-one"] = {
        "candidate_id": "candidate-one",
        "approved": True,
    }
    state.result_ids_by_tool["council.rank_candidates"] = ["decision"]

    call = planner.next_call(state, [_manifest("council.audit_decision")])
    trace_events = planner.consume_trace_events()

    assert call is not None
    assert call.name == "council.audit_decision"
    assert call.arguments == {"decision": {"$ref": {"id": "decision"}}}
    assert trace_events[0]["attempt"] == 0
    assert "Auto-advance" in str(trace_events[0]["reason"])


def test_council_does_not_auto_advance_initial_baseline_tests(tmp_path: Path):
    planner = RepairCouncilPlanner()
    state = AgentState(objective="repair without hints", root=tmp_path)
    _seed_council_parent_evidence(state)
    state.result_ids_by_tool.pop("quality.run_tests")

    call = planner._automatic_stage_call(state, [_manifest("quality.run_tests")])

    assert call is None


def test_council_forces_parent_test_gate_immediately_after_apply(tmp_path: Path):
    planner = RepairCouncilPlanner()
    state = AgentState(objective="repair without hints", root=tmp_path)
    state.result_ids_by_tool["quality.run_tests"] = ["baseline"]
    state.result_ids_by_tool["patch.apply_candidate"] = ["applied"]

    assert planner._repair_progress_error(state, "quality.run_tests") is None
    assert planner._repair_progress_error(state, "repo.dependency_files") is not None
    assert planner._repair_progress_error(state, "quality.run_lint_python") is not None

    state.result_ids_by_tool["quality.run_tests"].append("final")
    assert planner._repair_progress_error(state, "repo.dependency_files") is None


def test_council_progress_hint_advances_past_written_report_to_missing_gates(tmp_path: Path):
    planner = RepairCouncilPlanner()
    state = AgentState(objective="repair without hints", root=tmp_path)
    state.result_ids_by_tool.update(
        {
            "subagent.repair_candidate": ["candidate-one"],
            "subagent.verify_candidate": ["verification-one"],
            "council.rank_candidates": ["decision"],
            "council.audit_decision": ["audit"],
            "patch.apply_candidate": ["applied"],
            "quality.run_tests": ["baseline", "final"],
            "report.build_council": ["report"],
            "report.write_markdown": ["written"],
        }
    )
    state.outputs_by_result_id.update(
        {
            "candidate-one": {"successful": True},
            "verification-one": {"approved": True},
            "audit": {"approved": True},
        }
    )

    assert planner._repair_progress_hints(state) == [
        "Run final parent lint after the candidate passed parent tests."
    ]
    assert planner._is_unhelpful_repeat(state, "council.audit_decision") is True

    state.result_ids_by_tool["quality.run_lint_python"] = ["lint"]
    assert planner._repair_progress_hints(state) == [
        "Inventory parent dependency manifests before closing the session."
    ]


def test_worker_bounds_analysis_before_mutation(tmp_path: Path):
    planner = OpenAICompatiblePlanner(
        mutation_tool_names=("patch.replace_function_body", "fs.write_text"),
        pre_mutation_required_tools=("quality.run_tests", "fs.read_text"),
        max_evidence_steps_before_mutation=7,
    )
    state = AgentState(objective="repair failing tests", root=tmp_path, total_steps=7)
    state.result_ids_by_tool["quality.run_tests"] = ["tests"]
    state.result_ids_by_tool["fs.read_text"] = ["source"]

    assert planner._repair_progress_error(state, "code.api_surface") is not None
    assert planner._repair_progress_error(state, "patch.replace_function_body") is None


def test_worker_reopens_mutation_after_failed_outcome(tmp_path: Path):
    planner = OpenAICompatiblePlanner(
        mutation_tool_names=("patch.replace_function_body", "fs.write_text"),
        post_mutation_tool_names=("quality.run_tests", "quality.run_lint_python"),
    )
    state = AgentState(objective="repair failing tests", root=tmp_path)
    state.result_ids_by_tool["quality.run_tests"] = ["baseline", "failed_after"]
    state.result_ids_by_tool["fs.write_text"] = ["mutation_one"]
    state.outputs_by_result_id["failed_after"] = {"returncode": 1}

    assert planner._repair_progress_error(state, "quality.run_lint_python") is not None
    assert planner._repair_progress_error(state, "quality.run_tests") is not None
    assert planner._repair_progress_error(state, "fs.write_text") is None

    state.result_ids_by_tool["patch.replace_function_body"] = ["mutation_two"]
    assert planner._repair_progress_error(state, "quality.run_tests") is None


def test_worker_finishes_after_changed_patch_green_tests_and_lint(tmp_path: Path):
    planner = OpenAICompatiblePlanner(
        mutation_tool_names=("patch.replace_function_body", "fs.write_text"),
        finish_after_successful_post_mutation_validation=True,
        post_mutation_success_tool_names=("quality.run_tests", "quality.run_lint_python"),
        required_tool_counts_before_finish={
            "quality.run_tests": 1,
            "fs.read_text": 1,
        },
    )
    state = AgentState(objective="repair failing tests", root=tmp_path, total_steps=5)
    state.result_ids_by_tool["quality.run_tests"] = ["baseline", "after"]
    state.outputs_by_result_id["baseline"] = {"returncode": 1}
    state.outputs_by_result_id["after"] = {"returncode": 0}
    state.result_ids_by_tool["fs.read_text"] = ["source"]
    state.result_ids_by_tool["patch.replace_function_body"] = ["mutation"]
    state.outputs_by_result_id["mutation"] = {"changed": True}
    state.result_ids_by_tool["quality.run_lint_python"] = ["lint"]
    state.outputs_by_result_id["lint"] = {"ok": True}

    call = planner.next_call(state, [_manifest("quality.run_tests")])
    trace = planner.consume_trace_events()

    assert call is None
    assert trace[-1]["finish"] is True
    assert "post-mutation validation succeeded" in str(trace[-1]["reason"])


def test_worker_success_finish_waits_for_lint_and_green_tests(tmp_path: Path):
    planner = OpenAICompatiblePlanner(
        mutation_tool_names=("fs.write_text",),
        post_mutation_tool_names=(
            "quality.run_tests",
            "quality.run_lint_python",
            "quality.semantic_probe",
        ),
        finish_after_successful_post_mutation_validation=True,
        post_mutation_success_tool_names=("quality.run_tests", "quality.run_lint_python"),
    )
    state = AgentState(objective="repair failing tests", root=tmp_path)
    state.result_ids_by_tool["quality.run_tests"] = ["baseline", "failed_after"]
    state.outputs_by_result_id["baseline"] = {"returncode": 1}
    state.outputs_by_result_id["failed_after"] = {"returncode": 1}
    state.result_ids_by_tool["fs.write_text"] = ["mutation"]
    state.outputs_by_result_id["mutation"] = {"changed": True}

    assert planner._should_finish_after_successful_post_mutation(state) is False

    state.outputs_by_result_id["failed_after"] = {"returncode": 0}
    assert planner._should_finish_after_successful_post_mutation(state) is False

    state.result_ids_by_tool["quality.run_lint_python"] = ["lint"]
    state.outputs_by_result_id["lint"] = {"ok": True}
    assert planner._should_finish_after_successful_post_mutation(state) is True


def test_worker_success_finish_requires_semantic_probe_after_latest_mutation(tmp_path: Path):
    planner = OpenAICompatiblePlanner(
        mutation_tool_names=("fs.write_text",),
        post_mutation_tool_names=(
            "quality.run_tests",
            "quality.run_lint_python",
            "quality.semantic_probe",
        ),
        finish_after_successful_post_mutation_validation=True,
        post_mutation_success_tool_names=(
            "quality.run_tests",
            "quality.run_lint_python",
            "quality.semantic_probe",
        ),
    )
    state = AgentState(objective="repair failing tests", root=tmp_path)
    _record(state, step=1, tool="quality.run_tests", result_id="baseline", output={"returncode": 1})
    _record(state, step=2, tool="fs.write_text", result_id="mutation-one", output={"changed": True})
    _record(state, step=3, tool="quality.run_tests", result_id="after-one", output={"returncode": 0})
    _record(state, step=4, tool="quality.run_lint_python", result_id="lint-one", output={"ok": True})
    _record(state, step=5, tool="quality.semantic_probe", result_id="semantic-one", output={"ok": True})

    assert planner._should_finish_after_successful_post_mutation(state) is True

    _record(state, step=6, tool="fs.write_text", result_id="mutation-two", output={"changed": True})
    _record(state, step=7, tool="quality.run_tests", result_id="after-two", output={"returncode": 0})
    _record(state, step=8, tool="quality.run_lint_python", result_id="lint-two", output={"ok": True})

    assert planner._should_finish_after_successful_post_mutation(state) is False

    _record(state, step=9, tool="quality.semantic_probe", result_id="semantic-two", output={"ok": False})

    assert planner._should_finish_after_successful_post_mutation(state) is False
    assert planner._repair_progress_error(state, "quality.run_tests") is not None
    assert planner._repair_progress_error(
        state,
        "fs.write_text",
        {"path": "module.py", "text": "fixed"},
    ) is None

    _record(state, step=10, tool="fs.write_text", result_id="mutation-three", output={"changed": True})
    _record(state, step=11, tool="quality.run_tests", result_id="after-three", output={"returncode": 0})
    _record(state, step=12, tool="quality.run_lint_python", result_id="lint-three", output={"ok": True})
    _record(state, step=13, tool="quality.semantic_probe", result_id="semantic-three", output={"ok": True})

    assert planner._should_finish_after_successful_post_mutation(state) is True


def test_worker_semantic_failure_creates_counterexample_hint_and_escalates(tmp_path: Path):
    planner = OpenAICompatiblePlanner(
        model="fast-worker",
        fallback_model="strong-worker",
        fallback_after_repair_failures=1,
        mutation_tool_names=("fs.write_text",),
        post_mutation_tool_names=(
            "quality.run_tests",
            "quality.run_lint_python",
            "quality.semantic_probe",
        ),
        finish_after_successful_post_mutation_validation=True,
        post_mutation_success_tool_names=(
            "quality.run_tests",
            "quality.run_lint_python",
            "quality.semantic_probe",
        ),
    )
    state = AgentState(objective="repair failing tests", root=tmp_path)
    _record(state, step=1, tool="quality.run_tests", result_id="baseline", output={"returncode": 1})
    _record(state, step=2, tool="fs.write_text", result_id="mutation", output={"changed": True})
    _record(state, step=3, tool="quality.run_tests", result_id="after", output={"returncode": 0})
    _record(state, step=4, tool="quality.run_lint_python", result_id="lint", output={"ok": True})
    _record(
        state,
        step=5,
        tool="quality.semantic_probe",
        result_id="semantic",
        output={
            "ok": False,
            "contracts": [
                {
                    "probe": "money.cents_decimal_half_up",
                    "contract": "convert decimal strings with exact ROUND_HALF_UP",
                }
            ],
            "failures": [
                {
                    "probe": "money.cents_decimal_half_up",
                    "value": "10.015",
                    "expected": 1002,
                    "actual": 1001,
                }
            ],
        },
    )

    hints = " ".join(planner._repair_progress_hints(state))

    assert "Latest failed outcome details" in hints
    assert "money.cents_decimal_half_up" in hints
    assert "10.015" in hints
    assert "ROUND_HALF_UP" in hints
    assert planner._request_model(state, attempt=1) == "strong-worker"


def test_worker_noop_mutation_does_not_advance_repair_stage(tmp_path: Path):
    planner = OpenAICompatiblePlanner(
        mutation_tool_names=("fs.write_text",),
        pre_mutation_required_tools=("quality.run_tests", "fs.read_text"),
        max_evidence_steps_before_mutation=7,
    )
    state = AgentState(objective="repair failing tests", root=tmp_path, total_steps=8)
    state.result_ids_by_tool["quality.run_tests"] = ["baseline"]
    state.result_ids_by_tool["fs.read_text"] = ["source"]
    state.result_ids_by_tool["fs.write_text"] = ["noop"]
    state.outputs_by_result_id["noop"] = {"changed": False}

    assert planner._effective_mutation_count(state) == 0
    assert planner._repair_progress_error(state, "code.api_surface") is not None
    assert planner._repair_progress_error(state, "fs.write_text") is None


def test_worker_requires_source_read_and_protects_tests_before_mutation(tmp_path: Path):
    planner = OpenAICompatiblePlanner(
        mutation_tool_names=("fs.write_text",),
        require_source_read_before_mutation=True,
        protect_test_files_from_mutation=True,
    )
    state = AgentState(objective="repair failing tests", root=tmp_path)
    state.result_ids_by_tool["quality.run_tests"] = ["baseline"]
    state.result_ids_by_tool["fs.read_text"] = ["test_read"]
    state.outputs_by_result_id["test_read"] = {"path": "test_receipt.py"}

    assert (
        planner._repair_progress_error(
            state,
            "fs.read_text",
            {"path": "test_receipt.py"},
        )
        == "test evidence is already read; read a non-test implementation source file next"
    )
    assert (
        planner._repair_progress_error(state, "fs.write_text", {"path": "receipt.py", "text": ""})
        == "read a non-test implementation source file before mutating code"
    )
    state.total_steps = 9
    assert planner._repair_progress_error(state, "fs.read_text", {"path": "receipt.py"}) is None

    state.result_ids_by_tool["fs.read_text"].append("source_read")
    state.outputs_by_result_id["source_read"] = {"path": "receipt.py"}
    assert (
        planner._repair_progress_error(
            state,
            "fs.write_text",
            {"path": "test_receipt.py", "text": ""},
        )
        == "test files are protected evidence; repair implementation files instead"
    )
    assert planner._repair_progress_error(state, "fs.write_text", {"path": "receipt.py", "text": ""}) is None


def test_worker_follows_import_graph_before_mutation(tmp_path: Path):
    planner = OpenAICompatiblePlanner(
        mutation_tool_names=("fs.write_text",),
        require_imported_source_read_before_mutation=True,
    )
    state = AgentState(objective="repair failing tests", root=tmp_path)
    state.result_ids_by_tool["fs.read_text"] = ["receipt_read"]
    state.outputs_by_result_id["receipt_read"] = {"path": "receipt.py"}
    state.result_ids_by_tool["code.import_graph"] = ["graph"]
    state.outputs_by_result_id["graph"] = {
        "local_imports": {
            "receipt.py": [
                {
                    "module": "money",
                    "names": ["cents"],
                    "path": "money.py",
                }
            ]
        }
    }

    assert "money.py" in " ".join(planner._repair_progress_hints(state))
    assert (
        planner._complete_repair_arguments(
            state,
            "fs.read_text",
            {"path": "receipt.py"},
        )["path"]
        == "money.py"
    )
    assert (
        planner._repair_progress_error(
            state,
            "fs.write_text",
            {"path": "receipt.py", "text": ""},
        )
        == "read local imports discovered by code.import_graph before mutating code: money.py"
    )

    state.result_ids_by_tool["fs.read_text"].append("money_read")
    state.outputs_by_result_id["money_read"] = {"path": "money.py"}

    assert planner._repair_progress_error(
        state,
        "fs.write_text",
        {"path": "receipt.py", "text": ""},
    ) is None


def test_worker_reports_import_gate_for_gated_mutation(tmp_path: Path):
    planner = OpenAICompatiblePlanner(
        focus_tool_names=("fs.read_text", "fs.write_text"),
        mutation_tool_names=("fs.write_text",),
        require_imported_source_read_before_mutation=True,
    )
    state = AgentState(objective="repair failing tests", root=tmp_path)
    state.result_ids_by_tool["fs.read_text"] = ["receipt_read"]
    state.outputs_by_result_id["receipt_read"] = {"path": "receipt.py"}
    state.result_ids_by_tool["code.import_graph"] = ["graph"]
    state.outputs_by_result_id["graph"] = {
        "local_imports": {
            "receipt.py": [
                {
                    "module": "money",
                    "names": ["cents"],
                    "path": "money.py",
                }
            ]
        }
    }
    manifest = [_manifest("fs.read_text"), _manifest("fs.write_text")]
    available = planner._model_manifest(manifest, state)

    reason = planner._unavailable_tool_reason(
        state,
        "fs.write_text",
        {"path": "receipt.py", "text": "fixed"},
        manifest,
        available,
    )

    assert reason == "read local imports discovered by code.import_graph before mutating code: money.py"


def test_worker_forces_repair_context_to_latest_upstream_artifacts(tmp_path: Path):
    planner = OpenAICompatiblePlanner()
    state = AgentState(objective="repair failing tests", root=tmp_path)

    assert (
        planner._repair_progress_error(state, "code.repair_context", {})
        == "compose repair context only after upstream evidence exists: quality.run_tests, code.import_graph, code.find_todos"
    )

    state.result_ids_by_tool["quality.run_tests"] = ["tests_latest"]
    state.result_ids_by_tool["code.import_graph"] = ["graph_latest"]
    state.result_ids_by_tool["code.find_todos"] = ["todos_latest"]
    args = planner._complete_repair_arguments(
        state,
        "code.repair_context",
        {
            "tests": {"$ref": {"id": "wrong_summary", "path": "test_receipt.py"}},
            "import_graph": {"$ref": {"id": "wrong_api_surface"}},
            "todos": {"$ref": {"id": "wrong_test_discovery"}},
        },
    )

    assert planner._repair_progress_error(state, "code.repair_context", args) is None
    assert args == {
        "tests": {"$ref": {"id": "tests_latest"}},
        "import_graph": {"$ref": {"id": "graph_latest"}},
        "todos": {"$ref": {"id": "todos_latest"}},
    }


def test_worker_uses_patch_error_candidates_and_strips_nested_def_body(tmp_path: Path):
    planner = OpenAICompatiblePlanner()
    state = AgentState(objective="repair failing tests", root=tmp_path)
    error = ErrorPayload(
        code="tool_validation_error",
        message="function not found: cents",
        details={
            "path": "receipt.py",
            "function_name": "cents",
            "repo_candidates": [{"path": "money.py", "line": 4}],
        },
    )
    failed_call = ToolCall(
        name="patch.replace_function_body",
        arguments={"path": "receipt.py", "function_name": "cents", "body": "return 1"},
    )
    failed_result = ToolResult(
        tool_name="patch.replace_function_body",
        output={"error": {"code": error.code, "message": error.message, "details": error.details}},
        call_id=failed_call.call_id,
        ok=False,
        error=error,
    )
    state.observations.append(Observation(call=failed_call, result=failed_result, step=1))
    state.outputs_by_result_id[failed_result.result_id] = failed_result.output

    args = planner._complete_repair_arguments(
        state,
        "patch.replace_function_body",
        {
            "path": "receipt.py",
            "function_name": "cents",
            "body": "def cents(amount):\n    return 100",
        },
    )

    assert args == {
        "path": "money.py",
        "function_name": "cents",
        "body": "return 100",
    }
    assert "money.py" in " ".join(planner._repair_progress_hints(state))


def test_worker_uses_repair_context_patch_target_for_function_path(tmp_path: Path):
    planner = OpenAICompatiblePlanner()
    state = AgentState(objective="repair failing tests", root=tmp_path)
    state.result_ids_by_tool["code.repair_context"] = ["dossier"]
    state.outputs_by_result_id["dossier"] = {
        "patch_targets": [
            {"path": "receipt.py", "name": "receipt_total"},
            {"path": "money.py", "name": "cents"},
        ]
    }

    args = planner._complete_repair_arguments(
        state,
        "patch.replace_function_body",
        {
            "path": "receipt.py",
            "function_name": "cents",
            "body": "return 1",
        },
    )

    assert args["path"] == "money.py"


def test_worker_rejects_broad_write_when_repair_context_has_function_target(tmp_path: Path):
    planner = OpenAICompatiblePlanner(
        mutation_tool_names=("patch.replace_function_body", "fs.write_text"),
        use_default_repair_hints=False,
    )
    state = AgentState(objective="repair failing tests", root=tmp_path)
    state.result_ids_by_tool["quality.run_tests"] = ["tests"]
    state.outputs_by_result_id["tests"] = {"returncode": 1}
    state.result_ids_by_tool["fs.read_text"] = ["source"]
    state.outputs_by_result_id["source"] = {"path": "money.py"}
    state.result_ids_by_tool["code.import_graph"] = ["graph"]
    state.outputs_by_result_id["graph"] = {"local_imports": {}}
    state.result_ids_by_tool["code.find_todos"] = ["todos"]
    state.outputs_by_result_id["todos"] = {"todos": []}
    state.result_ids_by_tool["code.repair_context"] = ["dossier"]
    state.outputs_by_result_id["dossier"] = {
        "patch_targets": [{"path": "money.py", "name": "cents"}]
    }

    error = planner._repair_progress_error(
        state,
        "fs.write_text",
        {
            "path": "money.py",
            "text": "def cents(amount):\n    return 100\n",
        },
    )

    assert error is not None
    assert "function-level patch targets" in error
    assert "patch.replace_function_body" in error


def test_worker_allows_broad_write_for_non_target_source_file(tmp_path: Path):
    planner = OpenAICompatiblePlanner(
        mutation_tool_names=("patch.replace_function_body", "fs.write_text"),
        use_default_repair_hints=False,
    )
    state = AgentState(objective="repair failing tests", root=tmp_path)
    state.result_ids_by_tool["quality.run_tests"] = ["tests"]
    state.outputs_by_result_id["tests"] = {"returncode": 1}
    state.result_ids_by_tool["fs.read_text"] = ["source"]
    state.outputs_by_result_id["source"] = {"path": "money.py"}
    state.result_ids_by_tool["code.import_graph"] = ["graph"]
    state.outputs_by_result_id["graph"] = {"local_imports": {}}
    state.result_ids_by_tool["code.find_todos"] = ["todos"]
    state.outputs_by_result_id["todos"] = {"todos": []}
    state.result_ids_by_tool["code.repair_context"] = ["dossier"]
    state.outputs_by_result_id["dossier"] = {
        "patch_targets": [{"path": "money.py", "name": "cents"}]
    }

    assert (
        planner._repair_progress_error(
            state,
            "fs.write_text",
            {
                "path": "helpers.py",
                "text": "def normalize(value):\n    return value\n",
            },
        )
        is None
    )


def test_worker_targets_money_after_decimal_semantic_failure(tmp_path: Path):
    planner = OpenAICompatiblePlanner(
        mutation_tool_names=("patch.replace_function_body", "fs.write_text"),
        use_default_repair_hints=False,
    )
    state = AgentState(objective="repair failing tests", root=tmp_path)
    state.result_ids_by_tool["quality.semantic_probe"] = ["semantic"]
    state.outputs_by_result_id["semantic"] = {
        "ok": False,
        "contracts": [
            {
                "probe": "money.cents_decimal_half_up",
                "contract": (
                    "money.cents(amount) converts decimal-string prices to integer cents "
                    "with exact ROUND_HALF_UP behavior; binary float and Python round are "
                    "not reliable enough."
                ),
            }
        ],
        "failures": [
            {
                "probe": "money.cents_decimal_half_up",
                "value": "1.005",
                "expected": 101,
                "actual": 100,
            }
        ],
    }

    error = planner._repair_progress_error(
        state,
        "patch.replace_function_body",
        {
            "path": "receipt.py",
            "function_name": "receipt_total",
            "body": "return sum(cents(line['price']) * line['quantity'] for line in lines)",
        },
    )

    assert error is not None
    assert "money.py:cents" in error
    assert "receipt.py:receipt_total" in error


def test_worker_rejects_float_payload_after_decimal_semantic_failure(tmp_path: Path):
    planner = OpenAICompatiblePlanner(
        mutation_tool_names=("patch.replace_function_body",),
        use_default_repair_hints=False,
    )
    state = AgentState(objective="repair failing tests", root=tmp_path)
    state.result_ids_by_tool["quality.semantic_probe"] = ["semantic"]
    state.outputs_by_result_id["semantic"] = {
        "ok": False,
        "contracts": [
            {
                "probe": "money.cents_decimal_half_up",
                "contract": (
                    "money.cents(amount) converts decimal-string prices to integer cents "
                    "with exact ROUND_HALF_UP behavior; binary float and Python round are "
                    "not reliable enough."
                ),
            }
        ],
        "failures": [{"probe": "money.cents_decimal_half_up"}],
    }

    error = planner._repair_progress_error(
        state,
        "patch.replace_function_body",
        {
            "path": "money.py",
            "function_name": "cents",
            "body": "return int(float(amount) * 100 + 0.5)",
        },
    )

    assert error is not None
    assert "binary float" in error
    assert "Decimal ROUND_HALF_UP" in error


def test_worker_allows_decimal_payload_for_semantic_money_target(tmp_path: Path):
    planner = OpenAICompatiblePlanner(
        mutation_tool_names=("patch.replace_function_body",),
        use_default_repair_hints=False,
    )
    state = AgentState(objective="repair failing tests", root=tmp_path)
    state.result_ids_by_tool["quality.semantic_probe"] = ["semantic"]
    state.outputs_by_result_id["semantic"] = {
        "ok": False,
        "contracts": [
            {
                "probe": "money.cents_decimal_half_up",
                "contract": (
                    "money.cents(amount) converts decimal-string prices to integer cents "
                    "with exact ROUND_HALF_UP behavior; binary float and Python round are "
                    "not reliable enough."
                ),
            }
        ],
        "failures": [{"probe": "money.cents_decimal_half_up"}],
    }

    assert (
        planner._repair_progress_error(
            state,
            "patch.replace_function_body",
            {
                "path": "money.py",
                "function_name": "cents",
                "body": (
                    "from decimal import Decimal, ROUND_HALF_UP\n"
                    "return int((Decimal(str(amount)) * 100).quantize("
                    "Decimal('1'), rounding=ROUND_HALF_UP))"
                ),
            },
        )
        is None
    )


def test_worker_rejects_repatching_old_target_when_failed_tests_name_unpatched_target(tmp_path: Path):
    planner = OpenAICompatiblePlanner(
        mutation_tool_names=("patch.replace_function_body",),
        post_mutation_tool_names=("quality.run_tests",),
        use_default_repair_hints=False,
    )
    state = AgentState(objective="repair failing tests", root=tmp_path)
    state.result_ids_by_tool["code.repair_context"] = ["dossier"]
    state.outputs_by_result_id["dossier"] = {
        "patch_targets": [
            {"path": "receipt.py", "name": "receipt_total"},
            {"path": "money.py", "name": "cents"},
        ]
    }
    state.result_ids_by_tool["patch.replace_function_body"] = ["receipt_patch"]
    state.outputs_by_result_id["receipt_patch"] = {
        "path": "receipt.py",
        "function": "receipt_total",
        "changed": True,
    }
    state.result_ids_by_tool["quality.run_tests"] = ["before", "after"]
    state.outputs_by_result_id["before"] = {"returncode": 1}
    state.outputs_by_result_id["after"] = {
        "returncode": 1,
        "stdout_tail": "FAILED test_receipt.py::test_cent_conversion_rounds_half_up_without_float_truncation\n"
        "E AssertionError: assert 1001 == 1002 where 1001 = cents('10.015')",
    }

    error = planner._repair_progress_error(
        state,
        "patch.replace_function_body",
        {
            "path": "receipt.py",
            "function_name": "receipt_total",
            "body": "return 0",
        },
    )

    assert error is not None
    assert "money.py:cents" in error
    assert "money.py:cents" in " ".join(planner._repair_progress_hints(state))
    assert (
        planner._repair_progress_error(
            state,
            "patch.replace_function_body",
            {
                "path": "money.py",
                "function_name": "cents",
                "body": "return 1002",
            },
        )
        is None
    )


def test_worker_escalates_model_after_failed_repair_outcome(tmp_path: Path):
    planner = OpenAICompatiblePlanner(
        model="fast-worker",
        fallback_model="strong-worker",
        fallback_after_repair_failures=1,
        mutation_tool_names=("fs.write_text",),
    )
    state = AgentState(objective="repair failing tests", root=tmp_path)
    state.result_ids_by_tool["fs.write_text"] = ["noop"]
    state.outputs_by_result_id["noop"] = {"changed": False}

    assert planner._request_model(state, attempt=1) == "strong-worker"
