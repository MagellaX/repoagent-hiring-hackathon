from pathlib import Path

import pytest

from repoagent.artifacts import ArtifactStore
from repoagent.errors import ToolValidationError
from repoagent.models import OpenAICompatiblePlanner, RepairCouncilPlanner
from repoagent.observability import JsonlTracer
from repoagent.schema import AgentState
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
            "subagent.repair_candidate": ["candidate-one", "candidate-two"],
            "subagent.verify_candidate": ["verification-one", "verification-two"],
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
            "candidate-two": {"successful": True},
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
