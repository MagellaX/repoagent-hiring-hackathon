import json
from pathlib import Path

from repoagent.trace_inspector import render_trace_summary_markdown, summarize_trace


def test_trace_inspector_summarizes_sessions_failures_and_checkpoint(tmp_path: Path):
    trace = tmp_path / "trace.jsonl"
    events = [
        {
            "event": "session_started",
            "session_id": "parent",
            "role": "repair-council-lead",
            "tool_count": 84,
            "namespaces": ["repo", "quality", "subagent"],
            "parent_session_id": None,
        },
        {
            "event": "session_started",
            "session_id": "worker",
            "role": "repair-worker",
            "tool_count": 12,
            "namespaces": ["fs", "quality"],
            "parent_session_id": "parent",
        },
        {"event": "session_resumed", "session_id": "parent", "role": "repair-council-lead"},
        {"event": "planner_model_attempt", "session_id": "parent", "step": 1, "valid": True},
        {
            "event": "planner_model_attempt",
            "session_id": "parent",
            "step": 2,
            "valid": False,
            "error": "selected stale tool",
            "details": {"tool": "report.write_markdown"},
        },
        {"event": "tool_succeeded", "session_id": "parent", "tool": "quality.run_tests"},
        {"event": "tool_failed", "session_id": "worker", "tool": "fs.write_text"},
        {"event": "context_compacted", "session_id": "parent"},
        {"event": "session_completed", "session_id": "parent", "status": "complete"},
    ]
    trace.write_text("\n".join(json.dumps(event) for event in events) + "\n", encoding="utf-8")
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text(
        json.dumps(
            {
                "state": {
                    "status": "complete",
                    "total_steps": 30,
                    "result_ids_by_tool": {
                        "quality.run_tests": ["baseline", "final"],
                        "quality.run_lint_python": ["lint"],
                        "subagent.repair_candidate": ["candidate"],
                        "subagent.verify_candidate": ["verification"],
                    },
                    "outputs_by_result_id": {
                        "candidate": {"successful": True},
                        "verification": {"approved": True},
                        "final": {"returncode": 0},
                        "lint": {"ok": True},
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    summary = summarize_trace(trace, checkpoint)
    markdown = render_trace_summary_markdown(summary)

    assert summary["registered_tools"] == 84
    assert summary["sessions_by_role"]["repair-worker"] == 1
    assert summary["invalid_planner_attempts"] == 1
    assert summary["successful_candidates"] == 1
    assert summary["approved_verifications"] == 1
    assert summary["final_test_returncode"] == 0
    assert "RepoAgent Trace Summary" in markdown
    assert "selected stale tool" in markdown
