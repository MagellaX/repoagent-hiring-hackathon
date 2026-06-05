"""Summarize RepoAgent JSONL traces into reviewer-friendly evidence."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def summarize_trace(trace: Path, checkpoint: Path | None = None) -> dict[str, Any]:
    events = _read_jsonl(trace)
    checkpoint_payload = _read_checkpoint(checkpoint)
    session_starts = [event for event in events if event.get("event") == "session_started"]
    planner_attempts = [event for event in events if event.get("event") == "planner_model_attempt"]
    tool_successes = [event for event in events if event.get("event") == "tool_succeeded"]
    tool_failures = [event for event in events if event.get("event") == "tool_failed"]
    completions = [event for event in events if event.get("event") == "session_completed"]
    roles_by_session = {
        str(event.get("session_id")): str(event.get("role", "unknown"))
        for event in session_starts
    }
    sessions_by_role: dict[str, set[str]] = defaultdict(set)
    for session_id, role in roles_by_session.items():
        sessions_by_role[role].add(session_id)
    model_failures = [
        {
            "step": event.get("step"),
            "model": event.get("model"),
            "error": event.get("error"),
            "tool": event.get("tool") or event.get("details", {}).get("tool"),
        }
        for event in planner_attempts
        if event.get("valid") is False
    ]
    tool_counts = Counter(str(event.get("tool")) for event in tool_successes)
    completed_statuses = Counter(str(event.get("status")) for event in completions)
    summary: dict[str, Any] = {
        "trace": str(trace),
        "checkpoint": str(checkpoint) if checkpoint else None,
        "trace_events": len(events),
        "trace_bytes": trace.stat().st_size if trace.exists() else 0,
        "registered_tools": _registered_tool_count(session_starts),
        "namespaces": _namespaces(session_starts),
        "unique_sessions": len(roles_by_session),
        "sessions_by_role": {
            role: len(session_ids) for role, session_ids in sorted(sessions_by_role.items())
        },
        "tool_successes": len(tool_successes),
        "tool_failures": len(tool_failures),
        "top_tools": tool_counts.most_common(12),
        "planner_attempts": len(planner_attempts),
        "valid_planner_attempts": sum(1 for event in planner_attempts if event.get("valid") is True),
        "invalid_planner_attempts": len(model_failures),
        "model_failures_sample": model_failures[:12],
        "context_compactions": sum(1 for event in events if event.get("event") == "context_compacted"),
        "resumes": sum(1 for event in events if event.get("event") == "session_resumed"),
        "completed_statuses": dict(completed_statuses),
    }
    if checkpoint_payload:
        _add_checkpoint_evidence(summary, checkpoint_payload)
    return summary


def render_trace_summary_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# RepoAgent Trace Summary",
        "",
        f"- Trace: `{summary['trace']}`",
        f"- Checkpoint: `{summary.get('checkpoint') or 'not supplied'}`",
        f"- Events: `{summary['trace_events']}`",
        f"- Registered tools: `{summary.get('registered_tools')}`",
        f"- Namespaces: `{len(summary.get('namespaces', []))}`",
        f"- Unique sessions: `{summary['unique_sessions']}`",
        f"- Successful tool executions: `{summary['tool_successes']}`",
        f"- Failed tool executions: `{summary['tool_failures']}`",
        f"- Planner attempts: `{summary['planner_attempts']}`",
        f"- Invalid planner attempts rejected: `{summary['invalid_planner_attempts']}`",
        f"- Context compactions: `{summary['context_compactions']}`",
        f"- Resumes: `{summary['resumes']}`",
        "",
        "## Sessions By Role",
        "",
    ]
    for role, count in summary.get("sessions_by_role", {}).items():
        lines.append(f"- `{role}`: `{count}`")
    if "parent_status" in summary:
        lines.extend(
            [
                "",
                "## Checkpoint Evidence",
                "",
                f"- Parent status: `{summary['parent_status']}`",
                f"- Parent steps: `{summary['parent_steps']}`",
                f"- Candidate attempts: `{summary['candidate_attempts']}`",
                f"- Successful candidates: `{summary['successful_candidates']}`",
                f"- Approved verifications: `{summary['approved_verifications']}`",
                f"- Final test return code: `{summary.get('final_test_returncode')}`",
                f"- Final lint ok: `{summary.get('final_lint_ok')}`",
            ]
        )
    lines.extend(["", "## Top Tools", ""])
    for tool, count in summary.get("top_tools", []):
        lines.append(f"- `{tool}`: `{count}`")
    failures = summary.get("model_failures_sample", [])
    if failures:
        lines.extend(["", "## Rejected Model Attempts Sample", ""])
        for failure in failures:
            lines.append(
                f"- step `{failure.get('step')}` tool `{failure.get('tool')}`: "
                f"{failure.get('error')}"
            )
    return "\n".join(lines) + "\n"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _read_checkpoint(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _registered_tool_count(session_starts: list[dict[str, Any]]) -> int | None:
    counts = [
        int(event["tool_count"])
        for event in session_starts
        if event.get("parent_session_id") is None and event.get("tool_count") is not None
    ]
    return max(counts) if counts else None


def _namespaces(session_starts: list[dict[str, Any]]) -> list[str]:
    namespace_sets = [
        set(event.get("namespaces", []))
        for event in session_starts
        if event.get("parent_session_id") is None
    ]
    if not namespace_sets:
        return []
    return sorted(set.union(*namespace_sets))


def _add_checkpoint_evidence(summary: dict[str, Any], payload: dict[str, Any]) -> None:
    state = dict(payload.get("state", {}))
    outputs = dict(state.get("outputs_by_result_id", {}))
    result_ids = dict(state.get("result_ids_by_tool", {}))
    candidate_ids = list(result_ids.get("subagent.repair_candidate", []))
    verifier_ids = list(result_ids.get("subagent.verify_candidate", []))
    test_ids = list(result_ids.get("quality.run_tests", []))
    lint_ids = list(result_ids.get("quality.run_lint_python", []))
    summary.update(
        {
            "parent_status": state.get("status"),
            "parent_steps": state.get("total_steps"),
            "candidate_attempts": len(candidate_ids),
            "successful_candidates": sum(
                1 for result_id in candidate_ids if outputs.get(result_id, {}).get("successful") is True
            ),
            "approved_verifications": sum(
                1 for result_id in verifier_ids if outputs.get(result_id, {}).get("approved") is True
            ),
            "final_test_returncode": (
                outputs.get(test_ids[-1], {}).get("returncode") if test_ids else None
            ),
            "final_lint_ok": outputs.get(lint_ids[-1], {}).get("ok") if lint_ids else None,
        }
    )
