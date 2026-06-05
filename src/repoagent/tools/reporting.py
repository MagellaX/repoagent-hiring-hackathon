"""Reporting namespace tools."""

from __future__ import annotations

import json

from repoagent.registry import ToolRegistry, ToolSpec
from repoagent.tools.base import ToolContext, relpath


def _schema(**properties: str) -> dict[str, object]:
    return {
        "type": "object",
        "properties": {key: {"type": value} for key, value in properties.items()},
    }


def _clean_fenced_text(value: object) -> str:
    return "\n".join(line.rstrip() for line in str(value).rstrip().splitlines())


def register(registry: ToolRegistry) -> None:
    def add(name: str, description: str, handler, **inputs: str) -> None:
        registry.register(
            ToolSpec(
                name=f"report.{name}",
                namespace="report",
                description=description,
                input_schema=_schema(**inputs),
                output_schema={"type": "object"},
                handler=handler,
                tags={"reporting", "markdown", name},
            )
        )

    add("write_markdown", "Write a Markdown report file.", write_markdown, path="string", title="string")
    add("append_section", "Append a section to a Markdown report.", append_section, path="string")
    add("render_json", "Render structured data as JSON text.", render_json, data="object")
    add("build_review", "Build a repository review report from structured inputs.", build_review)
    add("build_repair", "Build an evidence-backed autonomous repair report.", build_repair)
    add("build_council", "Build an autonomous repair-council decision report.", build_council)
    add("emit_artifact", "Emit a named structured artifact for downstream tools.", emit_artifact)


def write_markdown(ctx: ToolContext) -> dict[str, object]:
    path = ctx.path(ctx.args["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    title = str(ctx.args.get("title", "RepoAgent Report"))
    body = str(ctx.args.get("body", ""))
    path.write_text(f"# {title}\n\n{body.rstrip()}\n", encoding="utf-8")
    return {"path": relpath(ctx.root, path), "title": title}


def append_section(ctx: ToolContext) -> dict[str, object]:
    path = ctx.path(ctx.args["path"])
    heading = str(ctx.args.get("heading", "Section"))
    body = str(ctx.args.get("body", ""))
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"\n## {heading}\n\n{body.rstrip()}\n")
    return {"path": relpath(ctx.root, path), "heading": heading}


def render_json(ctx: ToolContext) -> dict[str, object]:
    data = ctx.args.get("data", {})
    return {"json": json.dumps(data, indent=2, sort_keys=True, default=str)}


def build_review(ctx: ToolContext) -> dict[str, object]:
    inventory = ctx.args.get("inventory", {})
    risk = ctx.args.get("risk", {})
    subagent = ctx.args.get("subagent", {})
    tests = ctx.args.get("tests", {})
    findings = list(subagent.get("findings", []))
    lines = [
        "## Executive Summary",
        "",
        f"- Risk level: **{risk.get('level', 'unknown')}** (score {risk.get('score', 'n/a')})",
        f"- Files inventoried: {inventory.get('count', inventory.get('files', 'n/a'))}",
        f"- Tests ran: {tests.get('ran', False)}",
        f"- Subagent findings: {len(findings)}",
        "",
        "## Findings",
        "",
    ]
    if findings:
        for finding in findings:
            lines.append(
                f"- **{finding.get('severity', 'low')}** `{finding.get('path', '')}`: "
                f"{finding.get('message', finding.get('title', 'finding'))}"
            )
    else:
        lines.append("- No high-confidence findings.")
    lines.extend(
        [
            "",
            "## Next Actions",
            "",
            "- Add targeted tests around hotspot files.",
            "- Review static-scan findings before merging changes.",
            "- Re-run RepoAgent after addressing the top findings.",
        ]
    )
    return {"markdown": "\n".join(lines) + "\n", "findings": findings}


def build_repair(ctx: ToolContext) -> dict[str, object]:
    inventory = ctx.args.get("inventory", {})
    tests_before = ctx.args.get("tests_before", {})
    tests_after = ctx.args.get("tests_after", {})
    subagent = ctx.args.get("subagent", {})
    change = ctx.args.get("change", {})
    diff = ctx.args.get("diff", {})
    diffs = [dict(item) for item in ctx.args.get("diffs", [])] or [dict(diff)]
    diagnostics = dict(ctx.args.get("diagnostics", {}))
    findings = list(subagent.get("findings", []))
    before_code = tests_before.get("returncode")
    after_code = tests_after.get("returncode")
    rollback_restored = change.get("evidence", {}).get("rollback_restored", False)
    outcome = "PASS" if before_code not in (0, None) and after_code == 0 else "NEEDS REVIEW"
    lint_before = diagnostics.get("lint_before", {})
    lint_after = diagnostics.get("lint_after", {})
    static_scan = diagnostics.get("static_scan", {})
    risk_hotspots = diagnostics.get("risk_hotspots", {})
    api_surface = diagnostics.get("api_surface", {})
    test_discovery = diagnostics.get("tests", {})
    target_summary = diagnostics.get("target_summary", {})
    complexity = diagnostics.get("complexity", {})
    syntax_after = diagnostics.get("syntax_after", {})
    todos = diagnostics.get("todos", {})
    complexity_summary = ", ".join(
        f"{item.get('name')}={item.get('complexity')}" for item in complexity.get("functions", [])[:5]
    )
    top_hotspot = next(iter(risk_hotspots.get("hotspots", [])), {})
    lines = [
        "## Repair Outcome",
        "",
        f"- Outcome: **{outcome}**",
        f"- Tests before repair: `{before_code}`",
        f"- Tests after repair: `{after_code}`",
        f"- Rollback restored snapshot: `{rollback_restored}`",
        f"- Files inventoried: `{inventory.get('count', 'n/a')}`",
        f"- Change summary: {change.get('summary', 'n/a')}",
        "",
        "## Diagnostic Gates",
        "",
        f"- Tests discovered: `{test_discovery.get('count', 'n/a')}`",
        f"- Public API symbols: `{api_surface.get('count', 'n/a')}`",
        f"- Target file lines: `{target_summary.get('lines', 'n/a')}`",
        f"- Target complexity: `{complexity_summary or 'n/a'}`",
        f"- TODO/FIXME hints: `{todos.get('count', 'n/a')}`",
        f"- Static scan findings: `{static_scan.get('count', 'n/a')}`",
        f"- Top hotspot: `{top_hotspot.get('path', 'none')}` score `{top_hotspot.get('score', 0)}`",
        f"- Syntax after patch valid: `{syntax_after.get('valid', 'n/a')}`",
        f"- Lint before/after ok: `{lint_before.get('ok', 'n/a')}` -> `{lint_after.get('ok', 'n/a')}`",
        "",
        "## Patch Evidence",
        "",
        "```diff",
        _clean_fenced_text(
            "\n".join(str(item.get("diff", "")).rstrip() for item in diffs if item.get("diff"))
        ),
        "```",
        "",
        "## Subagent Cross-Check",
        "",
        f"- Subagent session: `{subagent.get('subagent_session_id', 'n/a')}`",
        f"- Scoped tool count: `{subagent.get('scoped_tool_count', 'n/a')}`",
        f"- Findings returned: `{len(findings)}`",
        "",
        "## Test Evidence",
        "",
        "### Before",
        "",
        "```text",
        str(tests_before.get("stdout_tail", "")).rstrip()[-1200:],
        "```",
        "",
        "### After",
        "",
        "```text",
        str(tests_after.get("stdout_tail", "")).rstrip()[-1200:],
        "```",
    ]
    return {
        "markdown": "\n".join(lines) + "\n",
        "outcome": outcome,
        "tests_before": before_code,
        "tests_after": after_code,
        "change": change,
    }


def emit_artifact(ctx: ToolContext) -> dict[str, object]:
    return {"name": ctx.args.get("name", "artifact"), "data": ctx.args.get("data", {})}


def build_council(ctx: ToolContext) -> dict[str, object]:
    baseline = dict(ctx.args.get("baseline", {}))
    final_tests = dict(ctx.args.get("final_tests", {}))
    decision = dict(ctx.args.get("decision", {}))
    audit = dict(ctx.args.get("audit", {}))
    investigators = list(ctx.args.get("investigators", []))
    candidates = list(ctx.args.get("candidates", []))
    verifications = list(ctx.args.get("verifications", []))
    winner = dict(decision.get("selected_candidate", {}))
    diff = str(winner.get("diff", ""))
    outcome = (
        "PASS"
        if baseline.get("returncode") not in (0, None)
        and final_tests.get("returncode") == 0
        and audit.get("approved") is True
        else "NEEDS REVIEW"
    )
    lines = [
        "## Council Outcome",
        "",
        f"- Outcome: **{outcome}**",
        f"- Parent tests before/after: `{baseline.get('returncode')}` -> `{final_tests.get('returncode')}`",
        f"- Investigators: `{len(investigators)}`",
        f"- Repair candidates: `{len(candidates)}`",
        f"- Independent verifications: `{len(verifications)}`",
        f"- Winning candidate: `{decision.get('selected_candidate_id', 'n/a')}`",
        f"- Decision audit approved: `{audit.get('approved', False)}`",
        "",
        "## Candidate Scoreboard",
        "",
    ]
    for item in decision.get("scoreboard", []):
        lines.append(
            f"- `{item.get('candidate_id')}`: score `{item.get('score')}`, "
            f"files `{item.get('changed_file_count')}`, patch lines `{item.get('patch_lines')}`"
        )
    lines.extend(
        [
            "",
            "## Winning Patch",
            "",
            "```diff",
            _clean_fenced_text(diff),
            "```",
            "",
            "## Audit Checks",
            "",
        ]
    )
    for name, passed in audit.get("checks", {}).items():
        lines.append(f"- {name}: `{passed}`")
    return {
        "markdown": "\n".join(lines) + "\n",
        "outcome": outcome,
        "selected_candidate_id": decision.get("selected_candidate_id"),
        "audit_approved": audit.get("approved", False),
    }
