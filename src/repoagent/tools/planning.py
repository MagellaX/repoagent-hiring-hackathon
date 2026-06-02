"""Planning namespace tools."""

from __future__ import annotations

from repoagent.registry import ToolRegistry, ToolSpec
from repoagent.tools.base import ToolContext


def _schema(**properties: str) -> dict[str, object]:
    return {
        "type": "object",
        "properties": {key: {"type": value} for key, value in properties.items()},
    }


def register(registry: ToolRegistry) -> None:
    def add(name: str, description: str, handler, **inputs: str) -> None:
        registry.register(
            ToolSpec(
                name=f"plan.{name}",
                namespace="plan",
                description=description,
                input_schema=_schema(**inputs),
                output_schema={"type": "object"},
                handler=handler,
                tags={"planning", name},
            )
        )

    add("create", "Create a structured task plan.", create, objective="string")
    add("update", "Update plan step statuses.", update, plan="object")
    add("next", "Select the next incomplete plan step.", next_step, plan="object")
    add("summarize_context", "Summarize observations into compact working memory.", summarize_context)
    add("prioritize_findings", "Rank findings by severity and confidence.", prioritize_findings, findings="array")
    add("acceptance_checklist", "Create an acceptance checklist for a repository review.", acceptance_checklist)


def create(ctx: ToolContext) -> dict[str, object]:
    objective = str(ctx.args.get("objective", "review repository"))
    steps = [
        {"id": "inventory", "status": "pending", "description": "Inventory files and repository metadata."},
        {"id": "analysis", "status": "pending", "description": "Analyze code, quality, and risk signals."},
        {"id": "subagent", "status": "pending", "description": "Delegate focused review to an isolated subagent."},
        {"id": "report", "status": "pending", "description": "Write a concise repository triage report."},
    ]
    return {"objective": objective, "steps": steps}


def update(ctx: ToolContext) -> dict[str, object]:
    plan = dict(ctx.args.get("plan", {}))
    step_id = str(ctx.args.get("step_id", ""))
    status = str(ctx.args.get("status", "complete"))
    for step in plan.get("steps", []):
        if step.get("id") == step_id:
            step["status"] = status
    return plan


def next_step(ctx: ToolContext) -> dict[str, object]:
    plan = ctx.args.get("plan", {})
    for step in plan.get("steps", []):
        if step.get("status") != "complete":
            return {"next": step}
    return {"next": None}


def summarize_context(ctx: ToolContext) -> dict[str, object]:
    observations = ctx.args.get("observations", [])
    summary = []
    for item in observations[-8:]:
        summary.append(
            {
                "tool": item.get("tool_name") or item.get("tool"),
                "ok": item.get("ok", True),
                "keys": sorted(list(item.get("output", {}).keys()))[:8],
            }
        )
    return {"summary": summary, "count": len(summary)}


def prioritize_findings(ctx: ToolContext) -> dict[str, object]:
    findings = list(ctx.args.get("findings", []))
    severity_rank = {"critical": 4, "high": 3, "medium": 2, "low": 1}
    findings.sort(
        key=lambda item: (
            -severity_rank.get(str(item.get("severity", "low")).lower(), 1),
            -float(item.get("confidence", 0.5)),
            str(item.get("path", "")),
        )
    )
    return {"findings": findings, "count": len(findings)}


def acceptance_checklist(ctx: ToolContext) -> dict[str, object]:
    checks = [
        "Repository inventory completed",
        "At least one structured tool output composed into another tool call",
        "Subagent review returned structured findings",
        "Quality checks executed or explicitly skipped",
        "Report written with risks and next actions",
    ]
    return {"checks": [{"text": check, "status": "pending"} for check in checks]}
