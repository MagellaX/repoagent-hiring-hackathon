"""Subagent namespace tools."""

from __future__ import annotations

from repoagent.models import SubagentReviewPlanner
from repoagent.registry import ToolRegistry, ToolSpec
from repoagent.runtime import AgentRuntime
from repoagent.schema import AgentConfig
from repoagent.tools.base import ToolContext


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
