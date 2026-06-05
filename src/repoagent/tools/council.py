"""Decision tools for comparing and auditing autonomous repair candidates."""

from __future__ import annotations

from repoagent.registry import ToolRegistry, ToolSpec
from repoagent.tools.base import ToolContext


def _schema(**properties: str) -> dict[str, object]:
    return {
        "type": "object",
        "properties": {key: {"type": value} for key, value in properties.items()},
    }


def register(registry: ToolRegistry) -> None:
    registry.register(
        ToolSpec(
            name="council.rank_candidates",
            namespace="council",
            description=(
                "Rank independently generated repair candidates using test outcomes, verifier "
                "verdicts, and patch size. Consumes structured candidate and verification outputs."
            ),
            input_schema=_schema(candidates="array", verifications="array"),
            output_schema={"type": "object"},
            handler=rank_candidates,
            tags={"council", "candidate", "rank", "composition"},
        )
    )
    registry.register(
        ToolSpec(
            name="council.audit_decision",
            namespace="council",
            description=(
                "Audit a ranked repair decision before mutation. Rejects winners without passing "
                "tests, changed files, or an independent verifier approval."
            ),
            input_schema=_schema(decision="object"),
            output_schema={"type": "object"},
            handler=audit_decision,
            tags={"council", "audit", "guardrail"},
        )
    )


def rank_candidates(ctx: ToolContext) -> dict[str, object]:
    candidates = [dict(item) for item in ctx.args.get("candidates", [])]
    verifications = [dict(item) for item in ctx.args.get("verifications", [])]
    verification_by_candidate = {
        str(item.get("candidate_id")): item for item in verifications if item.get("candidate_id")
    }
    scoreboard = []
    for candidate in candidates:
        candidate_id = str(candidate.get("candidate_id", "unknown"))
        verification = verification_by_candidate.get(candidate_id, {})
        tests_after = dict(candidate.get("tests_after", {}))
        changed_files = dict(candidate.get("changed_files", {}))
        protected_changed_files = _protected_test_paths(changed_files)
        score = 0
        reasons = []
        if candidate.get("successful") is False:
            score -= 80
            reasons.append("candidate marked itself unsuccessful")
        if tests_after.get("returncode") == 0:
            score += 100
            reasons.append("candidate tests passed")
        else:
            score -= 100
            reasons.append("candidate tests failed")
        if verification.get("approved") is True:
            score += 60
            reasons.append("independent verifier approved")
        elif verification:
            score -= 60
            reasons.append("independent verifier rejected")
        patch_lines = int(candidate.get("patch_lines", 0))
        score -= min(patch_lines, 50)
        if changed_files:
            score += 10
        else:
            score -= 50
            reasons.append("candidate made no changes")
        if protected_changed_files:
            score -= 200
            reasons.append("candidate changed protected test files")
        scoreboard.append(
            {
                "candidate_id": candidate_id,
                "score": score,
                "patch_lines": patch_lines,
                "changed_file_count": len(changed_files),
                "reasons": reasons,
                "candidate": candidate,
                "verification": verification,
            }
        )
    scoreboard.sort(key=lambda item: (-int(item["score"]), int(item["patch_lines"])))
    selected = scoreboard[0] if scoreboard else {}
    return {
        "selected_candidate_id": selected.get("candidate_id"),
        "selected_candidate": selected.get("candidate", {}),
        "selected_verification": selected.get("verification", {}),
        "scoreboard": scoreboard,
        "candidate_count": len(candidates),
    }


def audit_decision(ctx: ToolContext) -> dict[str, object]:
    decision = dict(ctx.args.get("decision", {}))
    candidate = dict(decision.get("selected_candidate", {}))
    verification = dict(decision.get("selected_verification", {}))
    tests_after = dict(candidate.get("tests_after", {}))
    changed_files = dict(candidate.get("changed_files", {}))
    protected_changed_files = _protected_test_paths(changed_files)
    checks = {
        "candidate_selected": bool(candidate),
        "candidate_marked_successful": candidate.get("successful") is not False,
        "candidate_tests_passed": tests_after.get("returncode") == 0,
        "candidate_changed_files": bool(changed_files),
        "candidate_left_tests_unchanged": not protected_changed_files,
        "independent_verifier_approved": verification.get("approved") is True,
    }
    approved = all(checks.values())
    return {
        "approved": approved,
        "checks": checks,
        "protected_changed_files": protected_changed_files,
        "selected_candidate_id": candidate.get("candidate_id"),
        "candidate": candidate if approved else {},
    }


def _protected_test_paths(changed_files: object) -> list[str]:
    if not isinstance(changed_files, dict):
        return []
    return sorted(path for path in changed_files if _is_test_path(path))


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
