from pathlib import Path

import pytest

from repoagent.artifacts import ArtifactStore
from repoagent.errors import ToolValidationError
from repoagent.observability import JsonlTracer
from repoagent.tools.base import ToolContext
from repoagent.tools.patching import (
    diff_file,
    replace_function_body,
    rollback_if_regressed,
    snapshot_file,
    validate_no_marker,
)


def test_replace_function_body_returns_structured_diff(tmp_path: Path):
    target = tmp_path / "slugify.py"
    target.write_text(
        "\n".join(
            [
                "def normalize_slug(text):",
                "    return text.strip().lower()",
                "",
            ]
        ),
        encoding="utf-8",
    )
    context = ToolContext(
        root=tmp_path,
        args={"path": "slugify.py"},
        artifacts=ArtifactStore(),
        tracer=JsonlTracer(),
        session_id="test",
    )
    snapshot = snapshot_file(context)

    patch_context = ToolContext(
        root=tmp_path,
        args={
            "path": "slugify.py",
            "function_name": "normalize_slug",
            "body": "value = text.strip().lower()\nreturn value.replace(' ', '-')",
        },
        artifacts=ArtifactStore(),
        tracer=JsonlTracer(),
        session_id="test",
    )
    patch = replace_function_body(patch_context)

    assert "-    return text.strip().lower()" in patch["diff"]
    assert "+    return value.replace(' ', '-')" in patch["diff"]

    diff_context = ToolContext(
        root=tmp_path,
        args={"snapshot": snapshot},
        artifacts=ArtifactStore(),
        tracer=JsonlTracer(),
        session_id="test",
    )
    diff = diff_file(diff_context)
    assert diff["changed"] is True

    validation_context = ToolContext(
        root=tmp_path,
        args={"path": "slugify.py", "marker": "return text.strip().lower()"},
        artifacts=ArtifactStore(),
        tracer=JsonlTracer(),
        session_id="test",
    )
    assert validate_no_marker(validation_context)["ok"] is True


def test_rollback_restores_snapshot_when_tests_fail(tmp_path: Path):
    target = tmp_path / "module.py"
    target.write_text("def value():\n    return 'before'\n", encoding="utf-8")
    snapshot_context = ToolContext(
        root=tmp_path,
        args={"path": "module.py"},
        artifacts=ArtifactStore(),
        tracer=JsonlTracer(),
        session_id="test",
    )
    snapshot = snapshot_file(snapshot_context)
    target.write_text("def value():\n    return 'after'\n", encoding="utf-8")

    rollback_context = ToolContext(
        root=tmp_path,
        args={"snapshot": snapshot, "tests_after": {"returncode": 1}},
        artifacts=ArtifactStore(),
        tracer=JsonlTracer(),
        session_id="test",
    )
    rollback = rollback_if_regressed(rollback_context)

    assert rollback["restored"] is True
    assert "before" in target.read_text(encoding="utf-8")


def test_replace_function_body_reports_repo_candidates(tmp_path: Path):
    (tmp_path / "receipt.py").write_text("def receipt_total(lines):\n    return 0\n", encoding="utf-8")
    (tmp_path / "money.py").write_text("def cents(amount):\n    return 0\n", encoding="utf-8")
    context = ToolContext(
        root=tmp_path,
        args={
            "path": "receipt.py",
            "function_name": "cents",
            "body": "return 1",
        },
        artifacts=ArtifactStore(),
        tracer=JsonlTracer(),
        session_id="test",
    )

    with pytest.raises(ToolValidationError) as exc_info:
        replace_function_body(context)

    assert exc_info.value.details["available_functions"] == ["receipt_total"]
    assert exc_info.value.details["repo_candidates"] == [{"path": "money.py", "line": 1}]
