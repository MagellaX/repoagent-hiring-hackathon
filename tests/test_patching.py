from pathlib import Path

from repoagent.artifacts import ArtifactStore
from repoagent.observability import JsonlTracer
from repoagent.tools.base import ToolContext
from repoagent.tools.patching import diff_file, replace_function_body, snapshot_file, validate_no_marker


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
