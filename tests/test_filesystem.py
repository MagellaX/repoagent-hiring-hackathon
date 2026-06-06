from pathlib import Path

import pytest

from repoagent.artifacts import ArtifactStore
from repoagent.errors import ToolValidationError
from repoagent.observability import JsonlTracer
from repoagent.tools.base import ToolContext
from repoagent.tools.filesystem import replace_text, write_text


def test_write_text_rejects_invalid_python(tmp_path: Path):
    context = ToolContext(
        root=tmp_path,
        args={"path": "module.py", "text": "// not python\n"},
        artifacts=ArtifactStore(),
        tracer=JsonlTracer(),
        session_id="test",
    )

    with pytest.raises(ToolValidationError) as exc_info:
        write_text(context)

    assert "syntactically invalid" in str(exc_info.value)
    assert not (tmp_path / "module.py").exists()


def test_replace_text_rejects_invalid_python_without_writing(tmp_path: Path):
    target = tmp_path / "module.py"
    target.write_text("def value():\n    return 1\n", encoding="utf-8")
    context = ToolContext(
        root=tmp_path,
        args={"path": "module.py", "old": "def value():", "new": "// nope"},
        artifacts=ArtifactStore(),
        tracer=JsonlTracer(),
        session_id="test",
    )

    with pytest.raises(ToolValidationError):
        replace_text(context)

    assert target.read_text(encoding="utf-8") == "def value():\n    return 1\n"
