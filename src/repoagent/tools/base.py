"""Shared helpers for tool implementations."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from repoagent.artifacts import ArtifactStore
from repoagent.errors import PathBoundaryError
from repoagent.observability import JsonlTracer


@dataclass(slots=True)
class ToolContext:
    root: Path
    args: dict[str, Any]
    artifacts: ArtifactStore
    tracer: JsonlTracer
    session_id: str
    call_id: str = ""
    registry_factory: Any = None

    def path(self, value: str | None = None) -> Path:
        relative = "." if value in (None, "") else str(value)
        root = self.root.resolve()
        candidate = (root / relative).resolve()
        if root != candidate and root not in candidate.parents:
            raise PathBoundaryError(
                f"path escapes workspace: {relative}", details={"root": str(root)}
            )
        return candidate


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relpath(root: Path, path: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def text_files(root: Path, *, limit: int = 500) -> list[Path]:
    ignored = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", "node_modules", ".venv"}
    files: list[Path] = []
    for path in root.rglob("*"):
        if len(files) >= limit:
            break
        if any(part in ignored for part in path.parts):
            continue
        if path.is_file():
            files.append(path)
    return files


def read_text_lossy(path: Path, *, limit_chars: int = 200_000) -> str:
    data = path.read_bytes()[:limit_chars]
    return data.decode("utf-8", errors="replace")
