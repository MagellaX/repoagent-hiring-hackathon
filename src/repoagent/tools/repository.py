"""Repository namespace tools."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from repoagent.registry import ToolRegistry, ToolSpec
from repoagent.tools.base import ToolContext, read_text_lossy, relpath, text_files


def _schema(**properties: str) -> dict[str, object]:
    return {
        "type": "object",
        "properties": {key: {"type": value} for key, value in properties.items()},
    }


def register(registry: ToolRegistry) -> None:
    def add(name: str, description: str, handler, **inputs: str) -> None:
        registry.register(
            ToolSpec(
                name=f"repo.{name}",
                namespace="repo",
                description=description,
                input_schema=_schema(**inputs),
                output_schema={"type": "object"},
                handler=handler,
                tags={"repository", "git", name},
            )
        )

    add("detect", "Detect repository type and major metadata files.", detect)
    add("git_status", "Return porcelain git status if this is a git repository.", git_status)
    add("git_log", "Return recent git commits.", git_log, limit="integer")
    add("branch", "Return the current git branch.", branch)
    add("diff_stat", "Return git diff statistics.", diff_stat)
    add("language_profile", "Estimate language distribution by file extension.", language_profile)
    add("dependency_files", "Find dependency manifest files.", dependency_files)
    add("entrypoints", "Find likely application entrypoints.", entrypoints)
    add("test_discovery", "Find test files and test directories.", test_discovery)
    add("license_detect", "Detect license files.", license_detect)
    add("ignore_patterns", "Read ignore files.", ignore_patterns)
    add("package_metadata", "Read package metadata from common manifests.", package_metadata)
    add("file_churn", "Estimate changed files from recent commits.", file_churn, limit="integer")
    add("risk_hotspots", "Combine churn, size, and TODO hints into hotspot candidates.", risk_hotspots)


def _git(ctx: ToolContext, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=ctx.root,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def detect(ctx: ToolContext) -> dict[str, object]:
    markers = {
        "git": (ctx.root / ".git").exists(),
        "python": (ctx.root / "pyproject.toml").exists() or any(ctx.root.glob("requirements*.txt")),
        "node": (ctx.root / "package.json").exists(),
        "go": (ctx.root / "go.mod").exists(),
        "rust": (ctx.root / "Cargo.toml").exists(),
    }
    return {"root": str(ctx.root), "markers": markers}


def git_status(ctx: ToolContext) -> dict[str, object]:
    proc = _git(ctx, "status", "--short")
    return {"available": proc.returncode == 0, "status": proc.stdout.splitlines(), "stderr": proc.stderr}


def git_log(ctx: ToolContext) -> dict[str, object]:
    limit = str(int(ctx.args.get("limit", 5)))
    proc = _git(ctx, "log", f"--max-count={limit}", "--pretty=format:%h%x09%an%x09%s")
    commits = []
    if proc.returncode == 0:
        for line in proc.stdout.splitlines():
            parts = line.split("\t", 2)
            if len(parts) == 3:
                commits.append({"sha": parts[0], "author": parts[1], "subject": parts[2]})
    return {"available": proc.returncode == 0, "commits": commits}


def branch(ctx: ToolContext) -> dict[str, object]:
    proc = _git(ctx, "rev-parse", "--abbrev-ref", "HEAD")
    return {"available": proc.returncode == 0, "branch": proc.stdout.strip() if proc.returncode == 0 else None}


def diff_stat(ctx: ToolContext) -> dict[str, object]:
    proc = _git(ctx, "diff", "--stat")
    return {"available": proc.returncode == 0, "stat": proc.stdout.strip()}


def language_profile(ctx: ToolContext) -> dict[str, object]:
    counts: dict[str, int] = {}
    bytes_by_ext: dict[str, int] = {}
    for path in text_files(ctx.root):
        ext = path.suffix.lower() or "[none]"
        counts[ext] = counts.get(ext, 0) + 1
        bytes_by_ext[ext] = bytes_by_ext.get(ext, 0) + path.stat().st_size
    return {"file_counts": counts, "bytes": bytes_by_ext}


def dependency_files(ctx: ToolContext) -> dict[str, object]:
    names = {
        "pyproject.toml",
        "requirements.txt",
        "requirements-dev.txt",
        "package.json",
        "pnpm-lock.yaml",
        "package-lock.json",
        "go.mod",
        "Cargo.toml",
        "pom.xml",
    }
    files = [relpath(ctx.root, path) for path in text_files(ctx.root) if path.name in names]
    return {"files": sorted(files), "count": len(files)}


def entrypoints(ctx: ToolContext) -> dict[str, object]:
    candidates = []
    names = {"main.py", "app.py", "cli.py", "server.py", "index.js", "main.ts", "manage.py"}
    for path in text_files(ctx.root):
        if path.name in names or "__main__" in read_text_lossy(path, limit_chars=20_000):
            candidates.append(relpath(ctx.root, path))
    return {"entrypoints": sorted(set(candidates))}


def test_discovery(ctx: ToolContext) -> dict[str, object]:
    tests = []
    for path in text_files(ctx.root):
        relative = relpath(ctx.root, path)
        if path.name.startswith("test_") or path.name.endswith("_test.py") or "/test" in relative:
            tests.append(relative)
    return {"tests": sorted(tests), "count": len(tests)}


def license_detect(ctx: ToolContext) -> dict[str, object]:
    files = [
        relpath(ctx.root, path)
        for path in ctx.root.iterdir()
        if path.is_file() and path.name.lower().startswith(("license", "copying"))
    ]
    return {"license_files": sorted(files)}


def ignore_patterns(ctx: ToolContext) -> dict[str, object]:
    files = {}
    for name in [".gitignore", ".dockerignore", ".ignore"]:
        path = ctx.root / name
        if path.exists():
            files[name] = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return {"ignore_files": files}


def package_metadata(ctx: ToolContext) -> dict[str, object]:
    metadata: dict[str, object] = {}
    package_json = ctx.root / "package.json"
    if package_json.exists():
        metadata["package_json"] = json.loads(package_json.read_text(encoding="utf-8"))
    pyproject = ctx.root / "pyproject.toml"
    if pyproject.exists():
        metadata["pyproject_excerpt"] = read_text_lossy(pyproject, limit_chars=8000)
    return metadata


def file_churn(ctx: ToolContext) -> dict[str, object]:
    limit = str(int(ctx.args.get("limit", 20)))
    proc = _git(ctx, "log", f"--max-count={limit}", "--name-only", "--pretty=format:")
    counts: dict[str, int] = {}
    if proc.returncode == 0:
        for line in proc.stdout.splitlines():
            if line.strip():
                counts[line.strip()] = counts.get(line.strip(), 0) + 1
    return {"available": proc.returncode == 0, "churn": counts}


def risk_hotspots(ctx: ToolContext) -> dict[str, object]:
    churn = file_churn(ctx).get("churn", {})
    hotspots = []
    for path in text_files(ctx.root):
        relative = relpath(ctx.root, path)
        text = read_text_lossy(path, limit_chars=100_000)
        score = int(churn.get(relative, 0)) * 3 + len(text.splitlines()) // 100
        score += text.lower().count("todo") + text.lower().count("fixme") * 2
        if score:
            hotspots.append({"path": relative, "score": score})
    hotspots.sort(key=lambda item: (-int(item["score"]), str(item["path"])))
    return {"hotspots": hotspots[:20], "count": len(hotspots)}
