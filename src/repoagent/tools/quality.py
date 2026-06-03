"""Quality namespace tools."""

from __future__ import annotations

import py_compile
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
                name=f"quality.{name}",
                namespace="quality",
                description=description,
                input_schema=_schema(**inputs),
                output_schema={"type": "object"},
                handler=handler,
                retryable=name == "run_tests",
                tags={"quality", "test", name},
            )
        )

    add("run_tests", "Run pytest if a test suite is present.", run_tests, args="array")
    add("run_lint_python", "Compile Python files to catch syntax errors.", run_lint_python)
    add("static_scan", "Run lightweight static checks for risky patterns.", static_scan)
    add("check_large_files", "Find large files that may not belong in git.", check_large_files)
    add("check_generated_files", "Detect generated or vendored-looking files.", check_generated_files)
    add("check_config", "Check common repository configuration files.", check_config)
    add("coverage_proxy", "Estimate test-to-source file ratio.", coverage_proxy)
    add("score_risk", "Score repository risk from prior structured inputs.", score_risk)


def run_tests(ctx: ToolContext) -> dict[str, object]:
    args = list(ctx.args.get("args", []))
    timeout_seconds = int(ctx.args.get("timeout_seconds", 60))
    test_files = [path for path in text_files(ctx.root) if path.name.startswith("test_")]
    if not test_files:
        return {"ran": False, "reason": "no tests discovered", "returncode": None}
    try:
        proc = subprocess.run(
            ["python", "-m", "pytest", *args],
            cwd=ctx.root,
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "ran": True,
            "returncode": -1,
            "timeout": True,
            "timeout_seconds": timeout_seconds,
            "stdout_tail": (exc.stdout or "")[-4000:] if isinstance(exc.stdout, str) else "",
            "stderr_tail": (exc.stderr or "")[-2000:] if isinstance(exc.stderr, str) else "",
        }
    return {
        "ran": True,
        "returncode": proc.returncode,
        "timeout": False,
        "timeout_seconds": timeout_seconds,
        "stdout_tail": proc.stdout[-4000:],
        "stderr_tail": proc.stderr[-2000:],
    }


def run_lint_python(ctx: ToolContext) -> dict[str, object]:
    failures = []
    checked = 0
    for path in text_files(ctx.root):
        if path.suffix != ".py":
            continue
        checked += 1
        try:
            py_compile.compile(str(path), doraise=True)
        except py_compile.PyCompileError as exc:
            failures.append({"path": relpath(ctx.root, path), "message": str(exc)[:500]})
    return {"checked": checked, "failures": failures, "ok": not failures}


def static_scan(ctx: ToolContext) -> dict[str, object]:
    findings = []
    risky = ["eval(", "exec(", "subprocess.run(", "shell=True", "pickle.loads"]
    for path in text_files(ctx.root):
        text = read_text_lossy(path, limit_chars=100_000)
        for line_no, line in enumerate(text.splitlines(), start=1):
            for marker in risky:
                if marker in line:
                    findings.append({"path": relpath(ctx.root, path), "line": line_no, "marker": marker})
    return {"findings": findings, "count": len(findings)}


def check_large_files(ctx: ToolContext) -> dict[str, object]:
    threshold = int(ctx.args.get("threshold_bytes", 1_000_000))
    files = [
        {"path": relpath(ctx.root, path), "size": path.stat().st_size}
        for path in text_files(ctx.root, limit=2000)
        if path.stat().st_size > threshold
    ]
    return {"threshold_bytes": threshold, "files": files, "count": len(files)}


def check_generated_files(ctx: ToolContext) -> dict[str, object]:
    generated = []
    markers = ["@generated", "do not edit", "automatically generated"]
    for path in text_files(ctx.root):
        text = read_text_lossy(path, limit_chars=2000).lower()
        if any(marker in text for marker in markers):
            generated.append(relpath(ctx.root, path))
    return {"generated_files": generated, "count": len(generated)}


def check_config(ctx: ToolContext) -> dict[str, object]:
    config = {
        "has_pyproject": (ctx.root / "pyproject.toml").exists(),
        "has_readme": any((ctx.root / name).exists() for name in ["README.md", "README.rst"]),
        "has_gitignore": (ctx.root / ".gitignore").exists(),
        "has_tests_dir": (ctx.root / "tests").exists(),
    }
    missing = [key for key, present in config.items() if not present]
    return {"config": config, "missing": missing}


def coverage_proxy(ctx: ToolContext) -> dict[str, object]:
    source_files = [path for path in text_files(ctx.root) if path.suffix == ".py" and "test" not in path.parts]
    test_files = [path for path in text_files(ctx.root) if path.suffix == ".py" and path.name.startswith("test_")]
    ratio = len(test_files) / len(source_files) if source_files else 1.0
    return {"source_files": len(source_files), "test_files": len(test_files), "ratio": ratio}


def score_risk(ctx: ToolContext) -> dict[str, object]:
    hotspots = ctx.args.get("hotspots", {}).get("hotspots", [])
    static_findings = ctx.args.get("static_findings", {}).get("findings", [])
    todos = ctx.args.get("todos", {}).get("todos", [])
    score = len(hotspots) * 2 + len(static_findings) * 3 + len(todos)
    level = "low" if score < 5 else "medium" if score < 15 else "high"
    return {
        "score": score,
        "level": level,
        "components": {
            "hotspots": len(hotspots),
            "static_findings": len(static_findings),
            "todos": len(todos),
        },
    }
