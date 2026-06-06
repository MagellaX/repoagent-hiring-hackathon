"""Code-analysis namespace tools."""

from __future__ import annotations

import ast
import re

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
                name=f"code.{name}",
                namespace="code",
                description=description,
                input_schema=_schema(**inputs),
                output_schema={"type": "object"},
                handler=handler,
                tags={"code", "analysis", name},
            )
        )

    add("summarize_file", "Summarize a code file with size and leading definitions.", summarize_file, path="string")
    add("extract_symbols", "Extract Python class and function symbols.", extract_symbols, path="string")
    add("find_todos", "Find TODO and FIXME comments.", find_todos)
    add("complexity_estimate", "Estimate Python branch complexity per function.", complexity_estimate, path="string")
    add("detect_secrets", "Look for high-risk secret-like strings.", detect_secrets)
    add("import_graph", "Build a Python import graph.", import_graph)
    add(
        "repair_context",
        "Compose failing tests, local imports, TODOs, symbols, and source excerpts into a repair dossier.",
        repair_context,
        tests="object",
        import_graph="object",
        todos="object",
    )
    add("dead_code_hints", "Find private-looking symbols with no textual references.", dead_code_hints)
    add("api_surface", "List public classes and functions.", api_surface)
    add("docstring_coverage", "Estimate Python docstring coverage.", docstring_coverage)
    add("format_python_ast", "Parse Python and return whether syntax is valid.", format_python_ast, path="string")


def _parse(path) -> ast.AST | None:
    try:
        return ast.parse(read_text_lossy(path))
    except SyntaxError:
        return None


def summarize_file(ctx: ToolContext) -> dict[str, object]:
    path = ctx.path(ctx.args["path"])
    text = read_text_lossy(path)
    symbols = []
    if path.suffix == ".py":
        tree = _parse(path)
        if tree:
            symbols = [
                node.name
                for node in ast.walk(tree)
                if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
            ][:20]
    return {
        "path": relpath(ctx.root, path),
        "lines": len(text.splitlines()),
        "chars": len(text),
        "symbols": symbols,
        "excerpt": "\n".join(text.splitlines()[:12]),
    }


def extract_symbols(ctx: ToolContext) -> dict[str, object]:
    path = ctx.path(ctx.args["path"])
    tree = _parse(path)
    symbols = []
    if tree:
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
                symbols.append({"name": node.name, "line": node.lineno, "kind": type(node).__name__})
    return {"path": relpath(ctx.root, path), "symbols": symbols}


def find_todos(ctx: ToolContext) -> dict[str, object]:
    findings = []
    for path in text_files(ctx.root):
        text = read_text_lossy(path, limit_chars=100_000)
        for line_no, line in enumerate(text.splitlines(), start=1):
            if "todo" in line.lower() or "fixme" in line.lower():
                findings.append({"path": relpath(ctx.root, path), "line": line_no, "text": line.strip()[:200]})
    return {"todos": findings, "count": len(findings)}


def complexity_estimate(ctx: ToolContext) -> dict[str, object]:
    path = ctx.path(ctx.args["path"])
    tree = _parse(path)
    functions = []
    branch_nodes = (ast.If, ast.For, ast.While, ast.Try, ast.Match, ast.BoolOp, ast.IfExp)
    if tree:
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                score = 1 + sum(1 for child in ast.walk(node) if isinstance(child, branch_nodes))
                functions.append({"name": node.name, "line": node.lineno, "complexity": score})
    return {"path": relpath(ctx.root, path), "functions": functions}


def detect_secrets(ctx: ToolContext) -> dict[str, object]:
    patterns = [
        re.compile(r"(?i)(api[_-]?key|token|secret|password)\s*[:=]\s*['\"][^'\"]{8,}['\"]"),
        re.compile(r"AKIA[0-9A-Z]{16}"),
    ]
    findings = []
    for path in text_files(ctx.root):
        text = read_text_lossy(path, limit_chars=80_000)
        for line_no, line in enumerate(text.splitlines(), start=1):
            if any(pattern.search(line) for pattern in patterns):
                findings.append({"path": relpath(ctx.root, path), "line": line_no, "kind": "secret-like"})
    return {"findings": findings, "count": len(findings)}


def import_graph(ctx: ToolContext) -> dict[str, object]:
    graph: dict[str, list[str]] = {}
    local_imports: dict[str, list[dict[str, object]]] = {}
    python_paths = [path for path in text_files(ctx.root) if path.suffix == ".py"]
    local_modules = _local_python_modules(ctx, python_paths)
    for path in python_paths:
        if path.suffix != ".py":
            continue
        tree = _parse(path)
        imports: list[str] = []
        resolved: list[dict[str, object]] = []
        if tree:
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imports.append(alias.name)
                        local_path = local_modules.get(alias.name)
                        if local_path:
                            resolved.append(
                                {"module": alias.name, "path": local_path, "names": []}
                            )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imports.append(node.module)
                    local_path = local_modules.get(node.module)
                    if local_path:
                        resolved.append(
                            {
                                "module": node.module,
                                "path": local_path,
                                "names": [alias.name for alias in node.names],
                            }
                        )
        graph[relpath(ctx.root, path)] = sorted(set(imports))
        local_imports[relpath(ctx.root, path)] = sorted(
            resolved,
            key=lambda item: (str(item["path"]), str(item["module"])),
        )
    return {"imports": graph, "local_imports": local_imports}


def repair_context(ctx: ToolContext) -> dict[str, object]:
    tests = ctx.args.get("tests") if isinstance(ctx.args.get("tests"), dict) else {}
    graph = ctx.args.get("import_graph") if isinstance(ctx.args.get("import_graph"), dict) else import_graph(ctx)
    todos_output = ctx.args.get("todos") if isinstance(ctx.args.get("todos"), dict) else find_todos(ctx)
    todos = todos_output.get("todos", []) if isinstance(todos_output, dict) else []
    failure_text = "\n".join(
        str(tests.get(key, ""))
        for key in ("stdout_tail", "stderr_tail")
        if isinstance(tests, dict)
    )
    local_imports = graph.get("local_imports", {}) if isinstance(graph, dict) else {}
    candidate_files = _repair_candidate_files(ctx, failure_text, local_imports, todos)
    source_excerpts = {}
    patch_targets = []
    for item in candidate_files[:8]:
        path_text = str(item["path"])
        path = ctx.path(path_text)
        if not path.exists() or path.suffix != ".py":
            continue
        text = read_text_lossy(path, limit_chars=80_000)
        source_excerpts[path_text] = _repair_excerpt(text)
        for symbol in _top_level_symbols(path, text):
            patch_targets.append(
                {
                    "path": path_text,
                    **symbol,
                    "reason": _target_reason(path_text, symbol, failure_text, todos),
                }
            )
    return {
        "failure_summary": _failure_summary(failure_text),
        "candidate_files": candidate_files[:8],
        "todos": todos[:12],
        "patch_targets": patch_targets[:16],
        "source_excerpts": source_excerpts,
        "composed_from": {
            "tests": bool(tests),
            "import_graph": bool(graph),
            "todos": bool(todos_output),
        },
    }


def _repair_candidate_files(
    ctx: ToolContext,
    failure_text: str,
    local_imports: object,
    todos: object,
) -> list[dict[str, object]]:
    reasons: dict[str, set[str]] = {}

    def add(path: object, reason: str) -> None:
        if not path:
            return
        relative = str(path).replace("\\", "/").lstrip("./")
        if not relative.endswith(".py"):
            return
        try:
            resolved = ctx.path(relative)
        except Exception:
            return
        if not resolved.exists():
            return
        reasons.setdefault(relpath(ctx.root, resolved), set()).add(reason)

    for match in re.finditer(r"([A-Za-z0-9_./\\-]+\.py)", failure_text):
        add(match.group(1), "mentioned in failing test output")

    mentioned_paths = set(reasons)
    if isinstance(local_imports, dict):
        for importer, imports in local_imports.items():
            importer_text = str(importer).replace("\\", "/")
            if importer_text in mentioned_paths or _looks_like_test_path(importer_text):
                add(importer_text, "test or failing stack file")
                if isinstance(imports, list):
                    for imported in imports:
                        if isinstance(imported, dict):
                            add(imported.get("path"), f"local import of {importer_text}")

    if isinstance(todos, list):
        for item in todos:
            if isinstance(item, dict):
                add(item.get("path"), "TODO/FIXME implementation hint")

    if not reasons:
        for path in text_files(ctx.root, limit=40):
            if path.suffix == ".py":
                add(relpath(ctx.root, path), "nearby Python source")

    def priority(item: tuple[str, set[str]]) -> tuple[int, str]:
        path, reason_set = item
        score = 0
        if _looks_like_test_path(path):
            score += 6
        if "TODO/FIXME implementation hint" in reason_set:
            score -= 3
        if any(reason.startswith("local import of") for reason in reason_set):
            score -= 2
        if "mentioned in failing test output" in reason_set:
            score -= 1
        return score, path

    return [
        {"path": path, "reasons": sorted(reason_set)}
        for path, reason_set in sorted(reasons.items(), key=priority)
    ]


def _repair_excerpt(text: str, *, max_lines: int = 120) -> str:
    lines = text.splitlines()
    numbered = [f"{index}: {line}" for index, line in enumerate(lines[:max_lines], start=1)]
    if len(lines) > max_lines:
        numbered.append(f"... omitted {len(lines) - max_lines} later lines")
    return "\n".join(numbered)


def _top_level_symbols(path, text: str) -> list[dict[str, object]]:
    tree = _parse(path)
    if not tree:
        return []
    lines = text.splitlines()
    symbols = []
    for node in ast.iter_child_nodes(tree):
        if not isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        start = max(1, getattr(node, "lineno", 1))
        end = max(start, getattr(node, "end_lineno", start))
        symbols.append(
            {
                "name": node.name,
                "kind": type(node).__name__,
                "line": start,
                "end_line": end,
                "excerpt": "\n".join(lines[start - 1 : min(end, start + 18)]),
            }
        )
    return symbols


def _target_reason(path: str, symbol: dict[str, object], failure_text: str, todos: object) -> str:
    name = str(symbol.get("name", ""))
    lowered_failure = failure_text.lower()
    if name and name.lower() in lowered_failure:
        return "symbol appears in failing test output"
    if isinstance(todos, list):
        for item in todos:
            if isinstance(item, dict) and str(item.get("path")) == path:
                line = item.get("line")
                if isinstance(line, int) and symbol.get("line") <= line <= symbol.get("end_line"):
                    return "TODO/FIXME marker is inside this symbol"
    return "candidate implementation symbol"


def _failure_summary(failure_text: str) -> dict[str, object]:
    failed = []
    for line in failure_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("FAILED "):
            failed.append(stripped[:240])
    assertion_lines = [
        line.strip()[:240]
        for line in failure_text.splitlines()
        if "AssertionError" in line or line.strip().startswith("E       ")
    ][:8]
    return {
        "failed_tests": failed[:12],
        "assertions": assertion_lines,
        "tail": failure_text[-1800:],
    }


def _looks_like_test_path(path: str) -> bool:
    normalized = path.replace("\\", "/").lower()
    name = normalized.rsplit("/", 1)[-1]
    return "/tests/" in f"/{normalized}" or name.startswith("test_") or "_test." in name or ".test." in name


def _local_python_modules(ctx: ToolContext, paths) -> dict[str, str]:
    modules: dict[str, str] = {}
    for path in paths:
        relative = relpath(ctx.root, path).replace("\\", "/")
        if not relative.endswith(".py"):
            continue
        module = relative[:-3].replace("/", ".")
        if module.endswith(".__init__"):
            module = module[: -len(".__init__")]
        modules[module] = relative
    return modules


def dead_code_hints(ctx: ToolContext) -> dict[str, object]:
    all_text = "\n".join(read_text_lossy(path, limit_chars=60_000) for path in text_files(ctx.root))
    hints = []
    for path in text_files(ctx.root):
        if path.suffix != ".py":
            continue
        tree = _parse(path)
        if not tree:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name.startswith("_") and not node.name.startswith("__"):
                if all_text.count(node.name) <= 1:
                    hints.append({"path": relpath(ctx.root, path), "line": node.lineno, "symbol": node.name})
    return {"hints": hints, "count": len(hints)}


def api_surface(ctx: ToolContext) -> dict[str, object]:
    symbols = []
    for path in text_files(ctx.root):
        if path.suffix != ".py":
            continue
        tree = _parse(path)
        if not tree:
            continue
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) and not node.name.startswith("_"):
                symbols.append({"path": relpath(ctx.root, path), "line": node.lineno, "name": node.name})
    return {"public_symbols": symbols, "count": len(symbols)}


def docstring_coverage(ctx: ToolContext) -> dict[str, object]:
    total = 0
    with_docstring = 0
    for path in text_files(ctx.root):
        if path.suffix != ".py":
            continue
        tree = _parse(path)
        if not tree:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
                total += 1
                if ast.get_docstring(node):
                    with_docstring += 1
    ratio = with_docstring / total if total else 1.0
    return {"total": total, "with_docstring": with_docstring, "ratio": ratio}


def format_python_ast(ctx: ToolContext) -> dict[str, object]:
    path = ctx.path(ctx.args["path"])
    tree = _parse(path)
    return {"path": relpath(ctx.root, path), "valid": tree is not None}
