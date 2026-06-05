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
