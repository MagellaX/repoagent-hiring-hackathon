"""Patch namespace tools for safe, evidence-producing repository edits."""

from __future__ import annotations

import ast
import builtins
import difflib
import re
import textwrap

from repoagent.errors import ToolValidationError
from repoagent.registry import ToolRegistry, ToolSpec
from repoagent.tools.base import ToolContext, read_text_lossy, relpath, sha256_file, text_files


def _schema(**properties: str) -> dict[str, object]:
    return {
        "type": "object",
        "properties": {key: {"type": value} for key, value in properties.items()},
    }


def register(registry: ToolRegistry) -> None:
    def add(name: str, description: str, handler, **inputs: str) -> None:
        registry.register(
            ToolSpec(
                name=f"patch.{name}",
                namespace="patch",
                description=description,
                input_schema=_schema(**inputs),
                output_schema={"type": "object"},
                handler=handler,
                tags={"patch", "repair", "diff", name},
            )
        )

    add("snapshot_file", "Capture file contents and hash before a change.", snapshot_file, path="string")
    add("plan_text_replacement", "Plan a safe exact text replacement and preview its diff.", plan_text_replacement, path="string", old="string", new="string", expected_count="integer")
    add("apply_text_replacement", "Apply an exact text replacement with expected-count guard.", apply_text_replacement, plan="object", path="string", old="string", new="string", expected_count="integer")
    add("replace_function_body", "Replace only a Python function's indented body; body must contain statements, not a def line.", replace_function_body, path="string", function_name="string", body="string")
    add("diff_file", "Return current file diff against a prior snapshot.", diff_file, path="string", snapshot="object")
    add("validate_no_marker", "Validate that a file no longer contains a forbidden marker.", validate_no_marker, path="string", marker="string")
    add("rollback_if_regressed", "Restore a snapshot automatically when post-patch tests fail.", rollback_if_regressed, snapshot="object", tests="object")
    add("restore_snapshot", "Restore a file from a prior snapshot artifact.", restore_snapshot, snapshot="object")
    add("summarize_change", "Summarize patch, validation, and test evidence.", summarize_change, diff="object", tests="object")
    add(
        "apply_candidate",
        "Apply a structured repair candidate with original-content hash preconditions.",
        apply_candidate,
        candidate="object",
    )


def snapshot_file(ctx: ToolContext) -> dict[str, object]:
    path = ctx.path(ctx.args["path"])
    text = read_text_lossy(path)
    return {
        "path": relpath(ctx.root, path),
        "sha256": sha256_file(path),
        "text": text,
        "lines": len(text.splitlines()),
    }


def plan_text_replacement(ctx: ToolContext) -> dict[str, object]:
    path = ctx.path(ctx.args["path"])
    old = str(ctx.args.get("old", ""))
    new = str(ctx.args.get("new", ""))
    if not old:
        raise ToolValidationError("old text must be non-empty")
    text = read_text_lossy(path)
    count = text.count(old)
    expected = int(ctx.args.get("expected_count", count))
    if count != expected:
        raise ToolValidationError(
            "replacement count did not match expectation",
            details={"path": relpath(ctx.root, path), "expected": expected, "actual": count},
        )
    updated = text.replace(old, new)
    return {
        "path": relpath(ctx.root, path),
        "replacements": count,
        "diff": _unified_diff(text, updated, relpath(ctx.root, path)),
        "old_sha256": sha256_file(path),
    }


def apply_text_replacement(ctx: ToolContext) -> dict[str, object]:
    plan = dict(ctx.args.get("plan", {}))
    path = ctx.path(str(ctx.args.get("path", plan.get("path", ""))))
    old = str(ctx.args.get("old", ""))
    new = str(ctx.args.get("new", ""))
    expected_count = int(ctx.args.get("expected_count", plan.get("replacements", 1)))
    text = read_text_lossy(path)
    actual = text.count(old)
    if actual != expected_count:
        raise ToolValidationError(
            "replacement count changed before apply",
            details={"path": relpath(ctx.root, path), "expected": expected_count, "actual": actual},
        )
    updated = text.replace(old, new)
    path.write_text(updated, encoding="utf-8")
    return {
        "path": relpath(ctx.root, path),
        "replacements": actual,
        "diff": _unified_diff(text, updated, relpath(ctx.root, path)),
        "sha256": sha256_file(path),
    }


def replace_function_body(ctx: ToolContext) -> dict[str, object]:
    path = ctx.path(ctx.args["path"])
    function_name = str(ctx.args["function_name"])
    new_body = textwrap.dedent(str(ctx.args["body"])).strip("\n")
    first_body_line = next((line.strip() for line in new_body.splitlines() if line.strip()), "")
    if not first_body_line:
        raise ToolValidationError(
            "function body must contain at least one statement",
            details={"path": relpath(ctx.root, path), "function_name": function_name},
        )
    if re.match(r"^(async\s+def|def)\s+\w+\s*\(", first_body_line):
        raise ToolValidationError(
            "function body must contain statements, not a def line",
            details={
                "path": relpath(ctx.root, path),
                "function_name": function_name,
                "first_body_line": first_body_line[:160],
            },
        )
    foreign_comment = _first_foreign_comment_line(new_body)
    if foreign_comment:
        raise ToolValidationError(
            "function body contains non-Python comment syntax",
            details={
                "path": relpath(ctx.root, path),
                "function_name": function_name,
                "line": foreign_comment[:160],
            },
        )
    text = read_text_lossy(path)
    lines = text.splitlines()
    start = _find_function_start(lines, function_name)
    if start is None:
        raise ToolValidationError(
            f"function not found: {function_name}",
            details={
                "path": relpath(ctx.root, path),
                "function_name": function_name,
                "available_functions": _function_names(lines),
                "repo_candidates": _repo_function_candidates(ctx.root, function_name),
            },
        )
    indent = len(lines[start]) - len(lines[start].lstrip())
    body_start = start + 1
    body_end = body_start
    while body_end < len(lines):
        line = lines[body_end]
        stripped = line.strip()
        current_indent = len(line) - len(line.lstrip())
        if stripped and current_indent <= indent:
            break
        body_end += 1
    body_indent = " " * (indent + 4)
    replacement = [
        body_indent + body_line if body_line else ""
        for body_line in new_body.splitlines()
    ]
    updated_lines = lines[:body_start] + replacement + lines[body_end:]
    updated = "\n".join(updated_lines) + ("\n" if text.endswith("\n") else "")
    tree = _parse_python_or_raise(updated, relpath(ctx.root, path))
    _validate_function_name_loads(tree, function_name, relpath(ctx.root, path))
    path.write_text(updated, encoding="utf-8")
    return {
        "path": relpath(ctx.root, path),
        "function": function_name,
        "start_line": start + 1,
        "end_line": body_end,
        "changed": text != updated,
        "diff": _unified_diff(text, updated, relpath(ctx.root, path)),
        "sha256": sha256_file(path),
    }


def diff_file(ctx: ToolContext) -> dict[str, object]:
    snapshot = dict(ctx.args.get("snapshot", {}))
    path = ctx.path(str(ctx.args.get("path", snapshot.get("path", ""))))
    before = str(snapshot.get("text", ""))
    after = read_text_lossy(path)
    return {
        "path": relpath(ctx.root, path),
        "changed": before != after,
        "diff": _unified_diff(before, after, relpath(ctx.root, path)),
        "old_sha256": snapshot.get("sha256"),
        "new_sha256": sha256_file(path),
    }


def validate_no_marker(ctx: ToolContext) -> dict[str, object]:
    path = ctx.path(ctx.args["path"])
    marker = str(ctx.args["marker"])
    text = read_text_lossy(path)
    return {
        "path": relpath(ctx.root, path),
        "marker": marker,
        "present": marker in text,
        "ok": marker not in text,
    }


def rollback_if_regressed(ctx: ToolContext) -> dict[str, object]:
    snapshot = dict(ctx.args["snapshot"])
    tests_after = dict(ctx.args.get("tests_after", {}))
    path = ctx.path(str(snapshot["path"]))
    returncode = tests_after.get("returncode")
    if returncode == 0:
        return {
            "path": relpath(ctx.root, path),
            "restored": False,
            "reason": "post-patch tests passed",
            "tests_after": returncode,
        }
    path.write_text(str(snapshot["text"]), encoding="utf-8")
    return {
        "path": relpath(ctx.root, path),
        "restored": True,
        "reason": "post-patch tests failed; restored snapshot",
        "tests_after": returncode,
        "sha256": sha256_file(path),
    }


def restore_snapshot(ctx: ToolContext) -> dict[str, object]:
    snapshot = dict(ctx.args["snapshot"])
    path = ctx.path(str(snapshot["path"]))
    path.write_text(str(snapshot["text"]), encoding="utf-8")
    return {"path": relpath(ctx.root, path), "sha256": sha256_file(path), "restored": True}


def summarize_change(ctx: ToolContext) -> dict[str, object]:
    patch = dict(ctx.args.get("patch", {}))
    patches = [dict(item) for item in ctx.args.get("diffs", [])] or [patch]
    validation = dict(ctx.args.get("validation", {}))
    validations = [dict(item) for item in ctx.args.get("validations", [])] or [validation]
    rollback = dict(ctx.args.get("rollback", {}))
    rollbacks = [dict(item) for item in ctx.args.get("rollbacks", [])] or [rollback]
    tests_before = dict(ctx.args.get("tests_before", {}))
    tests_after = dict(ctx.args.get("tests_after", {}))
    if any(item.get("restored") for item in rollbacks):
        outcome = "rolled_back"
    elif (
        tests_before.get("returncode") not in (0, None)
        and tests_after.get("returncode") == 0
        and all(item.get("ok", True) for item in validations)
    ):
        outcome = "repaired"
    else:
        outcome = "changed"
    changed_paths = [str(item.get("path")) for item in patches if item.get("diff")]
    evidence = {
        "changed_paths": changed_paths,
        "changed_file_count": len(changed_paths),
        "validation_ok": all(item.get("ok", True) for item in validations),
        "tests_before": tests_before.get("returncode"),
        "tests_after": tests_after.get("returncode"),
        "rollback_restored": any(item.get("restored") for item in rollbacks),
        "changed": bool(changed_paths),
    }
    return {
        "outcome": outcome,
        "evidence": evidence,
        "summary": (
            f"{outcome}: {len(changed_paths)} file(s) changed; "
            f"tests {tests_before.get('returncode')} -> {tests_after.get('returncode')}"
        ),
    }


def apply_candidate(ctx: ToolContext) -> dict[str, object]:
    candidate = dict(ctx.args.get("candidate", {}))
    changed_files = dict(candidate.get("changed_files", {}))
    original_hashes = dict(candidate.get("original_hashes", {}))
    if not changed_files:
        raise ToolValidationError("candidate contains no changed files")
    protected_paths = [path for path in changed_files if _is_test_path(path)]
    if protected_paths:
        raise ToolValidationError(
            "candidate attempts to modify protected test files",
            details={"protected_paths": sorted(protected_paths)},
        )
    mismatches = []
    for relative, expected_hash in original_hashes.items():
        path = ctx.path(str(relative))
        actual_hash = sha256_file(path) if path.exists() else None
        if actual_hash != expected_hash:
            mismatches.append(
                {"path": str(relative), "expected_sha256": expected_hash, "actual_sha256": actual_hash}
            )
    if mismatches:
        raise ToolValidationError(
            "candidate precondition hashes do not match parent workspace",
            details={"mismatches": mismatches},
        )
    applied = []
    for relative, text in changed_files.items():
        path = ctx.path(str(relative))
        if path.suffix == ".py":
            _parse_python_or_raise(str(text), str(relative))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(text), encoding="utf-8")
        applied.append({"path": str(relative), "sha256": sha256_file(path)})
    return {
        "candidate_id": candidate.get("candidate_id"),
        "applied": applied,
        "changed_file_count": len(applied),
        "diff": candidate.get("diff", ""),
    }


def _find_function_start(lines: list[str], function_name: str) -> int | None:
    pattern = re.compile(rf"^\s*def\s+{re.escape(function_name)}\s*\(")
    for index, line in enumerate(lines):
        if pattern.match(line):
            return index
    return None


def _function_names(lines: list[str]) -> list[str]:
    names = []
    pattern = re.compile(r"^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
    for line in lines:
        match = pattern.match(line)
        if match:
            names.append(match.group(1))
    return names[:40]


def _repo_function_candidates(root, function_name: str) -> list[dict[str, object]]:
    candidates = []
    for path in text_files(root, limit=500):
        if path.suffix != ".py":
            continue
        lines = read_text_lossy(path, limit_chars=200_000).splitlines()
        start = _find_function_start(lines, function_name)
        if start is not None:
            candidates.append({"path": relpath(root, path), "line": start + 1})
    return candidates[:20]


def _first_foreign_comment_line(body: str) -> str | None:
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("//") or stripped.startswith("/*"):
            return stripped
    return None


def _parse_python_or_raise(text: str, path: str) -> ast.Module:
    try:
        return ast.parse(text)
    except SyntaxError as exc:
        raise ToolValidationError(
            "patched Python file is syntactically invalid",
            details={
                "path": path,
                "lineno": exc.lineno,
                "offset": exc.offset,
                "text": (exc.text or "").strip()[:200],
                "message": exc.msg,
            },
        ) from exc


def _validate_function_name_loads(tree: ast.Module, function_name: str, path: str) -> None:
    function = _find_function_node(tree, function_name)
    if function is None:
        return
    local_names = _function_bound_names(function)
    module_names = _module_bound_names(tree)
    loaded_names = _function_loaded_names(function)
    allowed = local_names | module_names | set(dir(builtins))
    undefined = sorted(name for name in loaded_names - allowed if not name.startswith("__"))
    if undefined:
        raise ToolValidationError(
            "function body references undefined names",
            details={
                "path": path,
                "function_name": function_name,
                "undefined_names": undefined[:20],
                "available_arguments": sorted(_argument_names(function)),
                "local_bindings": sorted(local_names)[:50],
                "module_bindings": sorted(module_names)[:50],
            },
        )


def _find_function_node(tree: ast.Module, function_name: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name == function_name:
            return node
    return None


def _argument_names(function: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    args = function.args
    names = {arg.arg for arg in args.posonlyargs + args.args + args.kwonlyargs}
    if args.vararg:
        names.add(args.vararg.arg)
    if args.kwarg:
        names.add(args.kwarg.arg)
    return names


def _function_bound_names(function: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    visitor = _FunctionBindingVisitor()
    for statement in function.body:
        visitor.visit(statement)
    return _argument_names(function) | visitor.names


def _function_loaded_names(function: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    visitor = _FunctionLoadVisitor()
    for statement in function.body:
        visitor.visit(statement)
    return visitor.names


def _module_bound_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for statement in tree.body:
        if isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names.add(statement.name)
        elif isinstance(statement, ast.Import):
            names.update(_imported_names(statement.names))
        elif isinstance(statement, ast.ImportFrom):
            names.update(_imported_names(statement.names))
        elif isinstance(statement, ast.Assign):
            for target in statement.targets:
                names.update(_store_names(target))
        elif isinstance(statement, ast.AnnAssign | ast.AugAssign):
            names.update(_store_names(statement.target))
    return names


def _imported_names(aliases: list[ast.alias]) -> set[str]:
    names = set()
    for alias in aliases:
        names.add(alias.asname or alias.name.split(".", 1)[0])
    return names


def _store_names(node: ast.AST) -> set[str]:
    names = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
            names.add(child.id)
    return names


class _FunctionBindingVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.names: set[str] = set()

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Store):
            self.names.add(node.id)

    def visit_Import(self, node: ast.Import) -> None:
        self.names.update(_imported_names(node.names))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self.names.update(_imported_names(node.names))

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.names.add(node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.names.add(node.name)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.names.add(node.name)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        return None


class _FunctionLoadVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.names: set[str] = set()

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load):
            self.names.add(node.id)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        return None

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        return None

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        return None

    def visit_Lambda(self, node: ast.Lambda) -> None:
        return None


def _unified_diff(before: str, after: str, path: str) -> str:
    return "\n".join(
        difflib.unified_diff(
            before.splitlines(),
            after.splitlines(),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
            lineterm="",
        )
    )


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
