"""Filesystem namespace tools."""

from __future__ import annotations

import ast
import json
import shutil
import tomllib

from repoagent.errors import ToolValidationError
from repoagent.registry import ToolRegistry, ToolSpec
from repoagent.tools.base import ToolContext, read_text_lossy, relpath, sha256_file, text_files


def _schema(**properties: str) -> dict[str, object]:
    return {
        "type": "object",
        "properties": {key: {"type": value} for key, value in properties.items()},
    }


def register(registry: ToolRegistry) -> None:
    def add(name: str, description: str, handler, output: dict[str, object], **inputs: str) -> None:
        registry.register(
            ToolSpec(
                name=f"fs.{name}",
                namespace="fs",
                description=description,
                input_schema=_schema(**inputs),
                output_schema=output,
                handler=handler,
                tags={"filesystem", name},
            )
        )

    add("stat", "Return file or directory metadata.", stat, {"type": "object"}, path="string")
    add("list", "List direct children of a directory.", list_dir, {"type": "object"}, path="string")
    add("tree", "Return a bounded recursive file tree.", tree, {"type": "object"}, path="string")
    add("glob", "Find paths matching a glob pattern.", glob, {"type": "object"}, pattern="string")
    add("read_text", "Read one UTF-8 text file.", read_text, {"type": "object"}, path="string")
    add("read_many", "Read many UTF-8 text files.", read_many, {"type": "object"}, paths="array")
    add("write_text", "Write a UTF-8 text file.", write_text, {"type": "object"}, path="string", text="string")
    add("append_text", "Append UTF-8 text to a file.", append_text, {"type": "object"}, path="string", text="string")
    add("copy_file", "Copy one file to another path.", copy_file, {"type": "object"}, src="string", dst="string")
    add("move_file", "Move one file to another path.", move_file, {"type": "object"}, src="string", dst="string")
    add("delete_file", "Delete a file within the workspace.", delete_file, {"type": "object"}, path="string")
    add("mkdir", "Create a directory within the workspace.", mkdir, {"type": "object"}, path="string")
    add("hash_file", "Return the SHA-256 hash for a file.", hash_file, {"type": "object"}, path="string")
    add("line_count", "Count lines in a text file.", line_count, {"type": "object"}, path="string")
    add("search_text", "Search repository text files for a pattern.", search_text, {"type": "object"}, pattern="string")
    add("replace_text", "Replace text in one file.", replace_text, {"type": "object"}, path="string", old="string", new="string")
    add("read_json", "Read a JSON file.", read_json, {"type": "object"}, path="string")
    add("write_json", "Write a JSON file.", write_json, {"type": "object"}, path="string", data="object")
    add("read_toml", "Read a TOML file.", read_toml, {"type": "object"}, path="string")
    add("safe_path_check", "Validate that a path remains under the workspace root.", safe_path_check, {"type": "object"}, path="string")


def stat(ctx: ToolContext) -> dict[str, object]:
    path = ctx.path(ctx.args.get("path"))
    return {
        "path": relpath(ctx.root, path) if path.exists() else str(ctx.args.get("path", ".")),
        "exists": path.exists(),
        "is_file": path.is_file(),
        "is_dir": path.is_dir(),
        "size": path.stat().st_size if path.exists() else 0,
    }


def list_dir(ctx: ToolContext) -> dict[str, object]:
    path = ctx.path(ctx.args.get("path"))
    entries = []
    for child in sorted(path.iterdir(), key=lambda item: item.name):
        entries.append({"path": relpath(ctx.root, child), "is_dir": child.is_dir(), "size": child.stat().st_size})
    return {"path": relpath(ctx.root, path), "entries": entries}


def tree(ctx: ToolContext) -> dict[str, object]:
    path = ctx.path(ctx.args.get("path"))
    limit = int(ctx.args.get("limit", 200))
    files = []
    for file_path in text_files(path, limit=limit):
        files.append(relpath(ctx.root, file_path))
    return {"root": relpath(ctx.root, path), "files": files, "count": len(files)}


def glob(ctx: ToolContext) -> dict[str, object]:
    pattern = str(ctx.args.get("pattern", "**/*"))
    matches = [relpath(ctx.root, path) for path in ctx.root.glob(pattern) if path.is_file()]
    return {"pattern": pattern, "matches": sorted(matches)}


def read_text(ctx: ToolContext) -> dict[str, object]:
    path = ctx.path(ctx.args["path"])
    return {"path": relpath(ctx.root, path), "text": read_text_lossy(path)}


def read_many(ctx: ToolContext) -> dict[str, object]:
    paths = ctx.args.get("paths", [])
    limit = int(ctx.args.get("limit", 20))
    documents = []
    for raw in list(paths)[:limit]:
        path = ctx.path(str(raw))
        if path.is_file():
            documents.append({"path": relpath(ctx.root, path), "text": read_text_lossy(path)})
    return {"documents": documents, "count": len(documents)}


def write_text(ctx: ToolContext) -> dict[str, object]:
    path = ctx.path(ctx.args["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    text = str(ctx.args.get("text", ""))
    if path.suffix == ".py":
        _validate_python_text(text, relpath(ctx.root, path))
    before = read_text_lossy(path) if path.is_file() else None
    path.write_text(text, encoding="utf-8")
    return {
        "path": relpath(ctx.root, path),
        "bytes": len(text.encode("utf-8")),
        "changed": before != text,
    }


def append_text(ctx: ToolContext) -> dict[str, object]:
    path = ctx.path(ctx.args["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    text = str(ctx.args.get("text", ""))
    with path.open("a", encoding="utf-8") as handle:
        handle.write(text)
    return {"path": relpath(ctx.root, path), "bytes_appended": len(text.encode("utf-8"))}


def copy_file(ctx: ToolContext) -> dict[str, object]:
    src = ctx.path(ctx.args["src"])
    dst = ctx.path(ctx.args["dst"])
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return {"src": relpath(ctx.root, src), "dst": relpath(ctx.root, dst)}


def move_file(ctx: ToolContext) -> dict[str, object]:
    src = ctx.path(ctx.args["src"])
    dst = ctx.path(ctx.args["dst"])
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    return {"src": relpath(ctx.root, src), "dst": relpath(ctx.root, dst)}


def delete_file(ctx: ToolContext) -> dict[str, object]:
    path = ctx.path(ctx.args["path"])
    existed = path.exists()
    if path.is_file():
        path.unlink()
    return {"path": relpath(ctx.root, path), "deleted": existed}


def mkdir(ctx: ToolContext) -> dict[str, object]:
    path = ctx.path(ctx.args["path"])
    path.mkdir(parents=True, exist_ok=True)
    return {"path": relpath(ctx.root, path), "exists": path.exists()}


def hash_file(ctx: ToolContext) -> dict[str, object]:
    path = ctx.path(ctx.args["path"])
    return {"path": relpath(ctx.root, path), "sha256": sha256_file(path)}


def line_count(ctx: ToolContext) -> dict[str, object]:
    path = ctx.path(ctx.args["path"])
    text = read_text_lossy(path)
    return {"path": relpath(ctx.root, path), "lines": len(text.splitlines())}


def search_text(ctx: ToolContext) -> dict[str, object]:
    pattern = str(ctx.args["pattern"])
    matches = []
    for path in text_files(ctx.root):
        text = read_text_lossy(path, limit_chars=60_000)
        if pattern.lower() in text.lower():
            lines = [
                {"line": index, "text": line.strip()[:200]}
                for index, line in enumerate(text.splitlines(), start=1)
                if pattern.lower() in line.lower()
            ][:10]
            matches.append({"path": relpath(ctx.root, path), "lines": lines})
    return {"pattern": pattern, "matches": matches, "count": len(matches)}


def replace_text(ctx: ToolContext) -> dict[str, object]:
    path = ctx.path(ctx.args["path"])
    old = str(ctx.args.get("old", ""))
    new = str(ctx.args.get("new", ""))
    text = read_text_lossy(path)
    updated = text.replace(old, new)
    if path.suffix == ".py":
        _validate_python_text(updated, relpath(ctx.root, path))
    path.write_text(updated, encoding="utf-8")
    return {"path": relpath(ctx.root, path), "replacements": text.count(old)}


def read_json(ctx: ToolContext) -> dict[str, object]:
    path = ctx.path(ctx.args["path"])
    return {"path": relpath(ctx.root, path), "data": json.loads(path.read_text(encoding="utf-8"))}


def write_json(ctx: ToolContext) -> dict[str, object]:
    path = ctx.path(ctx.args["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ctx.args.get("data", {}), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"path": relpath(ctx.root, path)}


def read_toml(ctx: ToolContext) -> dict[str, object]:
    path = ctx.path(ctx.args["path"])
    return {"path": relpath(ctx.root, path), "data": tomllib.loads(path.read_text(encoding="utf-8"))}


def safe_path_check(ctx: ToolContext) -> dict[str, object]:
    path = ctx.path(ctx.args.get("path"))
    return {"path": str(path), "safe": True}


def _validate_python_text(text: str, path: str) -> None:
    try:
        ast.parse(text)
    except SyntaxError as exc:
        raise ToolValidationError(
            "written Python file is syntactically invalid",
            details={
                "path": path,
                "lineno": exc.lineno,
                "offset": exc.offset,
                "text": (exc.text or "").strip()[:200],
                "message": exc.msg,
            },
        ) from exc
