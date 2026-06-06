from pathlib import Path

from repoagent.artifacts import ArtifactStore
from repoagent.observability import JsonlTracer
from repoagent.tools.base import ToolContext
from repoagent.tools.code import find_todos, import_graph, repair_context


def test_import_graph_resolves_local_module_paths(tmp_path: Path):
    (tmp_path / "money.py").write_text("def cents(amount):\n    return 0\n", encoding="utf-8")
    (tmp_path / "receipt.py").write_text(
        "from money import cents\n\n"
        "def receipt_total(lines):\n"
        "    return sum(cents(line['price']) for line in lines)\n",
        encoding="utf-8",
    )
    context = ToolContext(
        root=tmp_path,
        args={},
        artifacts=ArtifactStore(),
        tracer=JsonlTracer(),
        session_id="test",
    )

    graph = import_graph(context)

    assert graph["imports"]["receipt.py"] == ["money"]
    assert graph["local_imports"]["receipt.py"] == [
        {"module": "money", "names": ["cents"], "path": "money.py"}
    ]


def test_repair_context_composes_tests_imports_todos_and_source(tmp_path: Path):
    (tmp_path / "money.py").write_text(
        "def cents(amount):\n"
        "    # TODO: preserve decimal rounding semantics\n"
        "    return int(float(amount) * 100)\n",
        encoding="utf-8",
    )
    (tmp_path / "receipt.py").write_text(
        "from money import cents\n\n"
        "def receipt_total(lines):\n"
        "    # TODO: quantities matter for totals\n"
        "    return sum(cents(line['price']) for line in lines)\n",
        encoding="utf-8",
    )
    (tmp_path / "test_receipt.py").write_text(
        "from money import cents\n"
        "from receipt import receipt_total\n",
        encoding="utf-8",
    )
    context = ToolContext(
        root=tmp_path,
        args={},
        artifacts=ArtifactStore(),
        tracer=JsonlTracer(),
        session_id="test",
    )
    graph = import_graph(context)
    todos = find_todos(context)
    composed = repair_context(
        ToolContext(
            root=tmp_path,
            args={
                "tests": {
                    "stdout_tail": (
                        "FAILED test_receipt.py::test_cent_conversion_rounds_half_up_without_float_truncation\n"
                        "E AssertionError: assert 1001 == 1002 where 1001 = cents('10.015')\n"
                        "FAILED test_receipt.py::test_receipt_total_respects_quantity\n"
                        "E AssertionError: assert 375 == 1000 where 375 = receipt_total([...])\n"
                    )
                },
                "import_graph": graph,
                "todos": todos,
            },
            artifacts=ArtifactStore(),
            tracer=JsonlTracer(),
            session_id="test",
        )
    )

    candidate_paths = {item["path"] for item in composed["candidate_files"]}
    target_names = {item["name"] for item in composed["patch_targets"]}

    assert {"money.py", "receipt.py"}.issubset(candidate_paths)
    assert {"cents", "receipt_total"}.issubset(target_names)
    assert composed["composed_from"] == {"tests": True, "import_graph": True, "todos": True}
    assert "TODO" in composed["source_excerpts"]["money.py"]
