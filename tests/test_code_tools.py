from pathlib import Path

from repoagent.artifacts import ArtifactStore
from repoagent.observability import JsonlTracer
from repoagent.tools.base import ToolContext
from repoagent.tools.code import import_graph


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
