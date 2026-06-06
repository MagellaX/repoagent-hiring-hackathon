from pathlib import Path

from repoagent.artifacts import ArtifactStore
from repoagent.observability import JsonlTracer
from repoagent.tools.base import ToolContext
from repoagent.tools.quality import semantic_probe


def _context(root: Path) -> ToolContext:
    return ToolContext(
        root=root,
        args={},
        artifacts=ArtifactStore(),
        tracer=JsonlTracer(),
        session_id="test",
    )


def test_semantic_probe_rejects_float_money_rounding(tmp_path: Path):
    (tmp_path / "money.py").write_text(
        "def cents(amount: str) -> int:\n"
        "    return int(float(amount) * 100 + 0.5)\n",
        encoding="utf-8",
    )
    (tmp_path / "receipt.py").write_text(
        "from money import cents\n\n"
        "def receipt_total(lines):\n"
        "    return sum(cents(line['price']) * int(line['quantity']) for line in lines)\n",
        encoding="utf-8",
    )

    result = semantic_probe(_context(tmp_path))

    assert result["ok"] is False
    assert result["count"] == 2
    assert any(failure.get("value") == "1.005" for failure in result["failures"])


def test_semantic_probe_accepts_decimal_money_rounding(tmp_path: Path):
    (tmp_path / "money.py").write_text(
        "from decimal import Decimal, ROUND_HALF_UP\n\n"
        "def cents(amount: str) -> int:\n"
        "    return int((Decimal(amount) * Decimal('100')).quantize(Decimal('1'), rounding=ROUND_HALF_UP))\n",
        encoding="utf-8",
    )
    (tmp_path / "receipt.py").write_text(
        "from money import cents\n\n"
        "def receipt_total(lines):\n"
        "    return sum(cents(line['price']) * int(line['quantity']) for line in lines)\n",
        encoding="utf-8",
    )

    result = semantic_probe(_context(tmp_path))

    assert result["ok"] is True
    assert result["failures"] == []
