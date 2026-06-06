from pathlib import Path

from repoagent.models import ModelAdapter
from repoagent.runtime import AgentRuntime
from repoagent.schema import AgentConfig, AgentState, Observation, ToolCall, ToolManifestEntry, ToolResult
from repoagent.tools import build_registry


class NoopModel(ModelAdapter):
    def next_call(self, state: AgentState, manifest: list[ToolManifestEntry]) -> ToolCall | None:
        return None


def test_compaction_preserves_semantic_file_and_import_evidence(tmp_path: Path):
    state = AgentState(objective="repair failing tests", root=tmp_path)
    state.observations = [
        Observation(
            call=ToolCall("fs.read_text", {"path": "money.py"}),
            result=ToolResult(
                tool_name="fs.read_text",
                call_id="call_read_money",
                output={
                    "path": "money.py",
                    "text": "from decimal import Decimal\n\n"
                    "def cents(amount):\n"
                    "    return int((Decimal(amount) * 100).to_integral_value())\n",
                },
            ),
            step=1,
        ),
        Observation(
            call=ToolCall("code.import_graph", {}),
            result=ToolResult(
                tool_name="code.import_graph",
                call_id="call_import_graph",
                output={
                    "imports": {"receipt.py": ["money"]},
                    "local_imports": {
                        "receipt.py": [
                            {
                                "module": "money",
                                "names": ["cents"],
                                "path": "money.py",
                            }
                        ]
                    },
                },
            ),
            step=2,
        ),
        Observation(
            call=ToolCall("quality.run_tests", {}),
            result=ToolResult(
                tool_name="quality.run_tests",
                call_id="call_tests",
                output={
                    "returncode": 1,
                    "stdout_tail": "FAILED test_receipt.py::test_receipt_total_respects_quantity",
                    "stderr_tail": "",
                },
            ),
            step=3,
        ),
        Observation(
            call=ToolCall("quality.semantic_probe", {}),
            result=ToolResult(
                tool_name="quality.semantic_probe",
                call_id="call_semantic",
                output={
                    "ok": False,
                    "count": 1,
                    "contracts": [
                        {
                            "probe": "money.cents_decimal_half_up",
                            "contract": "convert decimal strings with exact ROUND_HALF_UP",
                        }
                    ],
                    "failures": [
                        {
                            "probe": "money.cents_decimal_half_up",
                            "value": "10.015",
                            "expected": 1002,
                            "actual": 1001,
                        }
                    ],
                },
            ),
            step=4,
        ),
        Observation(
            call=ToolCall("repo.test_discovery", {}),
            result=ToolResult(
                tool_name="repo.test_discovery",
                call_id="call_discovery",
                output={"tests": ["test_receipt.py"]},
            ),
            step=5,
        ),
        Observation(
            call=ToolCall("code.api_surface", {}),
            result=ToolResult(
                tool_name="code.api_surface",
                call_id="call_api",
                output={"public_symbols": []},
            ),
            step=6,
        ),
        Observation(
            call=ToolCall("fs.read_text", {"path": "receipt.py"}),
            result=ToolResult(
                tool_name="fs.read_text",
                call_id="call_read_receipt",
                output={"path": "receipt.py", "text": "from money import cents\n"},
            ),
            step=7,
        ),
    ]
    runtime = AgentRuntime(
        root=tmp_path,
        registry=build_registry(),
        model=NoopModel(),
        config=AgentConfig(compact_after=3),
    )

    runtime._compact_if_needed(state)

    memory = state.working_memory[-1]
    assert "money.py" in memory
    assert "def cents" in memory
    assert "local_imports" in memory
    assert "test_receipt_total_respects_quantity" in memory
    assert "money.cents_decimal_half_up" in memory
    assert "10.015" in memory
    assert "ROUND_HALF_UP" in memory
