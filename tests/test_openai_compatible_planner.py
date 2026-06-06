import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from repoagent.models import OpenAICompatiblePlanner
from repoagent.schema import AgentState
from repoagent.tools import build_registry


class PlannerHandler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        length = int(self.headers["Content-Length"])
        request = json.loads(self.rfile.read(length).decode("utf-8"))
        assert request["model"] == "fake-coder"
        assert request["max_tokens"] == 123
        response = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "name": "fs.tree",
                                "arguments": {"path": ".", "limit": 20},
                                "reason": "inspect repository files first",
                            }
                        )
                    }
                }
            ]
        }
        body = json.dumps(response).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):  # noqa: A002
        return


class FallbackPlannerHandler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        length = int(self.headers["Content-Length"])
        request = json.loads(self.rfile.read(length).decode("utf-8"))
        if request["model"] == "fast-model":
            selection = {"name": "missing.tool", "arguments": {}}
        else:
            selection = {"name": "fs.tree", "arguments": {"path": "."}}
        body = json.dumps(
            {"choices": [{"message": {"content": json.dumps(selection)}}]}
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):  # noqa: A002
        return


class FlakyJsonPlannerHandler(BaseHTTPRequestHandler):
    calls = 0

    def do_POST(self):  # noqa: N802
        self.__class__.calls += 1
        if self.__class__.calls == 1:
            body = b"{malformed"
        else:
            body = json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {"name": "fs.tree", "arguments": {"path": "."}}
                                )
                            }
                        }
                    ]
                }
            ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):  # noqa: A002
        return


class AlwaysInvalidPlannerHandler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        selection = {"name": "missing.tool", "arguments": {}}
        body = json.dumps(
            {"choices": [{"message": {"content": json.dumps(selection)}}]}
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):  # noqa: A002
        return


class SchemaEchoThenActionPlannerHandler(BaseHTTPRequestHandler):
    calls = 0

    def do_POST(self):  # noqa: N802
        type(self).calls += 1
        if type(self).calls == 1:
            selection = {
                "name": "quality.run_tests",
                "namespace": "quality",
                "description": "Run pytest if a test suite is present.",
                "input_schema": {"type": "object", "properties": {}},
                "output_schema": {"type": "object"},
                "retryable": True,
                "external": False,
            }
        else:
            selection = {"name": "fs.tree", "arguments": {"path": ".", "limit": 20}}
        body = json.dumps(
            {"choices": [{"message": {"content": json.dumps(selection)}}]}
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):  # noqa: A002
        return


class AlwaysSchemaEchoPlannerHandler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        selection = {
            "name": "fs.read_text",
            "namespace": "fs",
            "description": "Read one UTF-8 text file.",
            "input_schema": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
            },
            "output_schema": {"type": "object"},
            "retryable": False,
            "external": False,
        }
        body = json.dumps(
            {"choices": [{"message": {"content": json.dumps(selection)}}]}
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):  # noqa: A002
        return


def test_openai_compatible_planner_selects_tool_from_manifest(tmp_path: Path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), PlannerHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        planner = OpenAICompatiblePlanner(
            model="fake-coder",
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
            max_tokens=123,
        )
        state = AgentState(objective="inspect repo", root=tmp_path)
        call = planner.next_call(state, build_registry().manifest(limit=90))
    finally:
        server.shutdown()
        thread.join(timeout=5)

    assert call is not None
    assert call.name == "fs.tree"
    assert call.arguments == {"path": ".", "limit": 20}


def test_openai_compatible_planner_escalates_after_validation_loop(tmp_path: Path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), FallbackPlannerHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        planner = OpenAICompatiblePlanner(
            model="fast-model",
            fallback_model="strong-model",
            fallback_after_attempt=1,
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
            max_selection_attempts=3,
            focus_tool_names=("fs.tree",),
        )
        state = AgentState(objective="inspect repo", root=tmp_path)
        call = planner.next_call(state, build_registry().manifest(limit=90))
        trace = planner.consume_trace_events()
    finally:
        server.shutdown()
        thread.join(timeout=5)

    assert call is not None
    assert call.name == "fs.tree"
    assert trace[-1]["model"] == "strong-model"


def test_openai_compatible_planner_retries_malformed_provider_json(tmp_path: Path):
    FlakyJsonPlannerHandler.calls = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), FlakyJsonPlannerHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        planner = OpenAICompatiblePlanner(
            model="fake-coder",
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
            focus_tool_names=("fs.tree",),
        )
        call = planner.next_call(
            AgentState(objective="inspect repo", root=tmp_path),
            build_registry().manifest(limit=90),
        )
    finally:
        server.shutdown()
        thread.join(timeout=5)

    assert call is not None
    assert call.name == "fs.tree"
    assert FlakyJsonPlannerHandler.calls == 2


def test_openai_compatible_planner_finishes_after_invalid_optional_selections(tmp_path: Path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), AlwaysInvalidPlannerHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        planner = OpenAICompatiblePlanner(
            model="fake-coder",
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
            focus_tool_names=("fs.tree",),
            max_selection_attempts=2,
        )
        call = planner.next_call(
            AgentState(objective="already has enough evidence", root=tmp_path),
            build_registry().manifest(limit=90),
        )
        trace = planner.consume_trace_events()
    finally:
        server.shutdown()
        thread.join(timeout=5)

    assert call is None
    assert trace[-1]["finish"] is True
    assert "required evidence was collected" in str(trace[-1]["reason"])


def test_openai_compatible_planner_rejects_schema_echo_before_no_arg_tool(tmp_path: Path):
    calls = {"count": 0}

    class LocalSchemaEchoThenActionPlannerHandler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            calls["count"] += 1
            if calls["count"] == 1:
                selection = {
                    "name": "quality.run_tests",
                    "namespace": "quality",
                    "description": "Run pytest if a test suite is present.",
                    "input_schema": {"type": "object", "properties": {}},
                    "output_schema": {"type": "object"},
                    "retryable": True,
                    "external": False,
                }
            else:
                selection = {"name": "fs.tree", "arguments": {"path": ".", "limit": 20}}
            body = json.dumps(
                {"choices": [{"message": {"content": json.dumps(selection)}}]}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), LocalSchemaEchoThenActionPlannerHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        planner = OpenAICompatiblePlanner(
            model="fake-coder",
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
            focus_tool_names=("quality.run_tests", "fs.tree"),
            max_selection_attempts=2,
        )
        call = planner.next_call(
            AgentState(objective="inspect repo", root=tmp_path),
            build_registry().manifest(limit=90),
        )
        trace = planner.consume_trace_events()
    finally:
        server.shutdown()
        thread.join(timeout=5)

    assert call is not None
    assert call.name == "fs.tree"
    assert trace[0]["valid"] is False
    assert "echoed a tool schema" in str(trace[0]["error"])


def test_openai_compatible_planner_recovers_schema_echo_loop_to_unread_import(tmp_path: Path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), AlwaysSchemaEchoPlannerHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        planner = OpenAICompatiblePlanner(
            model="fake-coder",
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
            focus_tool_names=(
                "fs.read_text",
                "code.import_graph",
                "code.find_todos",
                "code.repair_context",
                "quality.run_tests",
                "patch.replace_function_body",
            ),
            max_selection_attempts=2,
            required_arguments_by_tool={"fs.read_text": ("path",)},
            mutation_tool_names=("patch.replace_function_body",),
            pre_mutation_required_tools=(
                "quality.run_tests",
                "fs.read_text",
                "code.import_graph",
                "code.find_todos",
                "code.repair_context",
            ),
            require_source_read_before_mutation=True,
            require_imported_source_read_before_mutation=True,
        )
        state = AgentState(objective="repair receipt failures", root=tmp_path)
        state.result_ids_by_tool["quality.run_tests"] = ["tests"]
        state.outputs_by_result_id["tests"] = {"returncode": 1}
        state.result_ids_by_tool["fs.read_text"] = ["test_read", "receipt_read"]
        state.outputs_by_result_id["test_read"] = {"path": "test_receipt.py"}
        state.outputs_by_result_id["receipt_read"] = {"path": "receipt.py"}
        state.result_ids_by_tool["code.import_graph"] = ["graph"]
        state.outputs_by_result_id["graph"] = {
            "local_imports": {
                "receipt.py": [
                    {"module": "money", "names": ["cents"], "path": "money.py"}
                ]
            }
        }
        state.result_ids_by_tool["code.find_todos"] = ["todos"]
        state.outputs_by_result_id["todos"] = {"todos": []}
        state.result_ids_by_tool["code.repair_context"] = ["dossier"]
        state.outputs_by_result_id["dossier"] = {"patch_targets": []}

        call = planner.next_call(state, build_registry().manifest(limit=90))
        trace = planner.consume_trace_events()
    finally:
        server.shutdown()
        thread.join(timeout=5)

    assert call is not None
    assert call.name == "fs.read_text"
    assert call.arguments == {"path": "money.py"}
    assert trace[-1]["recovered_from_invalid_model_selections"] is True


def test_openai_compatible_planner_recovery_never_authors_mutation(tmp_path: Path):
    planner = OpenAICompatiblePlanner(
        mutation_tool_names=("patch.replace_function_body",),
        pre_mutation_required_tools=(
            "quality.run_tests",
            "fs.read_text",
            "code.import_graph",
            "code.find_todos",
            "code.repair_context",
        ),
        require_imported_source_read_before_mutation=True,
    )
    state = AgentState(objective="repair receipt failures", root=tmp_path)
    state.result_ids_by_tool["quality.run_tests"] = ["tests"]
    state.outputs_by_result_id["tests"] = {"returncode": 1}
    state.result_ids_by_tool["fs.read_text"] = ["receipt_read", "money_read"]
    state.outputs_by_result_id["receipt_read"] = {"path": "receipt.py"}
    state.outputs_by_result_id["money_read"] = {"path": "money.py"}
    state.result_ids_by_tool["code.import_graph"] = ["graph"]
    state.outputs_by_result_id["graph"] = {
        "local_imports": {
            "receipt.py": [
                {"module": "money", "names": ["cents"], "path": "money.py"}
            ]
        }
    }
    state.result_ids_by_tool["code.find_todos"] = ["todos"]
    state.outputs_by_result_id["todos"] = {"todos": []}
    state.result_ids_by_tool["code.repair_context"] = ["dossier"]
    state.outputs_by_result_id["dossier"] = {"patch_targets": [{"path": "money.py", "name": "cents"}]}

    manifest = [
        entry
        for entry in build_registry().manifest(limit=90)
        if entry.name in {"patch.replace_function_body", "fs.read_text"}
    ]

    assert planner._invalid_attempt_recovery_call(
        state,
        manifest,
        ["schema echo loop"],
    ) is None


def test_openai_compatible_planner_recovers_unique_schema_shaped_selection():
    planner = OpenAICompatiblePlanner()
    manifest = [
        entry
        for entry in build_registry().manifest(limit=90)
        if entry.name in {"repo.dependency_files", "subagent.repair_candidate"}
    ]
    selection = {
        "focus": "repair",
        "investigations": [],
        "model": "worker",
        "base_url": "http://localhost",
        "timeout_seconds": 60,
        "max_tokens": 256,
        "fallback_model": "lead",
    }

    assert planner._infer_tool_name_from_shape(selection, manifest) == "subagent.repair_candidate"


def test_openai_compatible_planner_reads_tool_input_envelope_arguments():
    planner = OpenAICompatiblePlanner()
    selection = {
        "tool": "patch.replace_function_body",
        "input": {
            "path": "money.py",
            "function_name": "cents",
            "body": "return 100",
        },
    }

    assert planner._selection_name(selection) == "patch.replace_function_body"
    assert planner._selection_arguments(selection) == {
        "path": "money.py",
        "function_name": "cents",
        "body": "return 100",
    }


def test_openai_compatible_planner_rejects_placeholder_mutations(tmp_path: Path):
    planner = OpenAICompatiblePlanner(mutation_tool_names=("fs.write_text",))
    state = AgentState(objective="repair failing tests", root=tmp_path)

    error = planner._repair_progress_error(
        state,
        "fs.write_text",
        {"path": "money.py", "text": "// Your corrected code here"},
    )

    assert error == "mutation payload contains placeholder text; author concrete code from evidence"


def test_openai_compatible_planner_compacts_patch_payloads_without_losing_outcomes():
    planner = OpenAICompatiblePlanner()
    raw_diff = "--- a/module.py\n+++ b/module.py\n-old\n+new"
    compacted = planner._trim_output(
        {
            "candidate_id": "candidate-one",
            "changed_file_count": 1,
            "diff": raw_diff,
            "tests": {
                "returncode": 0,
                "stdout_tail": "passed\n" * 200,
            },
        }
    )

    assert compacted["candidate_id"] == "candidate-one"
    assert compacted["changed_file_count"] == 1
    assert compacted["diff"] == {
        "chars": len(raw_diff),
        "lines": 4,
        "omitted": True,
    }
    assert compacted["tests"]["returncode"] == 0
    assert raw_diff not in json.dumps(compacted)
