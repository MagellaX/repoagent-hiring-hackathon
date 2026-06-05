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
