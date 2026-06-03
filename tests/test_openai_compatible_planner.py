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


def test_openai_compatible_planner_selects_tool_from_manifest(tmp_path: Path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), PlannerHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        planner = OpenAICompatiblePlanner(
            model="fake-coder",
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
        )
        state = AgentState(objective="inspect repo", root=tmp_path)
        call = planner.next_call(state, build_registry().manifest(limit=90))
    finally:
        server.shutdown()
        thread.join(timeout=5)

    assert call is not None
    assert call.name == "fs.tree"
    assert call.arguments == {"path": ".", "limit": 20}
