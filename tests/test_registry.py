import sys

from repoagent.models import CommandJsonPlanner
from repoagent.schema import AgentState
from repoagent.tools import build_registry


def test_registry_exposes_many_tools_across_namespaces():
    registry = build_registry()

    assert len(registry.all()) >= 50
    assert len(registry.namespaces()) >= 4
    assert {"fs", "repo", "code", "quality", "subagent"}.issubset(registry.namespaces())


def test_mutation_tool_manifests_expose_authoring_contracts():
    registry = build_registry()

    assert set(registry.get("patch.replace_function_body").input_schema["properties"]) >= {
        "path",
        "function_name",
        "body",
    }
    assert set(registry.get("fs.write_text").input_schema["properties"]) >= {"path", "text"}


def test_registry_search_selects_candidates_without_conditional_dispatch():
    registry = build_registry()

    selected = registry.select("run repository tests and quality checks", limit=8)
    names = {tool.name for tool in selected}

    assert "quality.run_tests" in names
    assert all(tool.name.startswith(f"{tool.namespace}.") for tool in registry.all())


def test_command_json_planner_uses_external_tool_choice_process(tmp_path):
    planner = CommandJsonPlanner(
        [
            sys.executable,
            "-c",
            (
                "import json,sys; "
                "request=json.load(sys.stdin); "
                "print(json.dumps({'name': request['tools'][0]['name'], "
                "'arguments': {}, 'reason': 'test model choice'}))"
            ),
        ]
    )
    registry = build_registry()
    state = AgentState(objective="choose a tool", root=tmp_path)

    call = planner.next_call(state, registry.manifest(limit=3))

    assert call is not None
    assert call.name == registry.manifest(limit=3)[0].name
    assert call.reason == "test model choice"
