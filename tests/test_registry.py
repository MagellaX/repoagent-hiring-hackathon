from repoagent.tools import build_registry


def test_registry_exposes_many_tools_across_namespaces():
    registry = build_registry()

    assert len(registry.all()) >= 50
    assert len(registry.namespaces()) >= 4
    assert {"fs", "repo", "code", "quality", "subagent"}.issubset(registry.namespaces())


def test_registry_search_selects_candidates_without_conditional_dispatch():
    registry = build_registry()

    selected = registry.select("run repository tests and quality checks", limit=8)
    names = {tool.name for tool in selected}

    assert "quality.run_tests" in names
    assert all(tool.name.startswith(f"{tool.namespace}.") for tool in registry.all())
