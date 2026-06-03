# RepoAgent

RepoAgent is a production-shaped autonomous agent for repository automation. It can inspect a
codebase, chain structured tool outputs, spawn an isolated review subagent, run quality checks, and
emit a triage report. The deeper demo repairs a broken repository by establishing failing tests,
applying a constrained patch, rerunning tests, and writing an evidence-backed report.

The project is intentionally dependency-light so it can be evaluated without cloud credentials.
The default model adapter is deterministic for demos and tests, while the runtime boundary expects a
model to choose tool names from the registry manifest. `CommandJsonPlanner` can delegate tool choice
to any external JSON-speaking model command; deterministic planners are used for reproducible evals.

## Quickstart

```powershell
python -m pip install -e .
python -m pytest
python -m repoagent.cli demo --target work/demo-target --trace outputs/demo-trace.jsonl --report outputs/demo-report.md
python -m repoagent.cli repair-demo --target work/repair-target --trace outputs/repair-trace.jsonl --report outputs/repair-report.md
python -m repoagent.cli eval --output outputs/eval-report.md
python -m repoagent.cli eval-repair --output outputs/repair-eval-report.md
python -m repoagent.cli eval-repair-suite --output outputs/repair-suite-report.md
```

## Local Model Demo

RepoAgent can use any OpenAI-compatible chat completions server for live tool selection. With
Ollama:

```powershell
ollama pull qwen2.5-coder:7b
python -m repoagent.cli ollama-smoke --model qwen2.5-coder:7b --timeout 240
python -m repoagent.cli repair-demo --planner ollama --model qwen2.5-coder:7b --scenario slugify --max-steps 35 --timeout 240 --trace outputs/ollama-repair-trace.jsonl --report outputs/ollama-repair-report.md
```

The deterministic planners remain the recommended path for reproducible evaluation; the Ollama path
demonstrates that the same runtime can hand the registry manifest and compacted state to a real local
model. The checked-in Ollama repair artifact shows a completed live model-driven repair: failing
tests, patch, passing tests, rollback check, diff, and report.

## What To Inspect

- `src/repoagent/runtime.py` contains the autonomous loop, context compaction, retries, rate
  limiting, structured references, and trace emission.
- `src/repoagent/tools/` contains 70+ tools across filesystem, repository, code, quality, patch,
  planning, reporting, external, and subagent namespaces.
- `src/repoagent/tools/patching.py` contains guarded edit tools that produce snapshots, diffs, and
  validation evidence.
- `src/repoagent/tools/subagent.py` creates a separate runtime with an isolated state and scoped
  read-only registry.
- `src/repoagent/models.py` contains both the repository review planner and the autonomous repair
  planner used by the benchmark, plus command-backed and OpenAI-compatible planners for external
  model control. The OpenAI-compatible planner supports dynamic action availability and loop
  rejection for local-model reliability.
- `tests/test_integration_long_horizon.py` verifies a single session crossing more than 20 tool
  calls, plus a multi-case before/after repair benchmark.
- `MEMO.md` is the required one-page memo.
