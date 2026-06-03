# RepoAgent

RepoAgent is a production-shaped autonomous agent for repository automation and repair. It can
inspect a codebase, chain structured tool outputs, spawn an isolated review subagent, run quality
checks, apply guarded patches, and emit an evidence-backed report.

The project is intentionally dependency-light so it can be evaluated without cloud credentials.
The flagship path uses a local OpenAI-compatible model server through Ollama; deterministic planners
exist as regression harnesses for repeatable tests. In both cases the runtime boundary is the same:
a model receives a searchable manifest and compacted state, selects one tool call, and the runtime
executes it generically.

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

## Flagship Local Model Demo

RepoAgent can use any OpenAI-compatible chat completions server for live tool selection. With
Ollama:

```powershell
ollama pull qwen2.5-coder:7b
python -m repoagent.cli ollama-smoke --model qwen2.5-coder:7b --timeout 240
python -m repoagent.cli repair-demo --planner ollama --model qwen2.5-coder:7b --scenario slugify --max-steps 35 --timeout 240 --trace outputs/ollama-repair-trace.jsonl --report outputs/ollama-repair-report.md
```

The checked-in Ollama artifact is the primary evidence. It shows a live local model completing a
28-tool-call parent repair session with 31 raw planner attempts, 2 invalid model choices rejected by
the runtime, 4 context compactions, a real isolated subagent session, failing tests, a guarded patch,
passing tests, rollback check, diff, diagnostic gates, and a final report.

## What To Inspect

- `src/repoagent/runtime.py` contains the autonomous loop, context compaction, retries, rate
  limiting, structured references, and trace emission.
- `src/repoagent/tools/` contains 70+ tools across filesystem, repository, code, quality, patch,
  planning, reporting, external, and subagent namespaces.
- `src/repoagent/tools/patching.py` contains guarded edit tools that produce snapshots, diffs, and
  validation evidence.
- `src/repoagent/tools/subagent.py` creates a separate runtime with an isolated state and scoped
  read-only registry.
- `src/repoagent/models.py` contains command-backed and OpenAI-compatible planners for external
  model control. The Ollama planner records raw model attempts, dynamically gates valid actions, and
  rejects loops while leaving the model in charge of tool selection.
- `tests/test_integration_long_horizon.py` verifies a single session crossing more than 20 tool
  calls, plus a multi-case before/after repair benchmark.
- `MEMO.md` is the required one-page memo.
