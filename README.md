# RepoAgent

RepoAgent is a production-shaped autonomous agent for repository automation. It can inspect a
codebase, chain structured tool outputs, spawn an isolated review subagent, run quality checks, and
emit a triage report.

The project is intentionally dependency-light so it can be evaluated without cloud credentials.
The default model adapter is deterministic for demos and tests, while the runtime boundary expects a
model to choose tool names from the registry manifest.

## Quickstart

```powershell
python -m pip install -e .
python -m pytest
python -m repoagent.cli demo --target work/demo-target --trace outputs/demo-trace.jsonl --report outputs/demo-report.md
python -m repoagent.cli eval --output outputs/eval-report.md
```

## What To Inspect

- `src/repoagent/runtime.py` contains the autonomous loop, context compaction, retries, rate
  limiting, structured references, and trace emission.
- `src/repoagent/tools/` contains 60+ tools across filesystem, repository, code, quality, planning,
  reporting, external, and subagent namespaces.
- `src/repoagent/tools/subagent.py` creates a separate runtime with an isolated state and scoped
  read-only registry.
- `tests/test_integration_long_horizon.py` verifies a single session crossing more than 20 tool
  calls.
- `MEMO.md` is the required one-page memo.
