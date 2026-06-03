# MEMO

## What I Built

RepoAgent is a repository-automation and autonomous repair agent. I chose this domain because it
admits real depth in five focused days: broad tool choice, code inspection, test execution, patching,
subagent review, long-horizon state, and evidence-backed outcomes are all natural parts of the same
workflow. The runtime presents a model adapter with a searchable tool manifest and then executes the
selected tool generically; there is no hand-routed chain of conditionals. The registry currently
contains 77 tools across filesystem, repository, code, quality, patch, planning, reporting,
external, and subagent namespaces.

The flagship artifact is the Ollama-driven repair trace checked into `outputs/`. A local
`qwen2.5-coder:7b` model completed a 28-tool-call parent session: repository detection, test
discovery, API-surface analysis, failing baseline, target/test reads, code summaries, isolated
subagent review, lint/static/risk gates, snapshot, guarded function-body patch, post-patch tests,
syntax/lint validation, rollback check, diff, composed evidence, and report writing. The trace also
records 31 raw model attempts, including two invalid choices rejected by the runtime before the model
recovered. A deterministic three-case repair suite remains as regression scaffolding for repeatable
tests, not as the product claim.

## What I Cut

I cut hosted-provider integration, distributed execution, container sandboxing for untrusted
repositories, richer static analysis, and general multi-file repair. I also cut broad live-model
benchmarking across many local models; the 7B Ollama path is the credible live run, while the
deterministic planners are there to keep CI and regression evaluation stable without credentials.

## With More Time

I would add three things first: a benchmark suite of varied broken repositories, a sandboxed
execution layer for arbitrary user code, and a hosted LLM adapter evaluated against the same trace
schema as the Ollama path. After that I would add patch ranking, coverage-guided edits, and a trace
UI for inspecting parent/subagent sessions side by side.

## Decision I Would Defend

I would defend reference-based tool composition over passing large JSON blobs through model context.
A reasonable alternative is to let the model paste whole prior outputs into later tool calls because
it is simpler to build. I chose references because they preserve structured composition while keeping
context bounded: the model can pass `{"$ref": {"id": "...", "path": "files"}}`, the runtime resolves
it from the artifact store, and context compaction can summarize observations without destroying data
needed by later tools.
