# MEMO

## What I Built

RepoAgent is a repository-automation and autonomous repair agent. I chose this domain because it
admits real depth in five focused days: broad tool choice, code inspection, test execution, patching,
subagent review, long-horizon state, and evidence-backed outcomes are all natural parts of the same
workflow. The runtime presents a model adapter with a searchable tool manifest and then executes the
selected tool generically; there is no hand-routed chain of conditionals. The registry currently
contains 77 tools across filesystem, repository, code, quality, patch, planning, reporting,
external, and subagent namespaces.

The main demo is a repair benchmark suite. Three fixtures start with different failing tests:
slug normalization, off-by-one sequence handling, and boolean config parsing. For each case the
agent inventories the repository, reads files via structured references, establishes a failing
baseline, delegates a focused cross-check to an isolated subagent, snapshots the target file, applies
a constrained function-body patch, reruns tests, rolls back automatically if tests regress, diffs
against the snapshot, composes patch/test evidence, and writes a repair report. Each parent session
spans more than 20 tool calls and compacts old observations into working memory while preserving
structured outputs in an evidence map for later verification.

## What I Cut

I cut hosted-provider integration, distributed execution, container sandboxing for untrusted
repositories, richer static analysis, and general multi-file repair. The CLI uses
deterministic planners so the evaluation is reproducible without credentials, but I included a
command-backed JSON planner and an OpenAI-compatible planner that can hand the same manifest and
compacted state to an external/local model process and accept the selected tool call through the same
runtime boundary. I verified that path with Ollama and `qwen2.5-coder:7b`: the local model selected
tools for a complete slug repair run, while the runtime enforced valid actions, loop rejection, and
evidence composition.

## With More Time

I would add three things first: a small benchmark suite of varied broken repositories, a sandboxed
execution layer for arbitrary user code, and a hosted LLM adapter evaluated against the deterministic
planner. After that I would add patch ranking, rollback-on-regression, coverage-guided edits, and a
trace UI for inspecting parent/subagent sessions side by side.

## Decision I Would Defend

I would defend reference-based tool composition over passing large JSON blobs through model context.
A reasonable alternative is to let the model paste whole prior outputs into later tool calls because
it is simpler to build. I chose references because they preserve structured composition while keeping
context bounded: the model can pass `{"$ref": {"id": "...", "path": "files"}}`, the runtime resolves
it from the artifact store, and context compaction can summarize observations without destroying data
needed by later tools.
