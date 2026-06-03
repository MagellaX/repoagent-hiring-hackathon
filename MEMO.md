# MEMO

RepoAgent is an autonomous repository-automation and repair agent. I chose this domain because it
makes the brief testable without outside services while still exercising the hard parts: broad tool
choice, long-horizon state, subagent boundaries, production scaffolding, and a meaningful before/after
result. The runtime asks a model adapter for structured tool calls against a searchable registry
manifest; execution is generic and does not route by hand. The registry currently exposes more than
seventy tools across filesystem, repository, code, quality, patch, planning, reporting, external, and
subagent namespaces.

The most substantive component is the runtime/registry/evidence boundary. Tools declare schemas,
output kinds, retry behavior, external-call flags, and search metadata. The agent loop resolves
structured references from previous tool results, enforces path boundaries, rate-limits external
tools, applies exponential backoff for retryable failures, emits JSONL traces, and compacts context
into working memory once the observation window grows. A separate evidence map preserves structured
outputs for verification without putting old observations back into model context. Subagent
orchestration is implemented as a real tool: it starts a new AgentRuntime with its own session id,
artifact store, working memory, and scoped read-only registry, then returns a structured review
result to the parent.

The deeper demo is an autonomous repair benchmark. The fixture starts with failing slug-normalization
tests. The agent inventories the repo, runs tests to establish a failing baseline, asks an isolated
subagent for a cross-check, snapshots the file, applies one constrained function-body patch, validates
the broken marker is gone, reruns tests, diffs against the snapshot, and writes an evidence-backed
repair report. What I cut: a hosted API-specific adapter, distributed task queues, container
sandboxing for untrusted repositories, and a richer static-analysis engine. The CLI/eval harness
uses deterministic planners so reviewers can reproduce behavior without credentials. I also included
a command-backed JSON planner that can hand the manifest and compacted state to any external model
process and accept the selected tool call back through the same runtime boundary.

One decision I would defend is keeping tool composition reference-based instead of passing large
JSON blobs directly through the model context. A reasonable alternative is to let the model paste
entire prior outputs into later calls because it is simpler to implement. I chose references because
they preserve structured composition while keeping context bounded: a model can pass
`{"$ref": {"id": "...", "path": "files"}}`, the runtime resolves it from the artifact store, and
context compaction can summarize observations without destroying data needed by later tools.
