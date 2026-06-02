# MEMO

RepoAgent is an autonomous repository-automation agent. I chose this domain because it makes the
brief testable without outside services while still exercising the hard parts: broad tool choice,
long-horizon state, subagent boundaries, and production scaffolding. The runtime asks a model
adapter for structured tool calls against a searchable registry manifest; execution is generic and
does not route by hand. The registry currently exposes more than fifty tools across filesystem,
repository, code, quality, planning, reporting, external, and subagent namespaces.

The most substantive component is the runtime/registry boundary. Tools declare schemas, output
kinds, retry behavior, external-call flags, and search metadata. The agent loop resolves structured
references from previous tool results, enforces path boundaries, rate-limits external tools,
applies exponential backoff for retryable failures, emits JSONL traces, and compacts context into
working memory once the observation window grows. Subagent orchestration is implemented as a real
tool: it starts a new AgentRuntime with its own session id, artifact store, working memory, and a
scoped read-only tool registry, then returns a structured review result to the parent.

What I cut: a hosted API model adapter, distributed task queues, durable database storage for
traces/artifacts, and a richer static-analysis engine. The CLI and eval harness use a deterministic
planner so reviewers can reproduce behavior without credentials, but the model interface is already
separated from execution. With more time I would add an OpenAI/Anthropic adapter, sandboxed
container execution for untrusted repositories, coverage-guided code edits, and a web UI for
inspecting nested traces.

One decision I would defend is keeping tool composition reference-based instead of passing large
JSON blobs directly through the model context. A reasonable alternative is to let the model paste
entire prior outputs into later calls because it is simpler to implement. I chose references because
they preserve structured composition while keeping context bounded: a model can pass
`{"$ref": {"id": "...", "path": "files"}}`, the runtime resolves it from the artifact store, and
context compaction can summarize observations without destroying data needed by later tools.
