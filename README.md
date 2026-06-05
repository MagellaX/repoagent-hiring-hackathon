# RepoAgent Repair Council

RepoAgent is a **production-shaped, not production-grade**, autonomous repository-repair system. Its
flagship workflow is a solution-free repair council: a lead model receives only a broken repository
and objective, delegates independent investigation and repair attempts into isolated workspaces,
sends viable candidates to adversarial verifiers, ranks them from environment outcomes, audits the
winner, and only then mutates the parent workspace.

The runtime exposes a searchable registry of **84 tools across 10 namespaces**. The model selects
tools from registry metadata; execution, reference resolution, retries, rate limiting, typed errors,
tracing, checkpointing, and context compaction remain generic runtime responsibilities.

## Flagship Evidence

The checked-in live run used local Ollama models with no target-file or solution hint:

| Evidence | Live result |
| --- | ---: |
| Parent council tool calls | 30 |
| Successful tool executions across all contexts | 146 |
| Isolated investigators | 2 |
| Isolated repair candidate attempts | 6, with 2 outcome-successful |
| Independent adversarial verifications | 2 approved |
| Context compactions across parent/subagents | 15 |
| Final parent tests and lint | PASS |
| Machine outcome grade | PASS |

The unedited trace includes invalid model choices, unsuccessful repairs, model escalation, context
compaction, and real crash recovery. In particular, the run resumed from a newer valid atomic
temporary checkpoint after Windows denied a checkpoint rename, preserving a successful tool result
instead of replaying it.

Primary artifacts:

- `outputs/council-live-trace.jsonl`: hierarchical parent/subagent trace
- `outputs/council-live-checkpoint.json`: resumable state and structured artifact store
- `outputs/council-live-report.md`: council decision and winning patch
- `outputs/council-live-eval.json`: outcome grade for the completed checkpoint
- `outputs/council-live-trace-summary.md`: reviewer-friendly summary generated from the trace

## Harder Frontier Evidence

The current high-risk push is `receipt-total`, a coordinated money/receipt repair where the live
local model is not handed a target file or patch. These raw traces are intentionally less polished
than the passing flagship run because they drove architectural hardening:

- `outputs/council-receipt-guarded-live7-trace.jsonl`: unedited live trace showing provider
  sanitization, isolated investigators, a repair worker, `code.import_graph`, a forced read of
  `money.py`, semantic context compaction, and an unsuccessful candidate.
- `outputs/council-receipt-guarded-live7-trace-summary.md`: generated summary of that frontier run.

The important evidence is behavioral: earlier receipt attempts edited protected tests or looped on
`receipt.py`; the hardened planner now blocks test edits, removes model-invented OpenAI fallback
providers, composes import-graph output into the next `fs.read_text`, and preserves file/test/import
facts through compaction. The remaining frontier is synthesis quality for the local 7B model on the
multi-file repair, not orchestration or evidence routing.

Repeatable benchmark evidence:

- `outputs/repair-suite-report.md`: 4/4 benchmark repair scenarios passed
- `outputs/repair-eval-receipt-total.md`: coordinated multi-file repair of `money.py` and
  `receipt.py`, completed in 35 tool calls

## Run It

```powershell
python -m pip install -e .
python -m pytest
repoagent inventory

ollama pull qwen2.5-coder:7b
ollama pull qwen2.5-coder:1.5b
repoagent council-demo --model qwen2.5-coder:7b --delegate-model qwen2.5-coder:1.5b `
  --scenario slugify --max-steps 44 --timeout 240 `
  --target work/council-target --trace outputs/council-trace.jsonl `
  --checkpoint outputs/council-checkpoint.json --report outputs/council-report.md

# Continue the same session after interruption or failure.
repoagent council-demo --resume --model qwen2.5-coder:7b --delegate-model qwen2.5-coder:1.5b `
  --max-steps 44 --timeout 240 --target work/council-target `
  --trace outputs/council-trace.jsonl --checkpoint outputs/council-checkpoint.json `
  --report outputs/council-report.md

# Run fresh solution-free, outcome-graded council trials.
repoagent eval-council --scenarios slugify --trials 1 --model qwen2.5-coder:7b `
  --delegate-model qwen2.5-coder:1.5b --timeout 240

# Run the repeatable four-scenario repair suite, including the multi-file receipt case.
repoagent eval-repair-suite --target-root work/repair-suite --output outputs/repair-suite-report.md `
  --trace-dir outputs

# Summarize an unedited JSONL trace for reviewer inspection.
repoagent trace-summary --trace outputs/council-live-trace.jsonl `
  --checkpoint outputs/council-live-checkpoint.json `
  --output outputs/council-live-trace-summary.md
```

## Requirement Map

- **50+ tools / 4+ namespaces:** 84 tools across code, council, external, filesystem, patch,
  planning, quality, repository, reporting, and subagent namespaces.
- **Real subagents:** investigators, repair workers, and verifiers each receive isolated state,
  copied workspaces, scoped registries, distinct session IDs, and return structured results.
- **Long horizon:** the live parent completed 30 calls while compacting observations into durable
  working memory and resolving later tool inputs from the artifact store. The frontier receipt runs
  additionally preserve semantic file excerpts, test failures, and import edges through compaction.
- **Production scaffolding:** JSONL observability, typed errors, exponential-backoff retries,
  external-call rate limiting, hash-preconditioned parent mutation, durable atomic checkpoints,
  outcome evaluation, trace summarization, and unit/integration tests.
- **Composable tools:** investigators feed workers; candidates feed verifiers and ranking; the
  ranked decision feeds audit; the audited candidate feeds guarded apply; the evidence chain feeds
  the council report through structured references. The benchmark replay planner also supports
  coordinated multi-file patch sequences.

## Inspect First

- `src/repoagent/runtime.py`: generic autonomous loop, composition, recovery, and observability
- `src/repoagent/models.py`: live-model selection, bounded context, stage guardrails, and escalation
- `src/repoagent/tools/subagent.py`: isolated investigator, repair-worker, and verifier runtimes
- `src/repoagent/tools/council.py`: outcome ranking and pre-mutation audit
- `src/repoagent/checkpoint.py`: crash-consistent checkpoint save and orphan recovery
- `src/repoagent/council_eval.py`: solution-free, outcome-based multi-trial evaluation
- `src/repoagent/trace_inspector.py`: compact evidence summaries generated from raw JSONL traces
- `MEMO.md`: scope, cuts, and the design decision I would defend
