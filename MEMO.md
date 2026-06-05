# MEMO

## What I Built

RepoAgent is an autonomous repository-repair council. I chose repository repair because it admits
depth across every property in the brief without making those properties ornamental. The lead model
receives a broken repository and a solution-free objective. It selects from 84 registry tools across
10 namespaces, gathers evidence, and delegates two independent investigators. Repair workers then
operate in copied workspaces with isolated state and scoped tools. Successful candidates go to
separate adversarial verifier sessions. The parent ranks candidates from test outcomes and verifier
verdicts, audits the winner, and applies it only with original-file hash preconditions.

The runtime is provider-neutral and production-shaped, not production-grade: searchable tool metadata
rather than manual dispatch, typed errors, retries with exponential backoff, rate limiting for
external tools, JSONL observability, structured artifact references, bounded context compaction, and
durable checkpoints. Checkpoint loading chooses the newest valid atomic-write candidate, so a
completed tool call survives even if Windows blocks the final rename. Deterministic planners exist as
regression scaffolding; the flagship claim is the live local-model council.

The checked-in Ollama trace is the primary evidence. With no target-file or patch hint, the parent
completed 30 tool calls. It launched two investigators, attempted six isolated repair candidates,
found two independently passing candidates, obtained two adversarial approvals, ranked and audited a
winner, applied it to the parent, and passed final tests and lint. Across parent and subagent
contexts, the trace contains 146 successful tool executions and 15 context compactions. The
machine outcome grader reports PASS. The trace is intentionally unedited: failed repairs, malformed
model selections, escalation to the stronger model, interruptions, and recovery remain visible.
After the live run, I added a trace-summary command for reviewer inspection and expanded the
repeatable repair suite to four scenarios, including a coordinated two-file money/receipt repair.

## What I Cut

I cut container or VM isolation for untrusted repository execution, distributed workers, an
interactive trace replay UI, hosted-provider credentials, semantic merge handling for arbitrary
multi-file edits, and broad live-model benchmarking. The included outcome harness can run multiple
scenarios and trials, but I did not spend the window manufacturing a large benchmark result from slow
local inference. The completed live run, failure modes, recovery behavior, and harder deterministic
suite are the deeper artifact.

## With More Time

I would first add OS-level sandboxing and resource budgets, then run repeated council-versus-single-
agent trials across larger real repositories. Next I would add verifier-authored counter-tests,
confidence calibration from historical outcomes, parallel worker execution, and an operator trace UI
that can replay decisions from checkpointed artifacts.

## Decision I Would Defend

I would defend **isolated speculative repair followed by outcome-based selection before parent
mutation** over allowing one capable agent to edit the parent repository directly. Direct editing is
faster and cheaper, and a reasonable engineer might choose it. I chose the council because autonomy
in production needs a containment boundary and a falsification path. Workers can fail creatively
without corrupting the parent; verifiers judge the actual candidate in fresh workspaces; ranking
consumes structured test evidence; and the final apply is both audited and hash-guarded. This costs
more inference, but it turns model disagreement and failure into usable evidence instead of hidden
risk.
