# MEMO

## What I Built

RepoAgent is a production-shaped autonomous repository-repair council. The lead model receives a
broken repository and a solution-free objective, selects from 84 tools across 10 namespaces, gathers
evidence, launches isolated investigators and repair workers in copied workspaces, sends candidates
to adversarial verifiers, ranks by environment outcomes, audits the winner, and applies only with
hash preconditions. The runtime owns typed errors, retries with exponential backoff, external-call
rate limiting, JSONL tracing, artifact references, durable checkpoints, and context compaction.

The strongest completed evidence is the checked-in council run that reaches final passing tests and
lint with 30 parent calls, 146 successful tool executions across parent/subagents, two successful
repair candidates, two verifier approvals, and 15 context compactions. The harder current frontier
is the `receipt-total` live run family: the local model initially edited tests or looped on one file;
trace-driven hardening now protects tests, sanitizes hallucinated provider args, follows
`code.import_graph` into `money.py`, preserves semantic file/test/import evidence through compaction,
and finishes cleanly after optional invalid tool chatter. The frontier still exposes synthesis limits
for the local 7B model on the multi-file repair.

## What I Cut

I cut OS-level sandboxing, distributed workers, a trace UI, broad live benchmarking, hosted-provider
credentials, semantic merge support for arbitrary edits, and parallel candidate execution. The
included benchmark replay suite is useful regression scaffolding, but the flagship claim is the live
hierarchical agent and the raw traces, including the failed candidates and guardrail revisions.

## With More Time

I would add container isolation and resource budgets first, then run repeated council-versus-single
agent trials across larger real repositories. Next I would add verifier-authored counter-tests,
confidence calibration from historical outcomes, parallel workers, and a browser trace viewer that
can replay decisions from checkpointed artifacts.

## Decision I Would Defend

I would defend isolated speculative repair plus outcome-based council selection over letting one
agent edit the parent directly. Direct editing is cheaper and a reasonable engineer might choose it.
I chose the council because production autonomy needs containment and falsification: workers can
fail in copies, verifiers judge concrete patches in fresh workspaces, ranking consumes structured
test evidence, and final apply is audited and hash-guarded. The cost is more inference; the benefit
is that model disagreement and failure become inspectable evidence instead of hidden risk.
