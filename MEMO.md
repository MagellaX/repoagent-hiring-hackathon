# MEMO

## What I Built

RepoAgent is a production-shaped autonomous repository-repair council. A lead model receives a
broken repository and a solution-free objective, selects from 86 tools across 10 namespaces, gathers
evidence, launches isolated investigators and repair workers in copied workspaces, sends candidates
to adversarial verifiers, ranks by environment outcomes, audits the winner, and applies only with
hash preconditions. The registry is selected by semantic tool metadata, not a hand-routed chain of
conditionals.

The strongest completed evidence is `outputs/council-receipt-success12-*`: a live council run that
reaches final passing tests and lint with 23 parent steps, 53 successful tool executions across five
isolated sessions, one successful repair candidate, one verifier approval, one checkpoint resume, and
four context compactions. The more interesting frontier is `outputs/council-receipt-success19-*`: the
model tried to mutate `receipt.py` before reading imported `money.py`; the runtime rejected the gated
tool call, forced import evidence, recovered from repeated schema-echo tool selections, then used a
semantic probe to expose a float-rounding repair that visible tests did not catch. I converted that
failure into planner policy: after a failed money semantic probe, unrelated mutations are blocked and
float/round payloads are rejected in favor of a `Decimal` repair at `money.py:cents`.

## What I Cut

I cut OS-level sandboxing, distributed workers, a trace UI, broad live benchmarking, hosted-provider
credentials, semantic merge support for arbitrary edits, larger multi-repo trials, and parallel
candidate execution. The included replay/eval suite is regression scaffolding; the flagship claim is
the live hierarchical agent and the raw traces, including failed candidates and guardrail revisions.

## With More Time

I would add container isolation and resource budgets first, then run repeated council-versus-single
agent trials across larger real repositories. Next I would add verifier-authored counter-tests,
confidence calibration from historical outcomes, parallel workers, semantic patch merging, and a
browser trace viewer that can replay decisions from checkpointed artifacts.

## Decision I Would Defend

I would defend isolated speculative repair plus outcome-based council selection over letting one
agent edit the parent directly. Direct editing is cheaper and a reasonable engineer might choose it.
I chose the council because production autonomy needs containment and falsification: workers can
fail in copies, verifiers judge concrete patches in fresh workspaces, ranking consumes structured
test evidence, semantic probes can disprove shallow fixes, and final apply is audited and
hash-guarded. The cost is more inference; the benefit is that model disagreement and failure become
inspectable evidence instead of hidden risk.
