"""Command-line interface for RepoAgent."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from repoagent.checkpoint import JsonCheckpointStore
from repoagent.council_eval import council_result_to_json, evaluate_council_trials
from repoagent.eval import (
    evaluate,
    evaluate_repair,
    evaluate_repair_suite,
    prepare_repair_repo,
    prepare_sample_repo,
    REPAIR_SCENARIOS,
    result_to_json,
    run_agent,
    run_repair_agent,
)
from repoagent.models import OpenAICompatiblePlanner, RepairCouncilPlanner
from repoagent.observability import JsonlTracer
from repoagent.runtime import AgentRuntime
from repoagent.schema import AgentConfig
from repoagent.tools import build_registry
from repoagent.trace_inspector import render_trace_summary_markdown, summarize_trace


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="repoagent")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inventory_parser = subparsers.add_parser("inventory", help="Print registry inventory.")
    inventory_parser.add_argument("--query", default="", help="Optional candidate-selection query.")

    demo_parser = subparsers.add_parser("demo", help="Run deterministic demo against a sample repo.")
    demo_parser.add_argument("--target", type=Path, default=Path("work/demo-target"))
    demo_parser.add_argument("--trace", type=Path, default=Path("outputs/demo-trace.jsonl"))
    demo_parser.add_argument("--report", type=Path, default=Path("outputs/demo-report.md"))

    repair_parser = subparsers.add_parser("repair-demo", help="Run autonomous repair demo.")
    repair_parser.add_argument("--target", type=Path, default=Path("work/repair-target"))
    repair_parser.add_argument("--trace", type=Path, default=Path("outputs/repair-trace.jsonl"))
    repair_parser.add_argument("--report", type=Path, default=Path("outputs/repair-report.md"))
    repair_parser.add_argument("--scenario", default="slugify")
    repair_parser.add_argument("--planner", choices=["deterministic", "ollama"], default="deterministic")
    repair_parser.add_argument("--model", default="qwen2.5-coder:7b")
    repair_parser.add_argument("--base-url", default="http://localhost:11434/v1")
    repair_parser.add_argument("--timeout", type=float, default=180.0)
    repair_parser.add_argument("--max-steps", type=int, default=34)

    council_parser = subparsers.add_parser(
        "council-demo",
        help="Run the solution-free live-model autonomous repair council.",
    )
    council_parser.add_argument("--target", type=Path, default=Path("work/council-target"))
    council_parser.add_argument("--trace", type=Path, default=Path("outputs/council-trace.jsonl"))
    council_parser.add_argument("--report", type=Path, default=Path("outputs/council-report.md"))
    council_parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/council-checkpoint.json"),
    )
    council_parser.add_argument("--scenario", default="slugify")
    council_parser.add_argument("--model", default="qwen2.5-coder:7b")
    council_parser.add_argument("--delegate-model", default=None)
    council_parser.add_argument("--base-url", default="http://localhost:11434/v1")
    council_parser.add_argument("--timeout", type=float, default=180.0)
    council_parser.add_argument("--max-tokens", type=int, default=256)
    council_parser.add_argument("--delegate-max-tokens", type=int, default=256)
    council_parser.add_argument("--max-steps", type=int, default=40)
    council_parser.add_argument("--interrupt-after", type=int, default=None)
    council_parser.add_argument("--resume", action="store_true")

    council_eval_parser = subparsers.add_parser(
        "eval-council",
        help="Run solution-free live-model council trials and grade final repository state.",
    )
    council_eval_parser.add_argument("--target-root", type=Path, default=Path("work/council-eval"))
    council_eval_parser.add_argument("--output", type=Path, default=Path("outputs/council-eval.md"))
    council_eval_parser.add_argument("--trace-dir", type=Path, default=Path("outputs/council-trials"))
    council_eval_parser.add_argument("--scenarios", default="slugify,last-item,config-bool")
    council_eval_parser.add_argument("--trials", type=int, default=1)
    council_eval_parser.add_argument("--model", default="qwen2.5-coder:7b")
    council_eval_parser.add_argument("--delegate-model", default=None)
    council_eval_parser.add_argument("--base-url", default="http://localhost:11434/v1")
    council_eval_parser.add_argument("--timeout", type=float, default=180.0)
    council_eval_parser.add_argument("--max-tokens", type=int, default=256)
    council_eval_parser.add_argument("--delegate-max-tokens", type=int, default=256)
    council_eval_parser.add_argument("--with-baseline", action="store_true")

    eval_parser = subparsers.add_parser("eval", help="Run the evaluation harness.")
    eval_parser.add_argument("--target", type=Path, default=Path("work/eval-target"))
    eval_parser.add_argument("--output", type=Path, default=Path("outputs/eval-report.md"))
    eval_parser.add_argument("--trace", type=Path, default=None)

    repair_eval_parser = subparsers.add_parser("eval-repair", help="Run the repair evaluation harness.")
    repair_eval_parser.add_argument("--target", type=Path, default=Path("work/repair-eval-target"))
    repair_eval_parser.add_argument("--output", type=Path, default=Path("outputs/repair-eval-report.md"))
    repair_eval_parser.add_argument("--trace", type=Path, default=Path("outputs/repair-eval-trace.jsonl"))
    repair_eval_parser.add_argument("--scenario", default="slugify")

    repair_suite_parser = subparsers.add_parser("eval-repair-suite", help="Run all repair benchmarks.")
    repair_suite_parser.add_argument("--target-root", type=Path, default=Path("work/repair-suite"))
    repair_suite_parser.add_argument("--output", type=Path, default=Path("outputs/repair-suite-report.md"))
    repair_suite_parser.add_argument("--trace-dir", type=Path, default=Path("outputs"))

    ollama_parser = subparsers.add_parser("ollama-smoke", help="Ask local Ollama to choose one tool.")
    ollama_parser.add_argument("--model", default="qwen2.5-coder:7b")
    ollama_parser.add_argument("--base-url", default="http://localhost:11434/v1")
    ollama_parser.add_argument("--timeout", type=float, default=180.0)

    trace_parser = subparsers.add_parser(
        "trace-summary",
        help="Summarize a JSONL trace and optional checkpoint into reviewer-friendly evidence.",
    )
    trace_parser.add_argument("--trace", type=Path, required=True)
    trace_parser.add_argument("--checkpoint", type=Path, default=None)
    trace_parser.add_argument("--output", type=Path, default=None)
    trace_parser.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "inventory":
        registry = build_registry()
        tools = registry.select(args.query) if args.query else registry.all()
        print(f"tools={len(registry.all())} namespaces={len(registry.namespaces())}")
        for tool in tools:
            print(f"{tool.name}\t{tool.namespace}\t{tool.description}")
        return 0
    if args.command == "demo":
        prepare_sample_repo(args.target)
        state = run_agent(args.target, args.trace)
        generated = args.target / "REPOAGENT_REPORT.md"
        args.report.parent.mkdir(parents=True, exist_ok=True)
        if generated.exists():
            shutil.copy2(generated, args.report)
        print(f"status={state.status} steps={state.total_steps} trace={args.trace} report={args.report}")
        return 0 if state.status == "complete" else 1
    if args.command == "repair-demo":
        prepare_repair_repo(args.target, args.scenario)
        if args.planner == "ollama":
            if args.trace.exists():
                args.trace.unlink()
            scenario = REPAIR_SCENARIOS[args.scenario]
            focus_tool_names = (
                "plan.create",
                "repo.detect",
                "repo.test_discovery",
                "repo.risk_hotspots",
                "fs.tree",
                "fs.read_many",
                "fs.read_text",
                "code.api_surface",
                "code.summarize_file",
                "code.extract_symbols",
                "code.complexity_estimate",
                "code.find_todos",
                "code.format_python_ast",
                "quality.run_lint_python",
                "quality.run_tests",
                "quality.static_scan",
                "subagent.code_review",
                "patch.snapshot_file",
                "patch.replace_function_body",
                "patch.validate_no_marker",
                "patch.rollback_if_regressed",
                "patch.diff_file",
                "patch.summarize_change",
                "report.build_repair",
                "report.write_markdown",
            )
            runtime = AgentRuntime(
                root=args.target,
                registry=build_registry(),
                model=OpenAICompatiblePlanner(
                    model=args.model,
                    base_url=args.base_url,
                    timeout_seconds=args.timeout,
                    focus_tool_names=focus_tool_names,
                    repair_target_file=scenario.target_file,
                    repair_test_file=next(
                        (name for name in scenario.files if name.startswith("test_") or name.endswith("_test.py")),
                        None,
                    ),
                    repair_target_function=scenario.target_function,
                    repair_replacement_body=scenario.replacement_body,
                    repair_removed_marker=scenario.removed_marker,
                ),
                config=AgentConfig(
                    max_steps=args.max_steps,
                    compact_after=8,
                    candidate_tool_count=90,
                ),
                tracer=JsonlTracer(args.trace),
            )
            state = runtime.run(
                f"Repair the failing {args.scenario} tests with a minimal, evidence-backed code change."
            )
        else:
            state = run_repair_agent(args.target, args.trace, scenario_name=args.scenario)
        generated = args.target / "REPAIR_REPORT.md"
        args.report.parent.mkdir(parents=True, exist_ok=True)
        if generated.exists():
            shutil.copy2(generated, args.report)
        print(f"status={state.status} steps={state.total_steps} trace={args.trace} report={args.report}")
        return 0 if state.status == "complete" else 1
    if args.command == "council-demo":
        if not args.resume:
            prepare_repair_repo(args.target, args.scenario)
            if args.trace.exists():
                args.trace.unlink()
            if args.checkpoint.exists():
                args.checkpoint.unlink()
        runtime = AgentRuntime(
            root=args.target,
            registry=build_registry(),
            model=RepairCouncilPlanner(
                model=args.model,
                delegate_model=args.delegate_model,
                base_url=args.base_url,
                timeout_seconds=args.timeout,
                max_tokens=args.max_tokens,
                delegate_max_tokens=args.delegate_max_tokens,
                max_selection_attempts=6,
            ),
            config=AgentConfig(
                max_steps=args.max_steps,
                compact_after=8,
                candidate_tool_count=90,
                interrupt_after_steps=args.interrupt_after,
            ),
            tracer=JsonlTracer(args.trace),
            checkpoint_store=JsonCheckpointStore(args.checkpoint),
            role="repair-council-lead",
        )
        state = runtime.run(
            "Autonomously repair the failing tests in this unknown repository. Discover the root "
            "cause and author the repair without solution hints. Use independent investigators, "
            "repair workers, and adversarial verifiers; apply only an audited candidate.",
            resume=args.resume,
        )
        generated = args.target / "COUNCIL_REPORT.md"
        args.report.parent.mkdir(parents=True, exist_ok=True)
        if generated.exists():
            shutil.copy2(generated, args.report)
        print(
            f"status={state.status} steps={state.total_steps} trace={args.trace} "
            f"checkpoint={args.checkpoint} report={args.report}"
        )
        return 0 if state.status in {"complete", "interrupted"} else 1
    if args.command == "eval-council":
        result = evaluate_council_trials(
            target_root=args.target_root,
            output=args.output,
            trace_dir=args.trace_dir,
            model=args.model,
            delegate_model=args.delegate_model,
            base_url=args.base_url,
            timeout_seconds=args.timeout,
            max_tokens=args.max_tokens,
            delegate_max_tokens=args.delegate_max_tokens,
            trials_per_scenario=args.trials,
            scenario_names=[item.strip() for item in args.scenarios.split(",") if item.strip()],
            include_baseline=args.with_baseline,
        )
        print(council_result_to_json(result))
        return 0 if result.passed else 1
    if args.command == "eval":
        result = evaluate(args.target, args.output, args.trace)
        print(result_to_json(result))
        return 0 if result.passed else 1
    if args.command == "eval-repair":
        result = evaluate_repair(args.target, args.output, args.trace, scenario_name=args.scenario)
        print(result_to_json(result))
        return 0 if result.passed else 1
    if args.command == "eval-repair-suite":
        result = evaluate_repair_suite(args.target_root, args.output, args.trace_dir)
        print(result_to_json(result))
        return 0 if result.passed else 1
    if args.command == "ollama-smoke":
        registry = build_registry()
        planner = OpenAICompatiblePlanner(
            model=args.model,
            base_url=args.base_url,
            timeout_seconds=args.timeout,
        )
        from repoagent.schema import AgentState

        state = AgentState(
            objective="Choose the best first tool to inspect a repository before repairing tests.",
            root=Path.cwd(),
        )
        call = planner.next_call(state, registry.manifest(limit=12))
        if call is None:
            print("model chose to finish")
            return 1
        print(
            json.dumps(
                {"name": call.name, "arguments": call.arguments, "reason": call.reason},
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.command == "trace-summary":
        summary = summarize_trace(args.trace, args.checkpoint)
        rendered = (
            json.dumps(summary, indent=2, sort_keys=True)
            if args.json
            else render_trace_summary_markdown(summary)
        )
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered, encoding="utf-8")
        print(rendered)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
