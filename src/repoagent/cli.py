"""Command-line interface for RepoAgent."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from repoagent.eval import (
    evaluate,
    evaluate_repair,
    prepare_repair_repo,
    prepare_sample_repo,
    result_to_json,
    run_agent,
    run_repair_agent,
)
from repoagent.tools import build_registry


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

    eval_parser = subparsers.add_parser("eval", help="Run the evaluation harness.")
    eval_parser.add_argument("--target", type=Path, default=Path("work/eval-target"))
    eval_parser.add_argument("--output", type=Path, default=Path("outputs/eval-report.md"))
    eval_parser.add_argument("--trace", type=Path, default=None)

    repair_eval_parser = subparsers.add_parser("eval-repair", help="Run the repair evaluation harness.")
    repair_eval_parser.add_argument("--target", type=Path, default=Path("work/repair-eval-target"))
    repair_eval_parser.add_argument("--output", type=Path, default=Path("outputs/repair-eval-report.md"))
    repair_eval_parser.add_argument("--trace", type=Path, default=Path("outputs/repair-eval-trace.jsonl"))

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
        prepare_repair_repo(args.target)
        state = run_repair_agent(args.target, args.trace)
        generated = args.target / "REPAIR_REPORT.md"
        args.report.parent.mkdir(parents=True, exist_ok=True)
        if generated.exists():
            shutil.copy2(generated, args.report)
        print(f"status={state.status} steps={state.total_steps} trace={args.trace} report={args.report}")
        return 0 if state.status == "complete" else 1
    if args.command == "eval":
        result = evaluate(args.target, args.output, args.trace)
        print(result_to_json(result))
        return 0 if result.passed else 1
    if args.command == "eval-repair":
        result = evaluate_repair(args.target, args.output, args.trace)
        print(result_to_json(result))
        return 0 if result.passed else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
