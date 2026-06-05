# RepoAgent Trace Summary

- Trace: `outputs\council-receipt-guarded-live7-trace.jsonl`
- Checkpoint: `outputs\council-receipt-guarded-live7-checkpoint.json`
- Events: `110`
- Registered tools: `84`
- Namespaces: `10`
- Unique sessions: `4`
- Successful tool executions: `30`
- Failed tool executions: `0`
- Planner attempts: `41`
- Invalid planner attempts rejected: `9`
- Context compactions: `1`
- Resumes: `0`

## Sessions By Role

- `investigator`: `2`
- `repair-council-lead`: `1`
- `repair-worker`: `1`

## Checkpoint Evidence

- Parent status: `running`
- Parent steps: `5`
- Candidate attempts: `1`
- Successful candidates: `0`
- Approved verifications: `0`
- Final test return code: `1`
- Final lint ok: `None`

## Top Tools

- `fs.read_text`: `9`
- `repo.test_discovery`: `4`
- `quality.run_tests`: `4`
- `code.summarize_file`: `3`
- `code.api_surface`: `3`
- `quality.run_lint_python`: `2`
- `subagent.investigate_failure`: `2`
- `code.complexity_estimate`: `1`
- `code.import_graph`: `1`
- `subagent.repair_candidate`: `1`

## Rejected Model Attempts Sample

- step `7` tool `fs.read_text`: model selected a tool outside the provided manifest
- step `7` tool `fs.read_text`: model selected a tool outside the provided manifest
- step `8` tool `fs.read_text`: model selected a tool outside the provided manifest
- step `10` tool `fs.read_text`: model selected a tool outside the provided manifest
- step `10` tool `fs.read_text`: model selected a tool outside the provided manifest
- step `10` tool `fs.read_text`: model selected a tool outside the provided manifest
- step `10` tool `fs.read_text`: model selected a tool outside the provided manifest
- step `10` tool `fs.read_text`: model selected a tool outside the provided manifest
- step `10` tool `fs.read_text`: model selected a tool outside the provided manifest
