# RepoAgent Trace Summary

- Trace: `outputs\council-live-trace.jsonl`
- Checkpoint: `outputs\council-live-checkpoint.json`
- Events: `643`
- Registered tools: `84`
- Namespaces: `10`
- Unique sessions: `16`
- Successful tool executions: `146`
- Failed tool executions: `14`
- Planner attempts: `237`
- Invalid planner attempts rejected: `65`
- Context compactions: `15`
- Resumes: `12`

## Sessions By Role

- `investigator`: `2`
- `repair-council-lead`: `1`
- `repair-worker`: `11`
- `verifier`: `2`

## Checkpoint Evidence

- Parent status: `complete`
- Parent steps: `30`
- Candidate attempts: `6`
- Successful candidates: `2`
- Approved verifications: `2`
- Final test return code: `0`
- Final lint ok: `True`

## Top Tools

- `quality.run_tests`: `34`
- `fs.read_text`: `28`
- `quality.run_lint_python`: `13`
- `repo.test_discovery`: `12`
- `code.extract_symbols`: `11`
- `fs.write_text`: `8`
- `subagent.repair_candidate`: `6`
- `code.summarize_file`: `5`
- `quality.static_scan`: `4`
- `repo.detect`: `3`
- `patch.replace_function_body`: `3`
- `council.rank_candidates`: `3`

## Rejected Model Attempts Sample

- step `5` tool `code.extract_symbols`: model selected a tool outside the provided manifest
- step `5` tool `code.extract_symbols`: model selected a tool outside the provided manifest
- step `5` tool `code.extract_symbols`: model selected a tool outside the provided manifest
- step `5` tool `code.extract_symbols`: model selected a tool outside the provided manifest
- step `5` tool `code.extract_symbols`: model selected a tool outside the provided manifest
- step `5` tool `code.extract_symbols`: model selected a tool outside the provided manifest
- step `7` tool `fs.read_text`: model omitted required tool arguments
- step `8` tool `fs.read_text`: model selected a tool outside the provided manifest
- step `9` tool `code.extract_symbols`: model selected a tool outside the provided manifest
- step `9` tool `code.extract_symbols`: model selected a tool outside the provided manifest
- step `10` tool `fs.read_text`: model selected a tool outside the provided manifest
- step `10` tool `code.extract_symbols`: model selected a tool outside the provided manifest
