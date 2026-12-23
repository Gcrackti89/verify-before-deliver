# verify-before-deliver

An open-source agent harness for Google's Physical-Engineering's Last Exam
(PLE) Kaggle hackathon, by Tajul Islam (solo entry, Bangladesh).

Built on Google's official `plan-verify` sample submission (Apache-2.0;
see LICENSE and the copyright headers in `serve.py` / `taskbridge.py`),
with three additions:

1. **Deterministic audit before verification** (`checks.py`). After the
   worker finishes, a stdlib-only audit script runs inside the task
   container: every deliverable path named in the task/plan is checked for
   existence and non-emptiness, text deliverables are scanned for
   placeholders (TODO/TBD/lorem ipsum) and broken numbers (NaN/inf), and
   the engineering units present are reported. The audit output goes to the
   verifier and into fix rounds, and an audit failure overrides a model
   PASS. Model turns are spent on engineering correctness, not on
   rediscovering missing files.
2. **MCP application tools.** The task's MCP servers are exposed through
   `mcp_find` / `mcp_call` tools for the planner and worker (the sample
   does not call MCP servers; world-environment tasks serve email,
   documents, spreadsheets, and CAD over MCP). The verifier may look tools
   up but not call them.
3. **Deliverable-contract prompts.** The planner must inventory input files
   and name where each controlling value comes from; the worker must
   compute with code, state units on every result, and never leave a
   placeholder; the verifier recomputes headline numbers independently and
   treats audit failures as established.

## How it works

`serve.py` runs three roles on the declared model
(`google-cloud/claude-opus-5-5` in `submission.yaml`):

1. **Planner** (read-only tools, first 10% of task time): inventories the
   task files and writes the deliverable contract, method, unit system,
   checks, and traps.
2. **Worker** (full tools): executes the plan, produces the deliverables,
   and summarizes key results with units and assumptions.
3. **Audit + verifier** (last 25% of task time): the deterministic audit
   runs, then a fresh verifier conversation checks deliverables against the
   task, plan, and audit. Gaps go back to the worker for up to two fix
   rounds while time remains.

## Status (honest)

- `kit validate` passes; `serve.py` starts and accepts WebSocket
  connections locally; `checks.py` has unit tests
  (`python3 -m unittest discover -s tests`, 9 tests).
- Dev-set artifacts are **not yet generated**: the official eval needs a
  Docker machine (the author's current machine has no Docker), a local
  model key for dev runs, and a Hugging Face read token for the gated
  29-task dev set. No dev scores are claimed until `eval/run.py` produces
  them.
- Local dev runs will document which local model and judge setup generated
  `artifacts/`, as the competition rules require; the submitted
  `model_api` is a Google-sponsored model and the entry contains no keys.

## Files

| File | Purpose |
|---|---|
| `serve.py` | Planner/worker/verifier loop, MCP tools, audit wiring |
| `checks.py` | Deterministic deliverable audit (stdlib only) |
| `taskbridge.py` | Serve protocol implementation (from the official sample) |
| `submission.yaml` | Entry name, model declaration, build/serve commands |
| `tests/test_checks.py` | Unit tests for the audit checks |
| `requirements.txt` | Pinned `openai` and `websockets` dependencies |
| `LICENSE` | Apache-2.0 |
