# py-cc-agent Core Loop Audit

Date: 2026-06-05

Scope: local single-user CLI coding-agent core loop. This audit does not claim
feature parity with cloud, team, marketplace, OAuth, or full IDE products.

## Status

The local single-user CLI core loop is now close to product-complete for daily
coding-agent use:

- inspect code and project context
- search and outline files
- edit/write/patch with permission checks
- run Bash/PowerShell with structured risk analysis
- inspect diff and diagnostics
- preserve sessions and repair tool protocol damage
- compact and resume with recovery context
- use typed project memory with relevance ranking
- run subagents and background tasks
- show tool, permission, task, compact, and error status in the Rich CLI

## Evidence Matrix

| Area | Current evidence | Residual risk |
| --- | --- | --- |
| Runtime tool loop | `AgentRuntime` emits `model_start/model_delta/model_stop`, `tool_start/tool_progress/tool_result`, `permission_request`, compact and error events. Tests cover unknown tools, schema errors, permission denial/interruption, cancellation, long local coding loops, and protocol audit. | Tool progress is event-based, not a true streaming progress API from every tool. |
| Tool protocol closure | `SessionStore.repair()` closes missing tool results and rewrites orphan tool results. `sessions doctor` and slash doctor cover protocol issues. | Repair is conservative; it cannot infer lost real tool output. |
| Permissions and safety | Bash/PowerShell risk categories cover readonly, write, delete, network, package install, permission changes, git push, background, and unknown. Workspace allowlist blocks write paths outside the project, including shell redirects and patch files. | Shell parsing is structured and conservative but not a full POSIX/PowerShell AST interpreter. |
| Patch/diff | `Patch` supports dry-run, metadata, unified diff apply, and workspace path checks. `Diff` reports structured changed files, additions, deletions, and untracked files. | Binary diff stats collapse unknown numstat values to zero. |
| Diagnostics | Python diagnostics use compileall, ruff, pyright, and pytest collection. JS/TS diagnostics use local `tsc` and `eslint` when available, without installing packages or using network. | JS/TS coverage depends on local project tooling and config. |
| File outline | Python AST outline plus JS/TS/JSX/TSX and Markdown outline. | JS/TS outline is regex-based rather than a full language-server AST. |
| Memory/context | Typed memory supports user, feedback, project, reference; exact-token relevance ranking; path/tag/title/body weights; context priority budgeting; compact recovery with relevant memory and recent tool files/artifacts. | No vector database; ranking is deterministic lexical relevance. |
| TUI/CLI | Rich permission prompt, status events, richer tool result details, task status summaries, last log, worktree info, slash commands for sessions/tasks/memory/doctor. | It remains a line-oriented Rich CLI, not a full-screen Textual/Ink UI. |
| DeepSeek/OpenAI-compatible | DeepSeek profile normalization, provider tests, tool-call replay/repair, message normalization, error categorization, provider smoke commands. | Real DeepSeek availability depends on external API status and account limits. |
| D-drive environment | `doctor` checks `PYCC_AGENT_HOME`, pip/ruff/pytest/python temp caches, and scans common C-drive cache paths. | External tools can still create unrelated caches outside pycc control. |

## Verification Commands

Run from `D:\agent-learning-ladder\projects\py-cc-agent`:

```powershell
$env:PYCC_AGENT_HOME='D:\py-cc-agent'
$env:PIP_CACHE_DIR='D:\py-cc-agent\pip-cache'
$env:RUFF_CACHE_DIR='D:\py-cc-agent\ruff-cache'
$env:PYTEST_CACHE_DIR='D:\py-cc-agent\pytest-cache'
$env:PYTHONPYCACHEPREFIX='D:\py-cc-agent\pycache'
$env:TMP='D:\py-cc-agent\tmp'
$env:TEMP='D:\py-cc-agent\tmp'
$env:PYTHONIOENCODING='utf-8'

conda run -n agent python -m ruff check .
conda run -n agent python -m pytest
conda run -n agent pycc --cwd D:\agent-learning-ladder\projects\py-cc-agent doctor
```

Current latest result:

```text
ruff check: passed
pytest: 169 passed
pycc doctor: passed
C cache scan: no pycc/ruff/pytest pip cache hits
```

## Final Smoke

Workspace:

```text
D:\agent-learning-ladder\projects\pycc-core-loop-final-smoke
```

Command:

```powershell
pycc -p "Read calculator.py, fix the add function bug, inspect the diff, run Diagnostics on calculator.py, run python calculator.py, and summarize the changed file plus verification commands." --cwd D:\agent-learning-ladder\projects\pycc-core-loop-final-smoke --permission-mode yolo --output json
```

Result:

```text
session_id=baaa31d930f54d0098ec77617151788d
stopped_reason=completed
turns=4
```

Post-smoke checks:

```text
pycc sessions doctor baaa31d930f54d0098ec77617151788d: no tool protocol issues
python calculator.py: 5
git diff: return a - b -> return a + b
```

## Closeout Criteria

This goal can be considered complete for the local single-user CLI core loop
once one final smoke confirms:

- a fresh `pycc -p` coding workflow can read, edit, diff, diagnose, and run a
  command without tool protocol errors
- `pycc sessions doctor latest` reports no tool protocol issues
- `pycc doctor` remains green for D-drive cache and DeepSeek configuration

Status: complete for the scoped local single-user CLI core loop.

Full cc parity remains out of scope for this audit.
