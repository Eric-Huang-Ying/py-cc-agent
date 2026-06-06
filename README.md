# py-cc-agent

`py-cc-agent` is a Python local coding-agent runtime inspired by two ideas:

- the small, linear agent loop popularized by `mini-swe-agent`
- the product architecture of Claude Code-style coding agents: typed tools,
  permissions, sessions, tasks, memory, extensions, and execution environments

It is not a fork of `mini-swe-agent` or Claude Code. The goal is to show how a
minimal coding-agent loop can be engineered into a local, inspectable, resumable
runtime for day-to-day software development.

## Highlights

- **Product-grade runtime loop**: model calls, tool calls, permission checks,
  transcript events, cost tracking, compaction, and stop reasons are handled by a
  single `AgentRuntime`.
- **Claude Code-like safety model**: permission modes include `default`,
  `ask-all`, `plan`, `yolo`, and `deny-writes`; structured rules can match by
  tool, command, path, or summary.
- **Durable sessions**: every model response, tool result, permission decision,
  runtime error, and metadata update is stored under `.py-cc-agent/sessions/`.
- **Recoverable long tasks**: sessions can be resumed by exact id, unique
  prefix, or `latest`; transcript repair and compact recovery reduce the risk
  of broken tool protocols after interruption.
- **Structured coding tools**: read, edit, write, patch, diff, diagnostics,
  grep, glob, file outline, memory, todo, PowerShell, and sub-agent tools are
  exposed through JSON-schema tool definitions.
- **Sub-agents and background tasks**: the `Agent` tool can run delegated work
  synchronously or in the background, with task records, logs, cancellation, and
  resume support.
- **Extensible by design**: project/global plugins can contribute slash
  commands, skills, hooks, and MCP servers.
- **Local-first environments**: supports local execution plus configurable
  Docker and SSH environments.
- **Windows-aware development**: global config and cache roots default to
  `D:\py-cc-agent` to avoid leaking runtime state into user-profile caches.

## Architecture

```mermaid
flowchart TD
  User[User prompt or slash command] --> CLI[Typer CLI / Rich UI]
  CLI --> Runtime[AgentRuntime]

  Runtime --> Context[ContextManager]
  Context --> SystemPrompt[System prompt<br/>project index + git status<br/>memory + skills]
  SystemPrompt --> Runtime

  Runtime --> Model[ModelProvider<br/>LiteLLM-compatible]
  Model --> Response[Assistant text + tool calls]
  Response --> Runtime

  Runtime --> Registry[ToolRegistry]
  Registry --> Builtins[Built-in tools<br/>Read/Edit/Patch/Diff<br/>Bash/PowerShell<br/>Diagnostics/Grep/Glob<br/>Memory/Todo/Agent/Task]
  Registry --> MCP[MCP tools]

  Runtime --> Permissions[PermissionManager]
  Permissions --> Rules[Modes + allow/deny rules<br/>workspace allowlist<br/>shell risk analysis]

  Runtime --> Env[Environment<br/>local / docker / ssh]
  Env --> ToolResult[Tool results]
  ToolResult --> Runtime

  Runtime --> Sessions[SessionStore<br/>JSONL transcript + metadata]
  Runtime --> Tasks[TaskManager<br/>background tasks + logs]
  Runtime --> Hooks[HookManager<br/>pre/post tool + session events]
  Runtime --> Compact[Compaction + resume recovery]
```

The core loop stays simple:

1. Build context for the current project.
2. Ask the model for the next response.
3. Validate requested tool calls.
4. Apply permission policy before state-changing actions.
5. Execute tools through the active environment.
6. Append every event to the session transcript.
7. Continue until the model returns a final answer or the runtime hits a stop
   condition.

## Compared With `mini-swe-agent`

`mini-swe-agent` is an excellent minimal baseline: it emphasizes a tiny linear
loop, independent shell actions, LiteLLM compatibility, and benchmark-oriented
deployability.

`py-cc-agent` keeps the linear-loop spirit, but adds the surrounding product
runtime that a local coding assistant needs for repeated daily use:

| Area | mini-swe-agent style | py-cc-agent focus |
| --- | --- | --- |
| Control flow | Minimal linear loop | Evented runtime with tool, permission, session, hook, task, and cost events |
| Tools | Shell-centric | Typed cc-style tools for file ops, patching, diff, diagnostics, memory, todos, tasks |
| Safety | Lightweight by design | Permission modes, remembered rules, workspace allowlist, shell risk analysis |
| Sessions | Trajectory/debug output | Durable JSONL sessions, resume, export, grep, stats, doctor, repair |
| Context | Linear history | Project index, git state, memory, skills, compaction, recovery context |
| Extensibility | Simple agent/environment/model components | Plugins, hooks, skills, MCP tool loading |
| Orchestration | Single agent run | Sub-agents, background tasks, cancel/resume, optional worktree isolation |

## Quick Start

Requirements:

- Python 3.11+
- `rg` and `git` recommended
- A LiteLLM-compatible model provider key, such as OpenAI-compatible DeepSeek or
  OpenAI

Install from the project root:

```powershell
cd D:\agent-learning-ladder\projects\py-cc-agent
conda run -n agent python -m pip install -e .[dev]
```

Run diagnostics:

```powershell
conda run -n agent pycc doctor
```

Run one non-interactive task:

```powershell
conda run -n agent pycc -p "Inspect this project"
```

Run interactively:

```powershell
conda run -n agent pycc
```

Resume previous work:

```powershell
conda run -n agent pycc -p "Continue the fix" --resume latest
conda run -n agent pycc resume latest
```

Emit structured JSON for automation:

```powershell
conda run -n agent pycc -p "Inspect this project" --output json
```

## Configure A Provider

Providers are stored under the global config root. Set `PYCC_AGENT_HOME` to
control where global config, plugins, MCP config, and runtime caches live.

Recommended PowerShell environment:

```powershell
$env:PYCC_AGENT_HOME = "D:\py-cc-agent"
$env:PIP_CACHE_DIR = "D:\py-cc-agent\pip-cache"
$env:RUFF_CACHE_DIR = "D:\py-cc-agent\ruff-cache"
```

Example OpenAI-compatible provider:

```powershell
conda run -n agent pycc config provider add openai gpt-4.1 `
  --api-key-env OPENAI_API_KEY `
  --context-window 1047576 `
  --input-cost-per-million 2 `
  --output-cost-per-million 8 `
  --tool-calls --json-mode
```

Example DeepSeek-style OpenAI-compatible provider:

```powershell
conda run -n agent pycc config provider add deepseek openai/deepseek-chat `
  --api-key-env DEEPSEEK_API_KEY `
  --base-url https://api.deepseek.com `
  --tool-calls --json-mode
```

Inside an interactive session, use `/model` to inspect the active provider,
declared capabilities, context window, and cost metadata.

## Core Capabilities

### Permissions

Permission modes:

- `default`: allow read-only tools; ask for writes and destructive commands.
- `ask-all`: ask before every tool call.
- `plan`: deny normal tools and only allow `ExitPlanMode`.
- `yolo`: allow tool calls unless blocked by workspace safety checks.
- `deny-writes`: allow reads and deny state-changing operations.

Structured permission rules:

```text
/permissions allow Write path=docs/*.md
/permissions deny Bash command=git push*
/permissions clear-rules
```

The permission manager also checks write paths discovered from tool inputs,
patch files, shell redirects, and PowerShell commands. Writes outside the
configured workspace allowlist are denied.

### Sessions

Session transcripts are stored as JSONL plus metadata under:

```text
.py-cc-agent/sessions/
```

Useful commands:

```powershell
conda run -n agent pycc sessions --cwd D:\repo
conda run -n agent pycc sessions show latest --cwd D:\repo
conda run -n agent pycc sessions export latest --format markdown --output D:\tmp\session.md --cwd D:\repo
conda run -n agent pycc sessions grep "permission" --role assistant --cwd D:\repo
conda run -n agent pycc sessions stats latest --format json --cwd D:\repo
conda run -n agent pycc sessions doctor latest --cwd D:\repo
```

`show` preserves corrupt JSONL lines as `corrupt_transcript_line` events instead
of silently dropping them. `resume` accepts `latest`, an exact id, or a unique
prefix.

### Context, Memory, And Compaction

Context assembly includes:

- lightweight project index
- git branch and status
- project/global instruction files
- project memory entries
- available skill metadata
- recent tool paths and artifacts during compact recovery

Memory commands:

```text
/memory write notes Use `conda run -n agent python -m pytest`
/memory read notes
/memory delete notes
```

Manual and automatic compaction rewrite long transcripts to a preserved system
message plus `compact_boundary` and recovery context, so resumed sessions start
from the compacted state instead of reloading stale pre-compaction turns.

### Sub-Agents And Tasks

The `Agent` tool can delegate work to sub-agents. Background tasks persist JSON
records and logs under:

```text
.py-cc-agent/tasks/
```

Inspect them in-session:

```text
/tasks
/tasks output TASK_ID
/tasks cancel TASK_ID
```

`TodoWrite` stores a structured project todo list at:

```text
.py-cc-agent/tasks/todo.yaml
```

Todos are normalized to `id`, `content`, `status`, `priority`, timestamps, and
source session/task ids. The runtime enforces at most one `in_progress` item.

### Execution Environments

Configure local, Docker, or SSH environments:

```powershell
conda run -n agent pycc config environment add-local dev --env-cwd D:\work
conda run -n agent pycc config environment add-docker linux python:3.12 --env-cwd /workspace
conda run -n agent pycc config environment add-ssh staging user@example.com --env-cwd /repo
conda run -n agent pycc config environment use dev
```

Use `/environment` in an interactive session to inspect or switch the active
runtime environment.

### Plugins, Skills, Hooks, And MCP

Local plugins live under global or project `plugins/` directories. A
`plugin.yaml` can contribute slash commands, skills, hooks, and MCP servers:

```yaml
name: demo
commands:
  hello:
    command: ["python", "hello.py"]
skills:
  - skills/review/SKILL.md
hooks:
  post_tool_use:
    - command: ["python", "post_hook.py"]
mcp:
  servers:
    demo:
      command: ["python", "mcp_server.py"]
```

Hook and command scripts receive JSON on stdin and may return JSON on stdout.
Hook failures are isolated and reported as hook feedback instead of crashing the
agent runtime.

MCP servers use stdio JSON-RPC. `pycc` initializes each server, calls
`tools/list`, and exposes returned tools as typed tools named like:

```text
mcp__SERVER__TOOL
```

Configure MCP globally under `D:\py-cc-agent\mcp.yaml` or per project under
`.py-cc-agent/mcp.yaml`:

```yaml
servers:
  demo:
    command: python
    args: ["mcp_server.py"]
    timeout: 30
```

## Slash Commands

Interactive sessions use a first-class slash command dispatcher:

```text
/model
/permissions
/mcp
/skills
/plugins
/agents
/tasks
/todos
/memory
/compact
/resume
/rewind
/sessions
/doctor
/clear
/exit
```

## Development And Verification

Run the test suite:

```powershell
conda run -n agent python -m pytest
```

Run lint:

```powershell
conda run -n agent python -m ruff check .
```

Run runtime checks:

```powershell
conda run -n agent pycc doctor
```

Current local verification status:

```text
pytest: 169 passed
pycc doctor: passed
```

See [`docs/core-loop-audit.md`](docs/core-loop-audit.md) for a focused audit of
the local single-user CLI core loop, evidence matrix, and smoke-test criteria.

## Project Layout

```text
src/pycc_agent/
  runtime/        AgentRuntime and transport events
  models/         LiteLLM-compatible model providers and fake test model
  tools/          Built-in tools, registry, schemas, patch utilities
  permissions/    Permission modes, rules, workspace safety
  sessions/       JSONL transcript storage, repair, metadata, resume
  context/        Project context, memory, instructions, compaction
  tasks/          Background task records, logs, todo persistence
  environments/   Local, Docker, and SSH execution abstractions
  extensions/     Plugin and skill loading
  mcp/            stdio MCP client and tool loader
  commands/       Slash command dispatcher
```

## Status

This project is a local single-user CLI runtime. It does not claim parity with
cloud, team, marketplace, OAuth, IDE, or hosted Claude Code products.

The implementation is intended as an engineering project and learning artifact:
it demonstrates how a small coding-agent loop can be expanded with safety,
durability, observability, and extensibility concerns.

## References

- [`mini-swe-agent`](https://github.com/SWE-agent/mini-swe-agent): minimal
  software-engineering agent baseline with a small linear loop and strong
  SWE-bench results.
- [mini-SWE-agent documentation](https://mini-swe-agent.com/latest/): CLI,
  model, environment, and agent reference.
- [Claude Code docs: How Claude Code works](https://code.claude.com/docs/en/how-claude-code-works):
  overview of the agentic loop, tools, sessions, permissions, context, and
  environments.
- [Claude Code docs: Hooks reference](https://code.claude.com/docs/en/hooks):
  lifecycle hooks around sessions, prompts, tool calls, compaction, and tasks.
- [Model Context Protocol: Tools](https://modelcontextprotocol.io/specification/2024-11-05/server/tools):
  tool discovery and invocation model used by MCP servers.
- [LiteLLM](https://docs.litellm.ai/): model-provider abstraction used for
  OpenAI-compatible and other LLM APIs.

## License

Add a license before publishing the repository publicly. If you want broad
reuse, MIT or Apache-2.0 are common choices for projects like this.
