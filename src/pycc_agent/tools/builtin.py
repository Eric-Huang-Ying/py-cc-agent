from __future__ import annotations

import ast
import difflib
import glob as globlib
import json
import os
import re
import shlex
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path, PurePosixPath

import pathspec

from pycc_agent.context import MemoryStore
from pycc_agent.tasks import TodoStore
from pycc_agent.tools.base import BaseTool, ToolContext, ToolResult
from pycc_agent.tools.patch_utils import summarize_patch
from pycc_agent.tools.safety import (
    classify_command_risk,
    command_permission_summary,
    is_dangerous_command,
    is_readonly_command,
)


def _environment_path(context: ToolContext, raw_path: str) -> str:
    if context.environment.name == "local":
        return str((context.cwd / raw_path).resolve())
    path = PurePosixPath(raw_path)
    if path.is_absolute():
        return str(path)
    env_cwd = str(getattr(context.environment, "cwd", "."))
    return str(PurePosixPath(env_cwd) / path)


def _unified_diff(original: str, updated: str, *, path: str) -> str:
    return "\n".join(
        difflib.unified_diff(
            original.splitlines(),
            updated.splitlines(),
            fromfile=f"{path} (before)",
            tofile=f"{path} (after)",
            lineterm="",
        )
    )


def _ast_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_ast_name(node.value)}.{node.attr}"
    if isinstance(node, ast.Subscript):
        return _ast_name(node.value)
    if isinstance(node, ast.Constant):
        return repr(node.value)
    return type(node).__name__


def _args(args: ast.arguments) -> str:
    names = [arg.arg for arg in args.posonlyargs + args.args]
    if args.vararg:
        names.append("*" + args.vararg.arg)
    names.extend(arg.arg for arg in args.kwonlyargs)
    if args.kwarg:
        names.append("**" + args.kwarg.arg)
    return "(" + ", ".join(names) + ")"


def _compact_args(value: str, *, max_chars: int = 100) -> str:
    compacted = " ".join(value.split())
    if len(compacted) <= max_chars:
        return compacted
    return compacted[: max_chars - 3] + "..."


def _parse_numstat(value: str) -> int:
    try:
        return int(value)
    except ValueError:
        return 0


def _find_executable(cwd: Path, name: str) -> str:
    candidates = [
        cwd / "node_modules" / ".bin" / name,
        cwd / "node_modules" / ".bin" / f"{name}.cmd",
        cwd / "node_modules" / ".bin" / f"{name}.exe",
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return shutil.which(name) or ""


def _gitignore_spec(root: Path):
    gitignore = root / ".gitignore"
    if not gitignore.exists():
        return None
    return pathspec.PathSpec.from_lines("gitignore", gitignore.read_text(encoding="utf-8", errors="replace").splitlines())


def _is_ignored(root: Path, path: Path, spec) -> bool:
    if ".py-cc-agent" in path.parts or ".git" in path.parts:
        return True
    if spec is None:
        return False
    try:
        return spec.match_file(str(path.relative_to(root)))
    except ValueError:
        return False


class BashTool(BaseTool):
    name = "Bash"
    description = "Run a shell command"
    input_schema = {
        "type": "object",
        "properties": {
            "command": {"type": "string"},
            "timeout": {"type": "integer"},
            "description": {"type": "string"},
        },
        "required": ["command"],
    }

    def is_readonly(self, input: dict) -> bool:
        return is_readonly_command(str(input.get("command", "")))

    def is_destructive(self, input: dict) -> bool:
        return is_dangerous_command(str(input.get("command", "")))

    def permission_summary(self, input: dict) -> str:
        return command_permission_summary(str(input.get("command", "")), shell="bash")

    def run(self, input: dict, context: ToolContext) -> ToolResult:
        start = time.monotonic()
        command = str(input.get("command", ""))
        run_cwd = str(context.cwd) if context.environment.name == "local" else None
        result = context.environment.execute(
            command,
            cwd=run_cwd,
            timeout=input.get("timeout"),
        )
        duration_ms = int((time.monotonic() - start) * 1000)
        out = result.output
        if result.exception_info:
            out = f"{result.exception_info}\n{out}"
        return self.truncate_result(
            ToolResult(
                ok=result.returncode == 0,
                content=out,
                return_code=result.returncode,
                metadata={
                    "command": command,
                    "cwd": run_cwd or str(getattr(context.environment, "cwd", "")),
                    "duration_ms": duration_ms,
                    "risk": classify_command_risk(command),
                },
            ),
            context,
        )


class ReadTool(BaseTool):
    name = "Read"
    description = "Read a text file"
    input_schema = {
        "type": "object",
        "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "limit": {"type": "integer"}},
        "required": ["path"],
    }
    max_result_chars = 50_000

    def is_readonly(self, input: dict) -> bool:
        return True

    def run(self, input: dict, context: ToolContext) -> ToolResult:
        path = _environment_path(context, str(input["path"]))
        text = context.environment.read_file(path)
        lines = text.splitlines()
        offset = int(input.get("offset") or 0)
        limit = input.get("limit")
        if limit is not None:
            lines = lines[offset : offset + int(limit)]
        elif offset:
            lines = lines[offset:]
        numbered = "\n".join(f"{i + 1 + offset}: {line}" for i, line in enumerate(lines))
        return self.truncate_result(ToolResult(content=numbered, metadata={"path": path}), context)


class LSTool(BaseTool):
    name = "LS"
    description = "List files and directories"
    input_schema = {
        "type": "object",
        "properties": {"path": {"type": "string"}, "recursive": {"type": "boolean"}, "limit": {"type": "integer"}},
    }
    max_result_chars = 30_000

    def is_readonly(self, input: dict) -> bool:
        return True

    def run(self, input: dict, context: ToolContext) -> ToolResult:
        raw_path = str(input.get("path") or ".")
        if context.environment.name != "local":
            path = _environment_path(context, raw_path)
            command = f"find {shlex.quote(path)} -maxdepth {999 if input.get('recursive') else 1} -print | head -n {int(input.get('limit') or 200)}"
            result = context.environment.execute(command, timeout=30)
            return self.truncate_result(
                ToolResult(ok=result.returncode == 0, content=result.output.strip(), return_code=result.returncode, metadata={"path": path}),
                context,
            )
        root = (context.cwd / raw_path).resolve()
        if not root.exists():
            return ToolResult(ok=False, content=f"Path not found: {root}", metadata={"path": str(root)})
        spec = _gitignore_spec(context.cwd)
        limit = int(input.get("limit") or 200)
        iterator = root.rglob("*") if input.get("recursive") else root.iterdir()
        lines = []
        for path in iterator:
            if _is_ignored(context.cwd, path.resolve(), spec):
                continue
            suffix = "/" if path.is_dir() else ""
            try:
                rel = path.resolve().relative_to(context.cwd)
            except ValueError:
                rel = path.resolve()
            lines.append(f"{rel}{suffix}")
            if len(lines) >= limit:
                lines.append(f"[... limited to {limit} entries ...]")
                break
        return self.truncate_result(ToolResult(content="\n".join(lines) or "No entries", metadata={"path": str(root)}), context)


class WriteTool(BaseTool):
    name = "Write"
    description = "Write a complete file"
    input_schema = {
        "type": "object",
        "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
        "required": ["path", "content"],
    }

    def permission_summary(self, input: dict) -> str:
        return f"Write {input.get('path')}"

    def run(self, input: dict, context: ToolContext) -> ToolResult:
        path = _environment_path(context, str(input["path"]))
        original = ""
        existed = False
        try:
            original = context.environment.read_file(path)
            existed = True
        except Exception:
            pass
        content = str(input.get("content", ""))
        context.environment.write_file(path, str(input.get("content", "")))
        diff = _unified_diff(original, content, path=path) if existed else _unified_diff("", content, path=path)
        return ToolResult(content=f"Wrote {path}\n\n{diff}", metadata={"path": path, "diff": diff, "existed": existed})


class EditTool(BaseTool):
    name = "Edit"
    description = "Replace text in a file"
    input_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "old": {"type": "string"},
            "new": {"type": "string"},
            "replace_all": {"type": "boolean"},
        },
        "required": ["path", "old", "new"],
    }

    def permission_summary(self, input: dict) -> str:
        return f"Edit {input.get('path')}"

    def run(self, input: dict, context: ToolContext) -> ToolResult:
        path = _environment_path(context, str(input["path"]))
        original = context.environment.read_file(path)
        matches = original.count(str(input["old"]))
        if matches == 0:
            return ToolResult(ok=False, content="No changes made; old text was not found.")
        if matches > 1 and not input.get("replace_all"):
            return ToolResult(
                ok=False,
                content=f"Old text is not unique ({matches} matches). Set replace_all=true or provide a more specific old string.",
            )
        if input.get("replace_all"):
            updated = original.replace(str(input["old"]), str(input["new"]))
        else:
            updated = original.replace(str(input["old"]), str(input["new"]), 1)
        context.environment.write_file(path, updated)
        diff = _unified_diff(original, updated, path=path)
        return ToolResult(content=f"Edited {path}\n\n{diff}", metadata={"path": path, "diff": diff, "replacements": matches if input.get("replace_all") else 1})


class MultiEditTool(BaseTool):
    name = "MultiEdit"
    description = "Apply multiple exact text replacements to one file"
    input_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "edits": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "old": {"type": "string"},
                        "new": {"type": "string"},
                        "replace_all": {"type": "boolean"},
                    },
                    "required": ["old", "new"],
                },
            },
        },
        "required": ["path", "edits"],
    }

    def permission_summary(self, input: dict) -> str:
        return f"MultiEdit {input.get('path')} edits={len(input.get('edits') or [])}"

    def run(self, input: dict, context: ToolContext) -> ToolResult:
        path = _environment_path(context, str(input["path"]))
        original = context.environment.read_file(path)
        updated = original
        replacements = 0
        for index, edit in enumerate(list(input.get("edits") or []), 1):
            old = str(edit.get("old", ""))
            new = str(edit.get("new", ""))
            if not old:
                return ToolResult(ok=False, content=f"Edit {index} has empty old text.")
            matches = updated.count(old)
            if matches == 0:
                return ToolResult(ok=False, content=f"Edit {index} old text was not found.")
            if matches > 1 and not edit.get("replace_all"):
                return ToolResult(ok=False, content=f"Edit {index} old text is not unique ({matches} matches).")
            if edit.get("replace_all"):
                updated = updated.replace(old, new)
                replacements += matches
            else:
                updated = updated.replace(old, new, 1)
                replacements += 1
        context.environment.write_file(path, updated)
        diff = _unified_diff(original, updated, path=path)
        return ToolResult(content=f"Applied {replacements} replacements to {path}\n\n{diff}", metadata={"path": path, "diff": diff, "replacements": replacements})


class PatchTool(BaseTool):
    name = "Patch"
    description = "Check or apply a unified diff patch in the current workspace"
    input_schema = {
        "type": "object",
        "properties": {
            "patch": {"type": "string"},
            "description": {"type": "string"},
            "dry_run": {"type": "boolean"},
        },
        "required": ["patch"],
    }

    def is_readonly(self, input: dict) -> bool:
        return bool(input.get("dry_run"))

    def permission_summary(self, input: dict) -> str:
        summary = summarize_patch(str(input.get("patch") or ""))
        files = ", ".join(summary.files[:6]) or "<unknown files>"
        action = "Check" if input.get("dry_run") else "Apply"
        return (
            f"{action} unified patch: files={files} "
            f"+{summary.additions} -{summary.removals} hunks={len(summary.hunks)}"
        )

    def run(self, input: dict, context: ToolContext) -> ToolResult:
        if context.environment.name != "local":
            return ToolResult(ok=False, content="Patch is only supported for local environments in v1.")
        patch = str(input.get("patch") or "")
        if not patch.strip():
            return ToolResult(ok=False, content="Patch content is empty.")
        summary = summarize_patch(patch)
        process = subprocess.run(
            ["git", "apply", "--check", "--whitespace=nowarn", "-"],
            input=patch,
            cwd=context.cwd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        if process.returncode != 0:
            return ToolResult(
                ok=False,
                content=f"Patch check failed:\n{process.stdout}",
                return_code=process.returncode,
                metadata={
                    "description": input.get("description"),
                    "dry_run": bool(input.get("dry_run")),
                    "files": list(summary.files),
                    "additions": summary.additions,
                    "removals": summary.removals,
                    "hunks": list(summary.hunks),
                },
            )
        metadata = {
            "description": input.get("description"),
            "dry_run": bool(input.get("dry_run")),
            "files": list(summary.files),
            "additions": summary.additions,
            "removals": summary.removals,
            "hunks": list(summary.hunks),
        }
        preview = (
            f"files={', '.join(summary.files[:8]) or '<unknown files>'} "
            f"+{summary.additions} -{summary.removals} hunks={len(summary.hunks)}"
        )
        if input.get("dry_run"):
            return ToolResult(content=f"Patch check passed (dry-run).\n{preview}", metadata=metadata)
        applied = subprocess.run(
            ["git", "apply", "--whitespace=nowarn", "-"],
            input=patch,
            cwd=context.cwd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        content = applied.stdout.strip()
        if not content:
            content = f"Patch applied.\n{preview}"
        return ToolResult(ok=applied.returncode == 0, content=content, return_code=applied.returncode, metadata=metadata)


class DiffTool(BaseTool):
    name = "Diff"
    description = "Show git diff or a focused file diff for the workspace"
    input_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "mode": {"type": "string", "enum": ["summary", "stat", "full"]},
            "staged": {"type": "boolean"},
            "include_untracked": {"type": "boolean"},
        },
    }
    max_result_chars = 60_000

    def is_readonly(self, input: dict) -> bool:
        return True

    def run(self, input: dict, context: ToolContext) -> ToolResult:
        if context.environment.name != "local":
            return ToolResult(ok=False, content="Diff is only supported for local environments in v1.")
        mode = str(input.get("mode") or "summary")
        args = ["git", "diff"]
        if input.get("staged"):
            args.append("--cached")
        if mode == "stat":
            args.append("--stat")
        elif mode == "summary":
            args.extend(["--stat", "--summary"])
        if input.get("path"):
            args.extend(["--", str(input["path"])])
        completed = subprocess.run(
            args,
            cwd=context.cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        stats = self._diff_stats(context.cwd, input)
        untracked = self._untracked_files(context.cwd, input) if input.get("include_untracked", True) and not input.get("staged") else []
        content = self._render_content(completed.stdout.strip(), stats=stats, untracked=untracked)
        return self.truncate_result(
            ToolResult(
                ok=completed.returncode == 0,
                content=content,
                return_code=completed.returncode,
                metadata={
                    "mode": mode,
                    "path": input.get("path"),
                    "staged": bool(input.get("staged")),
                    "files": stats["files"],
                    "additions": stats["additions"],
                    "deletions": stats["deletions"],
                    "untracked": untracked,
                },
            ),
            context,
        )

    def _diff_stats(self, cwd: Path, input: dict) -> dict[str, object]:
        args = ["git", "diff", "--numstat"]
        if input.get("staged"):
            args.append("--cached")
        if input.get("path"):
            args.extend(["--", str(input["path"])])
        completed = subprocess.run(
            args,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        files: list[dict[str, object]] = []
        additions = 0
        deletions = 0
        if completed.returncode == 0:
            for line in completed.stdout.splitlines():
                parts = line.split("\t")
                if len(parts) < 3:
                    continue
                added = _parse_numstat(parts[0])
                deleted = _parse_numstat(parts[1])
                path = "\t".join(parts[2:])
                files.append({"path": path, "additions": added, "deletions": deleted})
                additions += added
                deletions += deleted
        return {"files": files, "additions": additions, "deletions": deletions}

    def _untracked_files(self, cwd: Path, input: dict) -> list[str]:
        args = ["git", "ls-files", "--others", "--exclude-standard"]
        if input.get("path"):
            args.extend(["--", str(input["path"])])
        completed = subprocess.run(
            args,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        if completed.returncode != 0:
            return []
        return [line.strip() for line in completed.stdout.splitlines() if line.strip()][:200]

    @staticmethod
    def _render_content(diff_output: str, *, stats: dict[str, object], untracked: list[str]) -> str:
        files = stats.get("files") if isinstance(stats.get("files"), list) else []
        additions = int(stats.get("additions") or 0)
        deletions = int(stats.get("deletions") or 0)
        lines = [
            "Structured diff summary:",
            f"- changed_files={len(files)} additions={additions} deletions={deletions} untracked={len(untracked)}",
        ]
        for item in files[:20]:
            if isinstance(item, dict):
                lines.append(f"- {item.get('path')}: +{item.get('additions', 0)} -{item.get('deletions', 0)}")
        if len(files) > 20:
            lines.append(f"- [... {len(files) - 20} more changed files ...]")
        if untracked:
            lines.append("- untracked:")
            lines.extend(f"  - {path}" for path in untracked[:20])
            if len(untracked) > 20:
                lines.append(f"  - [... {len(untracked) - 20} more untracked files ...]")
        lines.append("")
        lines.append(diff_output or "No diff.")
        return "\n".join(lines)


class DiagnosticsTool(BaseTool):
    name = "Diagnostics"
    description = "Collect local Python diagnostics using compileall, ruff, pyright, and pytest collection when available"
    input_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "include_pytest": {"type": "boolean"},
            "include_ruff": {"type": "boolean"},
            "include_pyright": {"type": "boolean"},
            "include_tsc": {"type": "boolean"},
            "include_eslint": {"type": "boolean"},
        },
    }
    max_result_chars = 80_000

    def is_readonly(self, input: dict) -> bool:
        return True

    def run(self, input: dict, context: ToolContext) -> ToolResult:
        if context.environment.name != "local":
            return ToolResult(ok=False, content="Diagnostics is only supported for local environments in v1.")
        raw_path = str(input.get("path") or ".")
        target = (context.cwd / raw_path).resolve()
        diagnostics: list[dict[str, object]] = []
        sections: list[str] = []
        is_js_target = self._is_js_target(target, context.cwd)

        if not is_js_target:
            compile_result = self._run_command(
                ["python", "-m", "compileall", "-q", str(target)],
                context.cwd,
                source="compileall",
            )
            diagnostics.extend(compile_result[0])
            sections.append(compile_result[1])

        if not is_js_target and input.get("include_ruff", True) and shutil.which("ruff"):
            ruff_result = self._run_command(
                ["ruff", "check", "--output-format=json", str(target)],
                context.cwd,
                source="ruff",
                parse_json=True,
            )
            diagnostics.extend(ruff_result[0])
            sections.append(ruff_result[1])

        if not is_js_target and input.get("include_pyright", True) and shutil.which("pyright"):
            pyright_result = self._run_command(
                ["pyright", "--outputjson", str(target)],
                context.cwd,
                source="pyright",
                parse_json=True,
            )
            diagnostics.extend(pyright_result[0])
            sections.append(pyright_result[1])

        if not is_js_target and input.get("include_pytest", False):
            pytest_result = self._run_command(
                ["python", "-m", "pytest", "--collect-only", "-q", str(target)],
                context.cwd,
                source="pytest-collect",
            )
            diagnostics.extend(pytest_result[0])
            sections.append(pytest_result[1])

        if is_js_target and input.get("include_tsc", True):
            tsc = _find_executable(context.cwd, "tsc")
            if tsc:
                tsc_result = self._run_command(
                    [tsc, "--noEmit", "--pretty", "false", str(target)] if target.is_file() else [tsc, "--noEmit", "--pretty", "false"],
                    context.cwd,
                    source="tsc",
                )
                diagnostics.extend(tsc_result[0])
                sections.append(tsc_result[1])

        if is_js_target and input.get("include_eslint", True):
            eslint = _find_executable(context.cwd, "eslint")
            if eslint:
                eslint_result = self._run_command(
                    [eslint, "--format", "json", str(target)],
                    context.cwd,
                    source="eslint",
                    parse_json=True,
                )
                diagnostics.extend(eslint_result[0])
                sections.append(eslint_result[1])

        lines = [
            f"Diagnostics for {target}",
            f"issues={len(diagnostics)}",
            "",
            *sections,
        ]
        if diagnostics:
            lines.append("")
            lines.append("Structured diagnostics:")
            for item in diagnostics[:100]:
                lines.append(
                    "{file}:{line}:{column}: {severity}: {message} [{source}]".format(
                        file=item.get("file", "<unknown>"),
                        line=item.get("line", 0),
                        column=item.get("column", 0),
                        severity=item.get("severity", "error"),
                        message=item.get("message", ""),
                        source=item.get("source", ""),
                    )
                )
        return self.truncate_result(
            ToolResult(
                ok=not diagnostics,
                content="\n".join(lines).strip(),
                metadata={"path": str(target), "diagnostics": diagnostics[:200]},
            ),
            context,
        )

    def _run_command(
        self,
        args: list[str],
        cwd: Path,
        *,
        source: str,
        parse_json: bool = False,
    ) -> tuple[list[dict[str, object]], str]:
        try:
            completed = subprocess.run(
                args,
                cwd=cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return (
                [
                    {
                        "file": str(cwd),
                        "line": 0,
                        "column": 0,
                        "severity": "error",
                        "message": f"{type(exc).__name__}: {exc}",
                        "source": source,
                    }
                ],
                f"[{source}] failed to run: {type(exc).__name__}: {exc}",
            )
        output = completed.stdout.strip()
        diagnostics = self._parse_output(source, output, cwd, parse_json=parse_json)
        if completed.returncode != 0 and not diagnostics:
            diagnostics.append(
                {
                    "file": str(cwd),
                    "line": 0,
                    "column": 0,
                    "severity": "error",
                    "message": output.splitlines()[0] if output else f"{source} exited {completed.returncode}",
                    "source": source,
                }
            )
        header = f"[{source}] exit={completed.returncode}"
        return diagnostics, f"{header}\n{output or '<no output>'}"

    def _parse_output(self, source: str, output: str, cwd: Path, *, parse_json: bool) -> list[dict[str, object]]:
        if source == "ruff" and parse_json and output:
            try:
                payload = json.loads(output)
            except json.JSONDecodeError:
                payload = []
            return [
                {
                    "file": item.get("filename", ""),
                    "line": item.get("location", {}).get("row", 0),
                    "column": item.get("location", {}).get("column", 0),
                    "severity": "error",
                    "message": f"{item.get('code', '')} {item.get('message', '')}".strip(),
                    "source": "ruff",
                }
                for item in payload
                if isinstance(item, dict)
            ]
        if source == "pyright" and parse_json and output:
            try:
                payload = json.loads(output)
            except json.JSONDecodeError:
                payload = {}
            return [
                {
                    "file": item.get("file", ""),
                    "line": item.get("range", {}).get("start", {}).get("line", 0) + 1,
                    "column": item.get("range", {}).get("start", {}).get("character", 0) + 1,
                    "severity": item.get("severity", "error"),
                    "message": item.get("message", ""),
                    "source": "pyright",
                }
                for item in payload.get("generalDiagnostics", [])
                if isinstance(item, dict)
            ]
        if source == "eslint" and parse_json and output:
            try:
                payload = json.loads(output)
            except json.JSONDecodeError:
                payload = []
            diagnostics = []
            for file_item in payload if isinstance(payload, list) else []:
                if not isinstance(file_item, dict):
                    continue
                file_path = str(file_item.get("filePath") or cwd)
                for message in file_item.get("messages", []):
                    if not isinstance(message, dict):
                        continue
                    severity = "error" if int(message.get("severity") or 0) == 2 else "warning"
                    rule = str(message.get("ruleId") or "").strip()
                    text = str(message.get("message") or "")
                    diagnostics.append(
                        {
                            "file": file_path,
                            "line": int(message.get("line") or 0),
                            "column": int(message.get("column") or 0),
                            "severity": severity,
                            "message": f"{rule} {text}".strip(),
                            "source": "eslint",
                        }
                    )
            return diagnostics
        if source == "tsc":
            diagnostics = []
            pattern = re.compile(r"^(?P<file>.+?)\((?P<line>\d+),(?P<column>\d+)\):\s+(?P<severity>error|warning)\s+(?P<code>TS\d+):\s+(?P<message>.+)$")
            for line in output.splitlines():
                match = pattern.match(line.strip())
                if not match:
                    continue
                diagnostics.append(
                    {
                        "file": match.group("file"),
                        "line": int(match.group("line")),
                        "column": int(match.group("column")),
                        "severity": match.group("severity"),
                        "message": f"{match.group('code')} {match.group('message')}",
                        "source": "tsc",
                    }
                )
            return diagnostics
        if source == "compileall":
            diagnostics = []
            for line in output.splitlines():
                match = re.search(r'File "([^"]+)", line (\d+)', line)
                if match:
                    diagnostics.append(
                        {
                            "file": match.group(1),
                            "line": int(match.group(2)),
                            "column": 0,
                            "severity": "error",
                            "message": line,
                            "source": "compileall",
                        }
                    )
            return diagnostics
        if source == "pytest-collect" and "error" in output.casefold():
            return [
                {
                    "file": str(cwd),
                    "line": 0,
                    "column": 0,
                    "severity": "error",
                    "message": output.splitlines()[-1] if output.splitlines() else "pytest collection failed",
                    "source": source,
                }
            ]
        return []

    @staticmethod
    def _is_js_target(target: Path, cwd: Path) -> bool:
        if target.suffix.lower() in {".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx"}:
            return True
        if target.is_dir() and ((target / "package.json").exists() or (target / "tsconfig.json").exists()):
            return True
        return target == cwd and ((cwd / "package.json").exists() or (cwd / "tsconfig.json").exists())


class FileOutlineTool(BaseTool):
    name = "FileOutline"
    description = "Summarize classes, functions, imports, and top-level structure for a source file"
    input_schema = {
        "type": "object",
        "properties": {"path": {"type": "string"}, "max_items": {"type": "integer"}},
        "required": ["path"],
    }

    def is_readonly(self, input: dict) -> bool:
        return True

    def run(self, input: dict, context: ToolContext) -> ToolResult:
        path = _environment_path(context, str(input["path"]))
        text = context.environment.read_file(path)
        max_items = int(input.get("max_items") or 120)
        lower_path = str(path).lower()
        if lower_path.endswith(".py"):
            return ToolResult(content=self._python_outline(text, path, max_items), metadata={"path": path, "language": "python"})
        if lower_path.endswith((".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx")):
            language = "typescript" if lower_path.endswith((".ts", ".tsx")) else "javascript"
            return ToolResult(content=self._javascript_outline(text, path, max_items), metadata={"path": path, "language": language})
        if lower_path.endswith((".md", ".mdx")):
            return ToolResult(content=self._markdown_outline(text, path, max_items), metadata={"path": path, "language": "markdown"})
        return ToolResult(content=self._text_outline(text, path, max_items), metadata={"path": path, "language": "text"})

    def _python_outline(self, text: str, path: str, max_items: int) -> str:
        try:
            tree = ast.parse(text)
        except SyntaxError as exc:
            return f"FileOutline for {path}\nsyntax_error line={exc.lineno or 0} column={exc.offset or 0}: {exc.msg}"
        lines = [f"FileOutline for {path}"]
        count = 0
        for node in tree.body:
            if count >= max_items:
                lines.append(f"[... limited to {max_items} items ...]")
                break
            if isinstance(node, ast.Import):
                names = ", ".join(alias.name for alias in node.names)
                lines.append(f"{node.lineno}: import {names}")
                count += 1
            elif isinstance(node, ast.ImportFrom):
                module = "." * node.level + (node.module or "")
                names = ", ".join(alias.name for alias in node.names)
                lines.append(f"{node.lineno}: from {module} import {names}")
                count += 1
            elif isinstance(node, ast.ClassDef):
                bases = ", ".join(_ast_name(base) for base in node.bases) or "object"
                lines.append(f"{node.lineno}: class {node.name}({bases})")
                count += 1
                for child in node.body:
                    if count >= max_items:
                        break
                    if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                        lines.append(f"  {child.lineno}: def {child.name}{_args(child.args)}")
                        count += 1
            elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                lines.append(f"{node.lineno}: {prefix} {node.name}{_args(node.args)}")
                count += 1
        if len(lines) == 1:
            lines.append("<no top-level symbols>")
        return "\n".join(lines)

    def _javascript_outline(self, text: str, path: str, max_items: int) -> str:
        lines = [f"FileOutline for {path}"]
        count = 0
        in_block_comment = False
        for lineno, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if not stripped:
                continue
            if in_block_comment:
                if "*/" in stripped:
                    in_block_comment = False
                continue
            if stripped.startswith("/*"):
                in_block_comment = "*/" not in stripped
                continue
            if stripped.startswith("//"):
                continue
            symbol = self._javascript_symbol(stripped)
            if symbol:
                lines.append(f"{lineno}: {symbol}")
                count += 1
            if count >= max_items:
                lines.append(f"[... limited to {max_items} items ...]")
                break
        if len(lines) == 1:
            lines.append("<no outline symbols found>")
        return "\n".join(lines)

    @staticmethod
    def _javascript_symbol(stripped: str) -> str:
        import_match = re.match(r"^(import|export)\s+(.+?)(?:\s+from\s+.+)?;?$", stripped)
        if import_match and not re.match(r"^export\s+(class|function|async|const|let|var|interface|type|enum)\b", stripped):
            return f"{import_match.group(1)} {import_match.group(2)[:140]}"
        class_match = re.match(r"^(?:export\s+default\s+|export\s+)?class\s+([A-Za-z_$][\w$]*)(.*)$", stripped)
        if class_match:
            suffix = class_match.group(2).strip().rstrip("{")
            return f"class {class_match.group(1)}{(' ' + suffix) if suffix else ''}"
        interface_match = re.match(r"^(?:export\s+)?(interface|type|enum)\s+([A-Za-z_$][\w$]*)", stripped)
        if interface_match:
            return f"{interface_match.group(1)} {interface_match.group(2)}"
        function_match = re.match(
            r"^(?:export\s+default\s+|export\s+)?(?:async\s+)?function\s+([A-Za-z_$][\w$]*)\s*\(([^)]*)\)",
            stripped,
        )
        if function_match:
            async_prefix = "async " if "async function" in stripped else ""
            return f"{async_prefix}function {function_match.group(1)}({_compact_args(function_match.group(2))})"
        arrow_match = re.match(
            r"^(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?(?:\(([^)]*)\)|([A-Za-z_$][\w$]*))\s*=>",
            stripped,
        )
        if arrow_match:
            args = arrow_match.group(2) if arrow_match.group(2) is not None else arrow_match.group(3) or ""
            async_prefix = "async " if "= async" in stripped else ""
            return f"{async_prefix}const {arrow_match.group(1)} = ({_compact_args(args)}) =>"
        method_match = re.match(r"^(?:async\s+)?([A-Za-z_$][\w$]*)\s*\(([^)]*)\)\s*\{?$", stripped)
        if method_match and method_match.group(1) not in {"if", "for", "while", "switch", "catch", "function"}:
            async_prefix = "async " if stripped.startswith("async ") else ""
            return f"{async_prefix}method {method_match.group(1)}({_compact_args(method_match.group(2))})"
        return ""

    def _markdown_outline(self, text: str, path: str, max_items: int) -> str:
        lines = [f"FileOutline for {path}"]
        count = 0
        in_fence = False
        for lineno, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("```") or stripped.startswith("~~~"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            match = re.match(r"^(#{1,6})\s+(.+)$", stripped)
            if not match:
                continue
            level = len(match.group(1))
            title = match.group(2).strip()
            lines.append(f"{lineno}: h{level} {title[:180]}")
            count += 1
            if count >= max_items:
                lines.append(f"[... limited to {max_items} items ...]")
                break
        if len(lines) == 1:
            lines.append("<no markdown headings found>")
        return "\n".join(lines)

    def _text_outline(self, text: str, path: str, max_items: int) -> str:
        lines = [f"FileOutline for {path}"]
        count = 0
        for lineno, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith(("#", "##", "class ", "def ", "function ", "export ", "interface ", "type ")):
                lines.append(f"{lineno}: {stripped[:180]}")
                count += 1
            if count >= max_items:
                lines.append(f"[... limited to {max_items} items ...]")
                break
        if len(lines) == 1:
            lines.append("<no outline symbols found>")
        return "\n".join(lines)


class GrepTool(BaseTool):
    name = "Grep"
    description = "Search file contents"
    input_schema = {
        "type": "object",
        "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
        "required": ["pattern"],
    }

    def is_readonly(self, input: dict) -> bool:
        return True

    def run(self, input: dict, context: ToolContext) -> ToolResult:
        raw_pattern = str(input["pattern"])
        if context.environment.name != "local":
            root = _environment_path(context, str(input.get("path") or "."))
            command = (
                "if command -v rg >/dev/null 2>&1; then "
                "printf '__PYCC_GREP_ENGINE__:remote-rg\\n'; "
                f"rg --line-number --no-heading --hidden -g '!.git' -g '!.py-cc-agent' -- {shlex.quote(raw_pattern)} {shlex.quote(root)}; "
                "else "
                "printf '__PYCC_GREP_ENGINE__:remote-grep\\n'; "
                f"grep -RIn --exclude-dir=.git --exclude-dir=.py-cc-agent -- {shlex.quote(raw_pattern)} {shlex.quote(root)}; "
                "fi"
            )
            result = context.environment.execute(command, timeout=30)
            output = result.output
            engine = "remote-search"
            lines = output.splitlines()
            if lines and lines[0].startswith("__PYCC_GREP_ENGINE__:"):
                engine = lines[0].split(":", 1)[1]
                output = "\n".join(lines[1:])
            if result.exception_info:
                output = f"{result.exception_info}\n{output}"
            return self.truncate_result(
                ToolResult(
                    ok=result.returncode in {0, 1},
                    content=output.strip() or "No matches",
                    return_code=result.returncode,
                    metadata={"engine": engine, "path": root},
                ),
                context,
            )

        root = (context.cwd / str(input.get("path") or ".")).resolve()
        pattern = re.compile(raw_pattern)
        if context.environment.name == "local" and shutil.which("rg"):
            rg = subprocess.run(
                ["rg", "--line-number", "--no-heading", raw_pattern, str(root)],
                cwd=context.cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
            )
            content = rg.stdout.strip() if rg.returncode in {0, 1} else rg.stdout
            return self.truncate_result(
                ToolResult(
                    ok=rg.returncode in {0, 1},
                    content=content or "No matches",
                    return_code=rg.returncode,
                    metadata={"engine": "rg"},
                ),
                context,
            )
        spec = _gitignore_spec(context.cwd)
        matches: list[str] = []
        for file in root.rglob("*"):
            if not file.is_file() or _is_ignored(context.cwd, file, spec):
                continue
            try:
                for idx, line in enumerate(file.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                    if pattern.search(line):
                        matches.append(f"{file.relative_to(context.cwd)}:{idx}: {line}")
            except OSError:
                continue
        return self.truncate_result(ToolResult(content="\n".join(matches) or "No matches", metadata={"engine": "python"}), context)


class GlobTool(BaseTool):
    name = "Glob"
    description = "Find files by glob"
    input_schema = {
        "type": "object",
        "properties": {"pattern": {"type": "string"}},
        "required": ["pattern"],
    }

    def is_readonly(self, input: dict) -> bool:
        return True

    def run(self, input: dict, context: ToolContext) -> ToolResult:
        if context.environment.name != "local":
            pattern = _environment_path(context, str(input["pattern"]))
            env_cwd = str(getattr(context.environment, "cwd", "."))
            script = (
                "import glob, os, sys\n"
                "pattern = sys.argv[1]\n"
                "cwd = sys.argv[2]\n"
                "matches = []\n"
                "for path in glob.glob(pattern, recursive=True):\n"
                "    if not os.path.isfile(path):\n"
                "        continue\n"
                "    rel = os.path.relpath(path, cwd)\n"
                "    parts = set(rel.split(os.sep))\n"
                "    if '.git' in parts or '.py-cc-agent' in parts:\n"
                "        continue\n"
                "    matches.append(rel.replace(os.sep, '/'))\n"
                "for path in sorted(matches):\n"
                "    print(path)\n"
            )
            command = (
                "if command -v python3 >/dev/null 2>&1; then "
                f"python3 -c {shlex.quote(script)} {shlex.quote(pattern)} {shlex.quote(env_cwd)}; "
                "elif command -v python >/dev/null 2>&1; then "
                f"python -c {shlex.quote(script)} {shlex.quote(pattern)} {shlex.quote(env_cwd)}; "
                "else "
                "printf 'Remote Glob requires python3 or python\\n'; exit 127; "
                "fi"
            )
            result = context.environment.execute(command, timeout=30)
            output = result.output
            if result.exception_info:
                output = f"{result.exception_info}\n{output}"
            return self.truncate_result(
                ToolResult(
                    ok=result.returncode == 0,
                    content=output.strip() or "No files",
                    return_code=result.returncode,
                    metadata={"engine": "remote-python-glob", "pattern": pattern},
                ),
                context,
            )

        pattern = str(context.cwd / str(input["pattern"]))
        spec = _gitignore_spec(context.cwd)
        files = sorted(globlib.glob(pattern, recursive=True))
        rel = [
            str(Path(path).resolve().relative_to(context.cwd))
            for path in files
            if Path(path).is_file() and not _is_ignored(context.cwd, Path(path).resolve(), spec)
        ]
        return self.truncate_result(ToolResult(content="\n".join(rel) or "No files"), context)


class TodoWriteTool(BaseTool):
    name = "TodoWrite"
    description = "Replace the project todo list with structured task progress"
    input_schema = {
        "type": "object",
        "properties": {
            "todos": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "content": {"type": "string"},
                        "status": {
                            "type": "string",
                            "enum": ["pending", "in_progress", "completed", "cancelled"],
                        },
                        "priority": {"type": "string", "enum": ["low", "medium", "high"]},
                    },
                    "required": ["content"],
                },
            }
        },
        "required": ["todos"],
    }

    def run(self, input: dict, context: ToolContext) -> ToolResult:
        store = TodoStore(context.cwd / ".py-cc-agent" / "tasks")
        items = store.replace(
            list(input.get("todos", [])),
            source_session_id=context.session_id,
            source_task_id=context.task_id,
        )
        summary = store.summary(items)
        lines = [
            "Updated todos.",
            (
                f"total={summary['total']} pending={summary['pending']} "
                f"in_progress={summary['in_progress']} completed={summary['completed']} "
                f"cancelled={summary['cancelled']}"
            ),
        ]
        if summary["current"]:
            lines.append(f"current={summary['current']}")
        lines.append(f"path={summary['path']}")
        return ToolResult(content="\n".join(lines), metadata=summary)


class WebFetchTool(BaseTool):
    name = "WebFetch"
    description = "Fetch a URL"
    input_schema = {
        "type": "object",
        "properties": {"url": {"type": "string"}},
        "required": ["url"],
    }

    def is_readonly(self, input: dict) -> bool:
        return True

    def run(self, input: dict, context: ToolContext) -> ToolResult:
        with urllib.request.urlopen(str(input["url"]), timeout=20) as response:
            data = response.read(100_000).decode("utf-8", errors="replace")
        return self.truncate_result(ToolResult(content=data), context)


class MemorySearchTool(BaseTool):
    name = "MemorySearch"
    description = "Search project memory entries relevant to a query"
    input_schema = {
        "type": "object",
        "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
        "required": ["query"],
    }

    def is_readonly(self, input: dict) -> bool:
        return True

    def run(self, input: dict, context: ToolContext) -> ToolResult:
        store = MemoryStore(context.cwd / ".py-cc-agent" / "memory")
        matches = store.search(str(input["query"]), limit=int(input.get("limit") or 8))
        if not matches:
            return ToolResult(content="No matching memories.", metadata={"matches": []})
        lines = ["Matching memories:"]
        for entry in matches:
            lines.append(
                f"- {entry.name} score={entry.score:.2f} type={entry.memory_type} "
                f"tags={list(entry.tags)} path={entry.path}"
            )
            lines.append(f"  {entry.body[:300].replace(chr(10), ' ')}")
        return ToolResult(
            content="\n".join(lines),
            metadata={"matches": [{"name": entry.name, "path": str(entry.path), "score": entry.score} for entry in matches]},
        )


class MemoryWriteTool(BaseTool):
    name = "MemoryWrite"
    description = "Write or update a typed project memory entry"
    input_schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "body": {"type": "string"},
            "memory_type": {"type": "string", "enum": ["user", "feedback", "project", "reference"]},
        },
        "required": ["name", "body"],
    }

    def permission_summary(self, input: dict) -> str:
        return f"Write memory {input.get('memory_type') or 'project'}/{input.get('name')}"

    def run(self, input: dict, context: ToolContext) -> ToolResult:
        store = MemoryStore(context.cwd / ".py-cc-agent" / "memory")
        entry = store.write(
            str(input["name"]),
            str(input["body"]),
            memory_type=str(input.get("memory_type") or "project"),
        )
        return ToolResult(
            content=f"Wrote memory: {entry.path}",
            metadata={"name": entry.name, "path": str(entry.path), "memory_type": entry.memory_type},
        )


class MemoryForgetTool(BaseTool):
    name = "MemoryForget"
    description = "Forget project memory entries matching a query"
    input_schema = {
        "type": "object",
        "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
        "required": ["query"],
    }

    def permission_summary(self, input: dict) -> str:
        return f"Forget memories matching {input.get('query')}"

    def run(self, input: dict, context: ToolContext) -> ToolResult:
        store = MemoryStore(context.cwd / ".py-cc-agent" / "memory")
        removed = store.forget(str(input["query"]), limit=int(input.get("limit") or 8))
        if not removed:
            return ToolResult(content="No matching memories to forget.", metadata={"removed": []})
        return ToolResult(
            content="Forgot memories:\n" + "\n".join(f"- {entry.name}: {entry.path}" for entry in removed),
            metadata={"removed": [{"name": entry.name, "path": str(entry.path)} for entry in removed]},
        )


class PowerShellTool(BaseTool):
    name = "PowerShell"
    description = "Run a PowerShell command"
    input_schema = {
        "type": "object",
        "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}, "description": {"type": "string"}},
        "required": ["command"],
    }

    def is_readonly(self, input: dict) -> bool:
        return is_readonly_command(str(input.get("command", "")))

    def is_destructive(self, input: dict) -> bool:
        return is_dangerous_command(str(input.get("command", "")))

    def permission_summary(self, input: dict) -> str:
        return command_permission_summary(str(input.get("command", "")), shell="powershell")

    def run(self, input: dict, context: ToolContext) -> ToolResult:
        if context.environment.name != "local":
            return ToolResult(ok=False, content="PowerShell is only supported for local environments in v1.")
        executable = "pwsh" if shutil.which("pwsh") else "powershell"
        command = str(input.get("command", ""))
        env = {**os.environ, **dict(getattr(context.environment, "env", {}))}
        completed = subprocess.run(
            [executable, "-NoProfile", "-Command", command],
            cwd=context.cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=int(input.get("timeout") or 60),
        )
        return self.truncate_result(
            ToolResult(
                ok=completed.returncode == 0,
                content=completed.stdout,
                return_code=completed.returncode,
                metadata={
                    "command": command,
                    "cwd": str(context.cwd),
                    "executable": executable,
                    "risk": classify_command_risk(command),
                },
            ),
            context,
        )


class AskUserTool(BaseTool):
    name = "AskUser"
    description = "Ask the user a question"
    input_schema = {
        "type": "object",
        "properties": {"question": {"type": "string"}},
        "required": ["question"],
    }

    def is_readonly(self, input: dict) -> bool:
        return True

    def permission_summary(self, input: dict) -> str:
        return str(input.get("question", ""))[:160]

    def run(self, input: dict, context: ToolContext) -> ToolResult:
        if context.ask_user is None:
            return ToolResult(ok=False, content="No interactive question handler is available.")
        return ToolResult(content=str(context.ask_user(str(input["question"]))))


class AgentTool(BaseTool):
    name = "Agent"
    description = "Run a sub-agent"
    input_schema = {
        "type": "object",
        "properties": {
            "prompt": {"type": "string"},
            "agent_type": {"type": "string"},
            "background": {"type": "boolean"},
            "allowed_tools": {"type": "array", "items": {"type": "string"}},
            "max_turns": {"type": "integer"},
            "cost_limit": {"type": "number"},
            "isolate_worktree": {"type": "boolean"},
            "worktree": {"type": "boolean"},
        },
        "required": ["prompt"],
    }
    max_result_chars = 20_000

    def run(self, input: dict, context: ToolContext) -> ToolResult:
        if context.spawn_agent is None:
            return ToolResult(ok=False, content="Sub-agent runtime is not configured.")
        return self.truncate_result(ToolResult(content=str(context.spawn_agent(input))), context)


class TaskListTool(BaseTool):
    name = "TaskList"
    description = "List background tasks"
    input_schema = {"type": "object", "properties": {}}

    def is_readonly(self, input: dict) -> bool:
        return True

    def run(self, input: dict, context: ToolContext) -> ToolResult:
        if context.task_manager is None:
            return ToolResult(content="No task manager configured.")
        return ToolResult(content=context.task_manager.render_tasks())


class TaskOutputTool(BaseTool):
    name = "TaskOutput"
    description = "Read background task output"
    input_schema = {
        "type": "object",
        "properties": {"task_id": {"type": "string"}, "summary": {"type": "boolean"}},
        "required": ["task_id"],
    }

    def is_readonly(self, input: dict) -> bool:
        return True

    def run(self, input: dict, context: ToolContext) -> ToolResult:
        if context.task_manager is None:
            return ToolResult(content="No task manager configured.")
        return ToolResult(
            content=context.task_manager.read_output(
                str(input["task_id"]),
                summary=bool(input.get("summary", False)),
            )
        )


class TaskCancelTool(BaseTool):
    name = "TaskCancel"
    description = "Request cancellation of a background task"
    input_schema = {
        "type": "object",
        "properties": {"task_id": {"type": "string"}},
        "required": ["task_id"],
    }

    def permission_summary(self, input: dict) -> str:
        return f"Cancel task {input.get('task_id')}"

    def run(self, input: dict, context: ToolContext) -> ToolResult:
        if context.task_manager is None:
            return ToolResult(ok=False, content="No task manager configured.")
        task_id = str(input["task_id"])
        if context.task_manager.cancel(task_id):
            return ToolResult(content=f"Cancellation requested for {task_id}.")
        return ToolResult(ok=False, content=f"Task cannot be cancelled or was not found: {task_id}")


class TaskResumeTool(BaseTool):
    name = "TaskResume"
    description = "Resume a queued, cancelled, failed, or interrupted background task"
    input_schema = {
        "type": "object",
        "properties": {"task_id": {"type": "string"}, "background": {"type": "boolean"}},
        "required": ["task_id"],
    }

    def permission_summary(self, input: dict) -> str:
        return f"Resume task {input.get('task_id')}"

    def run(self, input: dict, context: ToolContext) -> ToolResult:
        if context.resume_task is None:
            return ToolResult(ok=False, content="No task resume handler configured.")
        return ToolResult(
            content=str(
                context.resume_task(
                    str(input["task_id"]),
                    background=bool(input.get("background", True)),
                )
            )
        )


class ExitPlanModeTool(BaseTool):
    name = "ExitPlanMode"
    description = "Submit an approved plan and leave plan mode"
    input_schema = {
        "type": "object",
        "properties": {"plan": {"type": "string"}},
        "required": ["plan"],
    }

    def run(self, input: dict, context: ToolContext) -> ToolResult:
        return ToolResult(content=f"Approved plan:\n{input.get('plan', '')}")


class EnterPlanModeTool(BaseTool):
    name = "EnterPlanMode"
    description = "Enter planning mode before making code changes"
    input_schema = {
        "type": "object",
        "properties": {"reason": {"type": "string"}},
    }

    def is_readonly(self, input: dict) -> bool:
        return True

    def run(self, input: dict, context: ToolContext) -> ToolResult:
        return ToolResult(content=f"Plan mode requested: {input.get('reason', '')}")
