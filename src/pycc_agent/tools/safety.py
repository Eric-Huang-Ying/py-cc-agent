from __future__ import annotations

import re
import shlex

from pycc_agent.shell import (
    CommandRisk,
    analyze_bash_command,
    analyze_powershell_command,
    summarize_analysis,
)

READONLY_COMMANDS = {
    "cat",
    "head",
    "tail",
    "less",
    "more",
    "ls",
    "dir",
    "pwd",
    "find",
    "grep",
    "rg",
    "ag",
    "wc",
    "stat",
    "file",
    "git",
    "python",
    "python3",
    "pytest",
    "npm",
    "node",
    "Get-ChildItem",
    "Get-Content",
    "Get-Location",
    "Select-String",
    "Where-Object",
    "Measure-Object",
    "Resolve-Path",
    "Test-Path",
}

DANGEROUS_PATTERNS = [
    r"\brm\s+-[^\n]*r",
    r"\brm\s+-[^\n]*f",
    r"\brmdir\b",
    r"\bdel\b",
    r"\berase\b",
    r"\bRemove-Item\b",
    r"\bRemove-Item\b[^\n]*-Recurse",
    r"\bSet-ExecutionPolicy\b",
    r"\bInvoke-Expression\b",
    r"\biex\b",
    r"\bmv\b",
    r"\bcp\b",
    r"\bMove-Item\b",
    r"\bCopy-Item\b",
    r"\bNew-Item\b",
    r"\bSet-Content\b",
    r"\bAdd-Content\b",
    r"\bOut-File\b",
    r"\bchmod\b",
    r"\bchown\b",
    r"\bicacls\b",
    r"\btakeown\b",
    r"\bmkfs\b",
    r"\bdd\b",
    r"\bshutdown\b",
    r"\breboot\b",
    r"\bgit\s+push\b",
    r"\bgit\s+clean\b[^\n]*-[^\n]*f",
    r"\bgit\s+reset\s+--hard\b",
    r"\bgit\s+checkout\s+--\b",
    r"\bgit\s+branch\s+-D\b",
    r"\bgit\s+rebase\b",
    r"\bnpm\s+install\b",
    r"\bnpm\s+i\b",
    r"\byarn\s+add\b",
    r"\bpnpm\s+add\b",
    r"\bpip\s+install\b",
    r"\bpython\s+-m\s+pip\s+install\b",
    r"\buv\s+pip\s+install\b",
    r"\bpoetry\s+add\b",
    r"\bconda\s+install\b",
    r"\bdocker\s+(rm|rmi|system\s+prune|volume\s+rm)\b",
    r"\bkubectl\s+(delete|apply|replace|scale|rollout)\b",
    r"\bcurl\b.*\|\s*(sh|bash)",
    r"\bwget\b.*\|\s*(sh|bash)",
    r"\bInvoke-WebRequest\b.*\|\s*(iex|Invoke-Expression)",
    r">\s*[^&]",
    r">>",
]


def command_base(command: str) -> str:
    try:
        parts = shlex.split(command, posix=False)
    except ValueError:
        return ""
    return parts[0] if parts else ""


def is_dangerous_command(command: str) -> bool:
    risk = classify_command_risk(command)
    return risk not in {"readonly", "unknown"}


def is_readonly_command(command: str) -> bool:
    return classify_command_risk(command) == "readonly"


def classify_command_risk(command: str) -> CommandRisk:
    base = command_base(command).lower()
    if base in {"powershell", "pwsh"}:
        return analyze_powershell_command(command).risk
    if re.search(r"\b(Get-|Set-|New-|Remove-|Select-|Where-|Measure-|Resolve-|Test-|Invoke-)", command):
        return analyze_powershell_command(command).risk
    return analyze_bash_command(command).risk


def command_permission_summary(command: str, *, shell: str = "bash") -> str:
    analysis = analyze_powershell_command(command) if shell.lower() in {"powershell", "pwsh"} else analyze_bash_command(command)
    return f"{command}\n{summarize_analysis(analysis)}"
