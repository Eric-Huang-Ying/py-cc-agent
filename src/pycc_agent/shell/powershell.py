from __future__ import annotations

import re

from pycc_agent.shell.parser import ShellAnalysis, ShellCommandNode
from pycc_agent.shell.risk import CommandRisk, max_risk

READONLY_VERBS = {
    "Get",
    "Select",
    "Where",
    "Measure",
    "Resolve",
    "Test",
    "Format",
    "Compare",
}

WRITE_VERBS = {"Set", "Add", "New", "Copy", "Move", "Rename", "Out", "Start"}
DELETE_VERBS = {"Remove", "Clear"}
NETWORK_COMMANDS = {"Invoke-WebRequest", "Invoke-RestMethod", "iwr", "irm", "curl", "wget"}
PERMISSION_COMMANDS = {"Set-ExecutionPolicy", "icacls", "takeown"}
PACKAGE_COMMANDS = {"Install-Module", "Install-Package", "winget", "choco"}
PATH_PARAMETERS = {"-path", "-literalpath", "-destination", "-filepath", "-outputpath", "-pspath"}
VALUE_PARAMETERS = {
    "-value",
    "-inputobject",
    "-encoding",
    "-filter",
    "-pattern",
    "-replace",
    "-argumentlist",
    "-command",
    "-c",
}


def analyze_powershell_command(command: str) -> ShellAnalysis:
    command = command.strip()
    features = _detect_features(command)
    segments = [part.strip() for part in re.split(r";|\|", command) if part.strip()]
    nodes = tuple(_analyze_segment(segment) for segment in segments)
    risks = [node.risk for node in nodes]
    if "background" in features:
        risks.append("background")
    if "redirect" in features:
        risks.append("write")
    risk = max_risk(risks)
    write_paths = [path for node in nodes for path in node.write_paths]
    write_paths.extend(_redirect_paths(command))
    return ShellAnalysis(
        command=command,
        nodes=nodes,
        risk=risk,
        readonly=risk == "readonly",
        features=tuple(features),
        command_prefixes=tuple(dict.fromkeys(node.prefix for node in nodes if node.prefix)),
        read_paths=tuple(path for node in nodes for path in node.read_paths),
        write_paths=tuple(dict.fromkeys(write_paths)),
        reasons=tuple(dict.fromkeys(reason for node in nodes for reason in node.reasons)),
    )


def _detect_features(command: str) -> list[str]:
    features = []
    if "|" in command:
        features.append("pipeline")
    if ";" in command:
        features.append("sequence")
    if re.search(r">>|(?<![0-9])>(?!&)|Out-File", command, re.IGNORECASE):
        features.append("redirect")
    if re.search(r"Start-Job|Start-Process|&\s*$", command, re.IGNORECASE):
        features.append("background")
    if re.search(r"Invoke-Expression|\biex\b", command, re.IGNORECASE):
        features.append("dynamic_execution")
    return features


def _analyze_segment(segment: str) -> ShellCommandNode:
    parts = re.findall(r'"[^"]*"|\'[^\']*\'|\S+', segment)
    parts = [part.strip("\"'") for part in parts]
    if not parts:
        return ShellCommandNode(segment, (), "", "unknown", ("empty command segment",))
    command = parts[0]
    risk, reasons = _risk(command, parts)
    return ShellCommandNode(
        text=segment,
        argv=tuple(parts),
        prefix=_prefix(parts),
        risk=risk,
        reasons=tuple(reasons),
        read_paths=_paths(parts, risk=risk) if risk == "readonly" else (),
        write_paths=_paths(parts, risk=risk) if risk in {"write", "delete"} else (),
    )


def _prefix(parts: list[str]) -> str:
    command = parts[0]
    if command.lower() == "git" and len(parts) >= 2:
        return f"git {parts[1].lower()}"
    return command


def _risk(command: str, parts: list[str]) -> tuple[CommandRisk, list[str]]:
    normalized = command.strip().lower()
    if normalized in {"powershell", "pwsh", "powershell.exe", "pwsh.exe"}:
        lowered = [part.lower() for part in parts]
        for flag in ["-command", "-c"]:
            if flag in lowered:
                index = lowered.index(flag)
                nested = " ".join(parts[index + 1 :])
                if nested:
                    nested_analysis = analyze_powershell_command(nested)
                    return nested_analysis.risk, list(nested_analysis.reasons)
        return "unknown", [f"{command} executes nested PowerShell code"]
    if normalized in {"invoke-expression", "iex"}:
        return "permission_change", [f"{command} executes dynamic code"]
    canonical = next((item for item in NETWORK_COMMANDS | PERMISSION_COMMANDS | PACKAGE_COMMANDS if item.lower() == normalized), command)
    if canonical in NETWORK_COMMANDS:
        return "network", [f"{command} may access the network"]
    if canonical in PERMISSION_COMMANDS:
        return "permission_change", [f"{command} changes permissions or execution policy"]
    if canonical in PACKAGE_COMMANDS:
        return "package_install", [f"{command} installs packages"]
    if normalized in {"git", "python", "python3", "py", "pytest", "ruff", "pyright"}:
        from pycc_agent.shell.parser import analyze_bash_command

        analysis = analyze_bash_command(" ".join(parts))
        return analysis.risk, list(analysis.reasons)
    if "-" in command:
        verb = command.split("-", 1)[0]
        if verb in DELETE_VERBS:
            return "delete", [f"{command} can delete or clear state"]
        if verb in WRITE_VERBS:
            return "write", [f"{command} can modify files or processes"]
        if verb in READONLY_VERBS:
            return "readonly", []
    if normalized in {"dir", "ls", "pwd", "echo", "cat", "type"}:
        return "readonly", []
    return "unknown", [f"unknown PowerShell command: {command}"]


def _paths(parts: list[str], *, risk: CommandRisk) -> tuple[str, ...]:
    paths = []
    positional = []
    skip_next = False
    collect_next_path = False
    for arg in parts[1:]:
        if collect_next_path:
            paths.append(arg.strip("\"'"))
            collect_next_path = False
            continue
        if skip_next:
            skip_next = False
            continue
        parameter, inline_value = _split_parameter_value(arg)
        if parameter in PATH_PARAMETERS:
            if inline_value:
                paths.append(inline_value)
            else:
                collect_next_path = True
            continue
        if parameter in VALUE_PARAMETERS:
            skip_next = inline_value == ""
            continue
        if arg.startswith("-"):
            continue
        positional.append(arg)

    command = parts[0].lower()
    verb = parts[0].split("-", 1)[0] if "-" in parts[0] else ""
    if risk in {"readonly", "delete"}:
        paths.extend(arg for arg in positional if _looks_like_path(arg))
    elif command in {"out-file", "set-content", "add-content", "new-item"} or verb in {"Set", "Add", "New", "Out"}:
        first = next((arg for arg in positional if _looks_like_path(arg)), "")
        if first:
            paths.append(first)
    elif command in {"copy-item", "move-item", "rename-item"} or verb in {"Copy", "Move", "Rename"}:
        paths.extend(arg for arg in positional[:2] if _looks_like_path(arg))
    else:
        paths.extend(arg for arg in positional if _looks_like_path(arg))
    return tuple(dict.fromkeys(paths))


def _split_parameter_value(arg: str) -> tuple[str, str]:
    if ":" not in arg:
        return arg.lower(), ""
    name, value = arg.split(":", 1)
    return name.lower(), value.strip("\"'")


def _looks_like_path(arg: str) -> bool:
    if not arg:
        return False
    if re.match(r"^[A-Za-z]+://", arg):
        return False
    return bool(re.search(r"[\\/]|\.([A-Za-z0-9]{1,8})$", arg) or arg in {".", ".."})


def _redirect_paths(command: str) -> tuple[str, ...]:
    paths = []
    for match in re.finditer(r"(?:^|\s)(?:[0-9]|\*)?(?:>>|>)(?!&)\s*([^\s|;&]+)", command):
        target = match.group(1).strip("\"'")
        if target:
            paths.append(target)
    return tuple(paths)
