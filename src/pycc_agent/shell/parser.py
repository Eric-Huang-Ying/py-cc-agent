from __future__ import annotations

import re
import shlex
from dataclasses import dataclass

from pycc_agent.shell.risk import CommandRisk, max_risk


@dataclass(frozen=True)
class ShellCommandNode:
    text: str
    argv: tuple[str, ...]
    prefix: str
    risk: CommandRisk
    reasons: tuple[str, ...] = ()
    read_paths: tuple[str, ...] = ()
    write_paths: tuple[str, ...] = ()


@dataclass(frozen=True)
class ShellAnalysis:
    command: str
    nodes: tuple[ShellCommandNode, ...]
    risk: CommandRisk
    readonly: bool
    features: tuple[str, ...] = ()
    command_prefixes: tuple[str, ...] = ()
    read_paths: tuple[str, ...] = ()
    write_paths: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()


READONLY_BASES = {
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
    "which",
    "where",
    "type",
    "echo",
    "pytest",
    "ruff",
    "pyright",
    "mypy",
    "node",
}

WRITE_BASES = {
    "mkdir",
    "touch",
    "mv",
    "cp",
    "tee",
    "sed",
    "perl",
    "git",
    "python",
    "python3",
    "py",
    "npm",
    "yarn",
    "pnpm",
    "uv",
    "poetry",
    "docker",
    "kubectl",
}

DELETE_BASES = {"rm", "rmdir", "del", "erase", "unlink"}
NETWORK_BASES = {"curl", "wget", "scp", "rsync", "ssh", "gh"}
PACKAGE_BASES = {"pip", "conda", "brew", "apt", "apt-get", "choco", "winget"}
PERMISSION_BASES = {"chmod", "chown", "icacls", "takeown", "setfacl"}
SHELL_EXEC_BASES = {"sh", "bash", "zsh", "fish", "cmd", "powershell", "pwsh"}

READ_PATH_COMMANDS = {"cat", "head", "tail", "less", "more", "grep", "rg", "wc", "stat", "file"}
WRITE_PATH_COMMANDS = {"mkdir", "touch", "mv", "cp", "tee"}


def analyze_bash_command(command: str) -> ShellAnalysis:
    command = command.strip()
    features = _detect_features(command)
    segments = _split_segments(command)
    nodes = tuple(_analyze_segment(segment) for segment in segments if segment.strip())
    risks = [node.risk for node in nodes]

    if "background" in features:
        risks.append("background")
    if _has_unsafe_substitution(features):
        risks.append("unknown")
    if any(feature in features for feature in {"stdout_redirect", "append_redirect"}):
        risks.append("write")
    if "heredoc" in features:
        risks.append("unknown")

    risk = max_risk(risks)
    prefixes = tuple(dict.fromkeys(node.prefix for node in nodes if node.prefix))
    read_paths = tuple(dict.fromkeys([*(path for node in nodes for path in node.read_paths), *_input_redirect_paths(command)]))
    write_paths = tuple(dict.fromkeys([*(path for node in nodes for path in node.write_paths), *_redirect_paths(command)]))
    reasons = [reason for node in nodes for reason in node.reasons]
    if _has_unsafe_substitution(features):
        reasons.append("complex shell expansion requires confirmation")
    if "heredoc" in features:
        reasons.append("heredoc input requires confirmation")
    if not nodes and command:
        reasons.append("could not parse command")
    return ShellAnalysis(
        command=command,
        nodes=nodes,
        risk=risk,
        readonly=risk == "readonly",
        features=tuple(features),
        command_prefixes=prefixes,
        read_paths=read_paths,
        write_paths=write_paths,
        reasons=tuple(dict.fromkeys(reasons)),
    )


def _detect_features(command: str) -> list[str]:
    features: list[str] = []
    checks = [
        ("pipeline", r"(?<!\|)\|(?!\|)"),
        ("and_chain", r"&&"),
        ("or_chain", r"\|\|"),
        ("sequence", r";"),
        ("subshell", r"\([^)]*\)"),
        ("command_substitution", r"\$\(|`"),
        ("variable_expansion", r"\$[{A-Za-z_][A-Za-z0-9_}]*"),
        ("heredoc", r"<<"),
        ("input_redirect", r"(?:^|\s)(?:[0-9])?<(?!<)"),
        ("append_redirect", r">>"),
        ("stdout_redirect", r"(?<![0-9])>(?!&)|[0-9]>[^&]"),
        ("background", r"(^|[^&])&\s*$|\bnohup\b"),
    ]
    for name, pattern in checks:
        if re.search(pattern, command):
            features.append(name)
    return features


def _has_unsafe_substitution(features: list[str] | tuple[str, ...]) -> bool:
    return any(name in features for name in {"command_substitution", "subshell"})


def _split_segments(command: str) -> list[str]:
    segments: list[str] = []
    current: list[str] = []
    quote = ""
    escaped = False
    index = 0
    while index < len(command):
        char = command[index]
        if escaped:
            current.append(char)
            escaped = False
            index += 1
            continue
        if char == "\\":
            current.append(char)
            escaped = True
            index += 1
            continue
        if quote:
            current.append(char)
            if char == quote:
                quote = ""
            index += 1
            continue
        if char in {"'", '"'}:
            quote = char
            current.append(char)
            index += 1
            continue
        if command.startswith("&&", index) or command.startswith("||", index):
            _append_segment(segments, current)
            current = []
            index += 2
            continue
        if char in {";", "|"}:
            _append_segment(segments, current)
            current = []
            index += 1
            continue
        current.append(char)
        index += 1
    _append_segment(segments, current)
    return segments


def _append_segment(segments: list[str], current: list[str]) -> None:
    segment = "".join(current).strip()
    if segment:
        segments.append(segment)


def _analyze_segment(segment: str) -> ShellCommandNode:
    argv = _tokenize(segment)
    if not argv:
        return ShellCommandNode(segment, (), "", "unknown", ("empty command segment",))
    base = _normalize_base(argv[0])
    prefix = _prefix(argv)
    risk, reasons = _risk_for_argv(base, argv)
    read_paths = _paths_after_options(argv[1:]) if base in READ_PATH_COMMANDS else ()
    write_paths = _paths_after_options(argv[1:]) if base in WRITE_PATH_COMMANDS else ()
    return ShellCommandNode(
        text=segment,
        argv=tuple(argv),
        prefix=prefix,
        risk=risk,
        reasons=tuple(reasons),
        read_paths=read_paths,
        write_paths=write_paths,
    )


def _tokenize(segment: str) -> list[str]:
    try:
        return shlex.split(segment, posix=True)
    except ValueError:
        try:
            return shlex.split(segment, posix=False)
        except ValueError:
            return []


def _normalize_base(base: str) -> str:
    name = base.replace("\\", "/").rsplit("/", 1)[-1].lower()
    if name.endswith(".exe"):
        name = name[:-4]
    return name


def _prefix(argv: list[str]) -> str:
    base = _normalize_base(argv[0])
    if base == "git" and len(argv) >= 2:
        return "git " + argv[1].lower()
    if base in {"python", "python3", "py"} and len(argv) >= 3 and argv[1] == "-m":
        return f"{base} -m {argv[2].lower()}"
    if base in {"npm", "yarn", "pnpm"} and len(argv) >= 2:
        return f"{base} {argv[1].lower()}"
    if base in {"pip", "uv", "poetry", "conda"} and len(argv) >= 2:
        return f"{base} {argv[1].lower()}"
    if base in {"docker", "kubectl"} and len(argv) >= 2:
        return f"{base} {argv[1].lower()}"
    return base


def _risk_for_argv(base: str, argv: list[str]) -> tuple[CommandRisk, list[str]]:
    joined = " ".join(argv).lower()
    if base in DELETE_BASES:
        return "delete", [f"{base} can delete files"]
    if base in PERMISSION_BASES:
        return "permission_change", [f"{base} changes permissions"]
    if base in NETWORK_BASES:
        return "network", [f"{base} may access the network"]
    if base in PACKAGE_BASES:
        return "package_install", [f"{base} may install packages"]
    if base in SHELL_EXEC_BASES:
        return "unknown", [f"{base} executes nested shell code"]
    if base == "git":
        return _git_risk(argv)
    if base in {"npm", "yarn", "pnpm"}:
        return _node_package_risk(argv)
    if base in {"python", "python3", "py"}:
        return _python_risk(argv, joined)
    if base in {"pip", "uv", "poetry", "conda"}:
        return _package_manager_risk(base, argv)
    if base == "docker":
        return _docker_risk(argv)
    if base == "kubectl":
        return _kubectl_risk(argv)
    if base in READONLY_BASES:
        return "readonly", []
    if base in WRITE_BASES:
        return "write", [f"{base} may modify files"]
    return "unknown", [f"unknown command: {base}"]


def _git_risk(argv: list[str]) -> tuple[CommandRisk, list[str]]:
    sub = argv[1].lower() if len(argv) >= 2 else ""
    readonly = {"status", "log", "diff", "show", "grep", "branch", "rev-parse", "remote", "ls-files", "blame"}
    write = {"add", "commit", "checkout", "switch", "merge", "stash", "restore", "tag"}
    delete = {"clean"}
    if sub == "push":
        return "git_push", ["git push publishes changes"]
    if sub in delete or (sub == "branch" and any(arg in {"-d", "-D", "--delete"} for arg in argv[2:])):
        return "delete", ["git command can delete local data"]
    if sub == "reset" and "--hard" in argv:
        return "delete", ["git reset --hard can discard changes"]
    if sub == "reset":
        return "write", ["git reset changes repository state"]
    if sub == "checkout" and "--" in argv:
        return "delete", ["git checkout -- can discard file changes"]
    if sub in write:
        return "write", [f"git {sub} changes repository state"]
    if sub in readonly:
        return "readonly", []
    return "unknown", [f"unknown git subcommand: {sub or '<none>'}"]


def _node_package_risk(argv: list[str]) -> tuple[CommandRisk, list[str]]:
    sub = argv[1].lower() if len(argv) >= 2 else ""
    if sub in {"install", "i", "add", "upgrade", "update"}:
        return "package_install", [f"{argv[0]} {sub} installs or updates packages"]
    if sub in {"test", "list", "ls", "version", "--version", "-v"}:
        return "readonly", []
    if sub == "run" and len(argv) >= 3 and argv[2].lower() in {"test", "lint", "typecheck"}:
        return "readonly", []
    return "unknown", [f"npm-style command may run project scripts: {sub or '<none>'}"]


def _python_risk(argv: list[str], joined: str) -> tuple[CommandRisk, list[str]]:
    if "-c" in argv:
        return "unknown", ["python -c executes inline code"]
    if len(argv) >= 3 and argv[1] == "-m":
        module = argv[2].lower()
        if module in {"pytest", "compileall", "unittest", "py_compile", "ruff", "mypy", "pyright"}:
            return "readonly", []
        if module == "pip" and any(arg.lower() == "install" for arg in argv[3:]):
            return "package_install", ["python -m pip install installs packages"]
    if re.search(r"\b(setup\.py|build|install)\b", joined):
        return "package_install", ["python command may build or install packages"]
    return "readonly", []


def _package_manager_risk(base: str, argv: list[str]) -> tuple[CommandRisk, list[str]]:
    sub = argv[1].lower() if len(argv) >= 2 else ""
    if sub in {"install", "add", "update", "upgrade", "sync"}:
        return "package_install", [f"{base} {sub} changes packages"]
    if sub in {"list", "show", "--version", "-v", "version", "freeze"}:
        return "readonly", []
    return "unknown", [f"package manager command needs review: {base} {sub}"]


def _docker_risk(argv: list[str]) -> tuple[CommandRisk, list[str]]:
    sub = argv[1].lower() if len(argv) >= 2 else ""
    if sub in {"rm", "rmi"} or "prune" in argv:
        return "delete", ["docker command deletes containers/images/resources"]
    if sub in {"run", "compose", "build", "pull", "push"}:
        return "network", [f"docker {sub} may modify local state or use the network"]
    if sub in {"ps", "images", "logs", "inspect"}:
        return "readonly", []
    return "unknown", [f"unknown docker command: {sub or '<none>'}"]


def _kubectl_risk(argv: list[str]) -> tuple[CommandRisk, list[str]]:
    sub = argv[1].lower() if len(argv) >= 2 else ""
    if sub in {"delete", "apply", "replace", "scale", "rollout", "patch"}:
        return "network", [f"kubectl {sub} changes cluster state"]
    if sub in {"get", "describe", "logs", "config"}:
        return "readonly", []
    return "unknown", [f"unknown kubectl command: {sub or '<none>'}"]


def _paths_after_options(args: list[str]) -> tuple[str, ...]:
    paths = []
    skip_next = False
    for arg in args:
        if skip_next:
            skip_next = False
            continue
        if _is_redirection_token(arg):
            skip_next = _redirection_takes_separate_target(arg)
            continue
        if arg in {"-o", "--output", "-f", "--file"}:
            skip_next = True
            continue
        if arg.startswith("-"):
            continue
        if re.search(r"[\\/]|\.([A-Za-z0-9]{1,8})$", arg) or arg in {".", ".."}:
            paths.append(arg)
    return tuple(paths)


def _is_redirection_token(arg: str) -> bool:
    return bool(re.match(r"^(?:[0-9])?(?:>>?|<|<<|<<<).*$", arg))


def _redirection_takes_separate_target(arg: str) -> bool:
    return arg in {">", ">>", "1>", "1>>", "2>", "2>>", "<", "0<", "<<", "<<<"}


def _redirect_paths(command: str) -> tuple[str, ...]:
    paths = []
    for match in re.finditer(r"(?:^|\s)(?:[0-9])?(?:>>|>)(?!&)\s*([^\s|;&]+)", command):
        target = match.group(1).strip("\"'")
        if target:
            paths.append(target)
    return tuple(paths)


def _input_redirect_paths(command: str) -> tuple[str, ...]:
    paths = []
    for match in re.finditer(r"(?:^|\s)(?:[0-9])?<(?!<)\s*([^\s|;&]+)", command):
        target = match.group(1).strip("\"'")
        if target:
            paths.append(target)
    return tuple(paths)
