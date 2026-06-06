from __future__ import annotations

import shlex
import subprocess

from pycc_agent.environments.base import CommandResult


class SSHEnvironment:
    name = "ssh"

    def __init__(self, *, host: str, cwd: str = "~", timeout: int = 60, ssh_args: list[str] | None = None):
        self.host = host
        self.cwd = cwd
        self.timeout = timeout
        self.ssh_args = ssh_args or []

    def execute(self, command: str, *, cwd: str | None = None, timeout: int | None = None) -> CommandResult:
        remote = f"cd {shlex.quote(cwd or self.cwd)} && {command}"
        cmd = ["ssh", *self.ssh_args, self.host, "bash", "-lc", shlex.quote(remote)]
        try:
            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout or self.timeout,
            )
            return CommandResult(output=result.stdout, returncode=result.returncode)
        except Exception as exc:
            return CommandResult(returncode=-1, exception_info=f"{type(exc).__name__}: {exc}")

    def read_file(self, path: str) -> str:
        return self.execute(f"cat {shlex.quote(path)}").output

    def write_file(self, path: str, content: str) -> None:
        remote = f"mkdir -p $(dirname {shlex.quote(path)}) && cat > {shlex.quote(path)}"
        subprocess.run(
            ["ssh", *self.ssh_args, self.host, "bash", "-lc", shlex.quote(remote)],
            input=content,
            text=True,
            check=True,
            timeout=self.timeout,
        )
