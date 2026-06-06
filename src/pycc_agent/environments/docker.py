from __future__ import annotations

import os
import shlex
import subprocess
import uuid

from pycc_agent.environments.base import CommandResult


class DockerEnvironment:
    name = "docker"

    def __init__(
        self,
        *,
        image: str,
        cwd: str = "/workspace",
        executable: str = "docker",
        timeout: int = 60,
        run_args: list[str] | None = None,
    ):
        self.image = image
        self.cwd = cwd
        self.executable = executable
        self.timeout = timeout
        self.container_name = f"pycc-{uuid.uuid4().hex[:8]}"
        self.container_id: str | None = None
        self.run_args = run_args or ["--rm"]
        self._start()

    def _start(self) -> None:
        cmd = [
            self.executable,
            "run",
            "-d",
            "--name",
            self.container_name,
            "-w",
            self.cwd,
            *self.run_args,
            self.image,
            "sleep",
            "2h",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=120)
        self.container_id = result.stdout.strip()

    def execute(self, command: str, *, cwd: str | None = None, timeout: int | None = None) -> CommandResult:
        assert self.container_id is not None
        cmd = [
            self.executable,
            "exec",
            "-w",
            cwd or self.cwd,
            self.container_id,
            "bash",
            "-lc",
            command,
        ]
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
        quoted = shlex.quote(path)
        script = f"mkdir -p $(dirname {quoted}) && cat > {quoted}"
        subprocess.run(
            [self.executable, "exec", "-i", self.container_id or "", "bash", "-lc", script],
            input=content,
            text=True,
            check=True,
        )

    def cleanup(self) -> None:
        if self.container_id:
            subprocess.Popen(
                f"{self.executable} rm -f {self.container_id} >{os.devnull} 2>{os.devnull}",
                shell=True,
            )
            self.container_id = None

    def __del__(self) -> None:
        self.cleanup()
