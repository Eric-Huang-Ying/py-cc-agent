from __future__ import annotations

import os
import subprocess
from pathlib import Path

from pycc_agent.environments.base import CommandResult


class LocalEnvironment:
    name = "local"

    def __init__(self, *, cwd: str | None = None, env: dict[str, str] | None = None, timeout: int = 60):
        self.cwd = Path(cwd or os.getcwd()).resolve()
        self.env = env or {}
        self.timeout = timeout

    def execute(self, command: str, *, cwd: str | None = None, timeout: int | None = None) -> CommandResult:
        run_cwd = str(Path(cwd).resolve()) if cwd else str(self.cwd)
        try:
            result = subprocess.run(
                command,
                shell=True,
                cwd=run_cwd,
                env=os.environ | self.env,
                timeout=timeout or self.timeout,
                text=True,
                encoding="utf-8",
                errors="replace",
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            return CommandResult(output=result.stdout, returncode=result.returncode)
        except Exception as exc:
            raw = getattr(exc, "output", "") or ""
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
            return CommandResult(
                output=str(raw),
                returncode=-1,
                exception_info=f"{type(exc).__name__}: {exc}",
            )

    def read_file(self, path: str) -> str:
        return Path(path).read_text(encoding="utf-8", errors="replace")

    def write_file(self, path: str, content: str) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
