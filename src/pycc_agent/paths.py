from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

APP_NAME = "py-cc-agent"
PROJECT_DIRNAME = ".py-cc-agent"
ENV_HOME = "PYCC_AGENT_HOME"


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    state: Path
    settings: Path
    sessions: Path
    tool_results: Path
    memory: Path
    skills: Path
    agents: Path
    tasks: Path
    plugins: Path
    mcp: Path
    worktrees: Path

    @classmethod
    def from_cwd(cls, cwd: Path | str) -> ProjectPaths:
        root = Path(cwd).resolve()
        state = root / PROJECT_DIRNAME
        return cls(
            root=root,
            state=state,
            settings=state / "settings.yaml",
            sessions=state / "sessions",
            tool_results=state / "tool-results",
            memory=state / "memory",
            skills=state / "skills",
            agents=state / "agents",
            tasks=state / "tasks",
            plugins=state / "plugins",
            mcp=state / "mcp.yaml",
            worktrees=state / "worktrees",
        )

    def ensure(self) -> None:
        for path in [
            self.state,
            self.sessions,
            self.tool_results,
            self.memory,
            self.skills,
            self.agents,
            self.tasks,
            self.plugins,
            self.worktrees,
        ]:
            path.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class GlobalPaths:
    root: Path
    config: Path
    providers: Path
    mcp: Path
    plugins: Path
    skills: Path

    @classmethod
    def default(cls) -> GlobalPaths:
        configured_home = os.environ.get(ENV_HOME)
        if configured_home:
            root = Path(configured_home).expanduser()
        elif sys.platform == "win32":
            root = Path("D:/py-cc-agent")
        else:
            root = Path.home() / f".{APP_NAME}"
        return cls(
            root=root,
            config=root / "config.yaml",
            providers=root / "providers.yaml",
            mcp=root / "mcp.yaml",
            plugins=root / "plugins",
            skills=root / "skills",
        )

    def ensure(self) -> None:
        for path in [self.root, self.plugins, self.skills]:
            path.mkdir(parents=True, exist_ok=True)
