from __future__ import annotations

from pathlib import Path

from pycc_agent.config import EnvironmentConfig, ProjectSettings
from pycc_agent.environments.base import Environment
from pycc_agent.environments.docker import DockerEnvironment
from pycc_agent.environments.local import LocalEnvironment
from pycc_agent.environments.ssh import SSHEnvironment


class EnvironmentFactory:
    @staticmethod
    def create(settings: ProjectSettings, *, project_root: Path) -> Environment:
        name = settings.default_environment or "local"
        spec = settings.environments.get(name, EnvironmentConfig(type=name))
        env_type = spec.type or name
        if env_type == "local":
            return LocalEnvironment(
                cwd=spec.cwd or str(project_root),
                env=spec.env,
                timeout=spec.timeout,
            )
        if env_type == "docker":
            if not spec.image:
                raise ValueError(f"Environment {name!r} requires an image.")
            return DockerEnvironment(
                image=spec.image,
                cwd=spec.cwd or "/workspace",
                executable=spec.executable or "docker",
                timeout=spec.timeout,
                run_args=spec.run_args or None,
            )
        if env_type == "ssh":
            if not spec.host:
                raise ValueError(f"Environment {name!r} requires a host.")
            return SSHEnvironment(
                host=spec.host,
                cwd=spec.cwd or "~",
                timeout=spec.timeout,
                ssh_args=spec.ssh_args,
            )
        raise ValueError(f"Unknown environment type: {env_type}")

    @staticmethod
    def describe(settings: ProjectSettings) -> str:
        name = settings.default_environment or "local"
        spec = settings.environments.get(name, EnvironmentConfig(type=name))
        env_type = spec.type or name
        if env_type == "local":
            return f"{name} -> local cwd={spec.cwd or '<project>'}"
        if env_type == "docker":
            return f"{name} -> docker image={spec.image or '<missing>'} cwd={spec.cwd or '/workspace'}"
        if env_type == "ssh":
            return f"{name} -> ssh host={spec.host or '<missing>'} cwd={spec.cwd or '~'}"
        return f"{name} -> {env_type}"
