from __future__ import annotations

import os
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from pycc_agent.paths import GlobalPaths, ProjectPaths
from pycc_agent.serde import read_yaml, write_yaml


def load_env_files(cwd: Path | str) -> list[Path]:
    """Load .env files from cwd and its parents, with nearer files winning."""
    root = Path(cwd).resolve()
    if root.is_file():
        root = root.parent
    env_files = [path / ".env" for path in reversed([root, *root.parents]) if (path / ".env").exists()]
    for path in env_files:
        for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export ") :].lstrip()
            key, value = line.split("=", 1)
            key = key.strip()
            if not key:
                continue
            os.environ[key] = _parse_env_value(value)
    return env_files


def _parse_env_value(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


class ProviderConfig(BaseModel):
    name: str
    model: str
    base_url: str | None = None
    api_key_env: str | None = None
    api_key: str | None = None
    model_kwargs: dict[str, Any] = Field(default_factory=dict)
    supports_tool_calls: bool = True
    supports_thinking: bool = False
    supports_json_mode: bool = False
    context_window: int | None = None
    max_output_tokens: int | None = None
    input_cost_per_million: float | None = None
    output_cost_per_million: float | None = None
    retry_attempts: int = 3
    timeout: int | None = None
    tags: list[str] = Field(default_factory=list)

    def resolved_api_key(self) -> str | None:
        if self.api_key_env:
            return os.getenv(self.api_key_env)
        return self.api_key

    @property
    def is_deepseek(self) -> bool:
        text = " ".join([self.name, self.model, self.base_url or "", *self.tags]).lower()
        return "deepseek" in text


class ProvidersFile(BaseModel):
    active: str | None = None
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)


class EnvironmentConfig(BaseModel):
    type: str = "local"
    cwd: str | None = None
    timeout: int = 60
    env: dict[str, str] = Field(default_factory=dict)
    image: str | None = None
    executable: str | None = None
    run_args: list[str] = Field(default_factory=list)
    host: str | None = None
    ssh_args: list[str] = Field(default_factory=list)


class PermissionRule(BaseModel):
    decision: Literal["allow", "ask", "deny"]
    tool: str = "*"
    summary: str | None = None
    path: str | None = None
    command: str | None = None
    mode: str | None = None
    source: str = "project"
    reason: str = "project permission rule"


class ProjectSettings(BaseModel):
    permission_mode: str = "default"
    plan_return_permission_mode: str | None = None
    always_allow: list[str] = Field(default_factory=list)
    always_deny: list[str] = Field(default_factory=list)
    always_ask: list[str] = Field(default_factory=list)
    permission_rules: list[PermissionRule] = Field(default_factory=list)
    max_turns: int = 30
    cost_limit: float = 3.0
    auto_compact_chars: int = 120_000
    default_environment: str = "local"
    environments: dict[str, EnvironmentConfig] = Field(default_factory=dict)
    workspace_dirs: list[str] = Field(default_factory=list)


@dataclass
class ConfigManager:
    global_paths: GlobalPaths
    project_paths: ProjectPaths
    env_files: list[Path] = dataclass_field(default_factory=list)

    @classmethod
    def create(cls, cwd: Path | str) -> ConfigManager:
        env_files = load_env_files(cwd)
        global_paths = GlobalPaths.default()
        project_paths = ProjectPaths.from_cwd(cwd)
        configure_cache_environment(global_paths.root)
        global_paths.ensure()
        project_paths.ensure()
        return cls(global_paths=global_paths, project_paths=project_paths, env_files=env_files)

    def load_providers(self) -> ProvidersFile:
        data = read_yaml(self.global_paths.providers, {"active": None, "providers": {}})
        providers = data.get("providers", {})
        normalized = {}
        for name, cfg in providers.items():
            provider = ProviderConfig(name=name, **({k: v for k, v in cfg.items() if k != "name"}))
            normalized[name] = normalize_provider_profile(provider)
        return ProvidersFile(active=data.get("active"), providers=normalized)

    def save_providers(self, providers: ProvidersFile) -> None:
        data = providers.model_dump(mode="json")
        write_yaml(self.global_paths.providers, data)

    def upsert_provider(self, provider: ProviderConfig, *, activate: bool = True) -> None:
        provider = normalize_provider_profile(provider)
        providers = self.load_providers()
        providers.providers[provider.name] = provider
        if activate:
            providers.active = provider.name
        self.save_providers(providers)

    def active_provider(self) -> ProviderConfig | None:
        providers = self.load_providers()
        if providers.active and providers.active in providers.providers:
            return providers.providers[providers.active]
        if providers.providers:
            return next(iter(providers.providers.values()))
        return None

    def load_project_settings(self) -> ProjectSettings:
        data = read_yaml(self.project_paths.settings, {})
        return ProjectSettings(**data)

    def save_project_settings(self, settings: ProjectSettings) -> None:
        write_yaml(self.project_paths.settings, settings.model_dump(mode="json"))


def configure_cache_environment(root: Path) -> None:
    cache_defaults = {
        "PYCC_AGENT_HOME": root,
        "PIP_CACHE_DIR": root / "pip-cache",
        "RUFF_CACHE_DIR": root / "ruff-cache",
        "PYTEST_CACHE_DIR": root / "pytest-cache",
        "PYTHONPYCACHEPREFIX": root / "pycache",
        "XDG_CACHE_HOME": root / "xdg-cache",
        "TMP": root / "tmp",
        "TEMP": root / "tmp",
    }
    for name, path in cache_defaults.items():
        os.environ[name] = str(path)
        path.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")


def normalize_provider_profile(provider: ProviderConfig) -> ProviderConfig:
    if provider.name.lower() in {"deepseek", "deepseekv4pro"} or provider.is_deepseek:
        updated = provider.model_copy(deep=True)
        if updated.model and "/" not in updated.model:
            updated.model = f"openai/{updated.model}"
        updated.base_url = updated.base_url or os.getenv("DEEPSEEK_BASE_URL") or "https://api.deepseek.com"
        updated.api_key_env = updated.api_key_env or "DEEPSEEK_API_KEY"
        updated.supports_tool_calls = True
        updated.supports_json_mode = True
        updated.context_window = updated.context_window or 64_000
        tags = set(updated.tags)
        tags.update({"deepseek", "openai-compatible"})
        updated.tags = sorted(tags)
        return updated
    return provider
