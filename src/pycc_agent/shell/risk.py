from __future__ import annotations

from typing import Literal

CommandRisk = Literal[
    "readonly",
    "write",
    "delete",
    "network",
    "package_install",
    "permission_change",
    "git_push",
    "background",
    "unknown",
]

RISK_ORDER: dict[CommandRisk, int] = {
    "readonly": 0,
    "write": 10,
    "network": 20,
    "package_install": 30,
    "permission_change": 40,
    "git_push": 50,
    "background": 60,
    "delete": 70,
    "unknown": 80,
}


def max_risk(values: list[CommandRisk]) -> CommandRisk:
    if not values:
        return "unknown"
    return max(values, key=lambda value: RISK_ORDER[value])


def summarize_analysis(analysis: object) -> str:
    risk = getattr(analysis, "risk", "unknown")
    readonly = getattr(analysis, "readonly", False)
    prefixes = ", ".join(getattr(analysis, "command_prefixes", [])[:5]) or "<none>"
    features = ", ".join(getattr(analysis, "features", [])[:8]) or "simple"
    read_paths = ", ".join(getattr(analysis, "read_paths", [])[:5])
    write_paths = ", ".join(getattr(analysis, "write_paths", [])[:5])
    reason = "; ".join(getattr(analysis, "reasons", [])[:4])
    base = f"risk={risk} readonly={str(readonly).lower()} prefixes={prefixes} features={features}"
    if read_paths:
        base += f" read_paths={read_paths}"
    if write_paths:
        base += f" write_paths={write_paths}"
    if reason:
        base += f" reasons={reason}"
    return base
