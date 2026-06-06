from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class MemoryEntry:
    name: str
    path: Path
    body: str
    memory_type: str = "project"
    title: str = ""
    tags: tuple[str, ...] = ()
    source: str = ""
    paths: tuple[str, ...] = ()
    created_at: str = ""
    updated_at: str = ""
    score: float = 0.0


class MemoryStore:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def list(self) -> list[MemoryEntry]:
        return [self._read_path(path) for path in sorted(self.root.rglob("*.md"))]

    def read(self, name: str) -> MemoryEntry | None:
        path = next((candidate for candidate in self._candidate_paths(name) if candidate.exists()), None)
        if path is None:
            return None
        return self._read_path(path)

    def write(self, name: str, body: str, *, memory_type: str = "project") -> MemoryEntry:
        path = self._path(name, memory_type=memory_type)
        path.parent.mkdir(parents=True, exist_ok=True)
        now = datetime.now(UTC).isoformat(timespec="seconds")
        existing = self.read(name)
        metadata = {
            "title": _title_from_name(name),
            "type": self._safe_type(memory_type),
            "tags": _infer_tags(body),
            "created_at": existing.created_at if existing else now,
            "updated_at": now,
            "source": "user",
            "paths": _infer_paths(body),
        }
        path.write_text(_dump_frontmatter(metadata, body), encoding="utf-8")
        entry = self._read_path(path)
        return MemoryEntry(
            name=path.stem,
            path=entry.path,
            body=entry.body,
            memory_type=entry.memory_type,
            title=entry.title,
            tags=entry.tags,
            source=entry.source,
            paths=entry.paths,
            created_at=entry.created_at,
            updated_at=entry.updated_at,
            score=entry.score,
        )

    def delete(self, name: str) -> bool:
        path = next((candidate for candidate in self._candidate_paths(name) if candidate.exists()), None)
        if path is None:
            return False
        path.unlink()
        return True

    def search(self, query: str, *, limit: int = 8) -> list[MemoryEntry]:
        entries = self.list()
        if not query.strip():
            return entries[:limit]
        scored = [(self._score(entry, query), entry) for entry in entries]
        scored = [(score, entry) for score, entry in scored if score > 0]
        scored.sort(key=lambda item: (-item[0], item[1].name))
        return [self._with_score(entry, score) for score, entry in scored[:limit]]

    def forget(self, query: str, *, limit: int = 8) -> list[MemoryEntry]:
        matches = self.search(query, limit=limit)
        for entry in matches:
            entry.path.unlink(missing_ok=True)
        return matches

    def doctor(self) -> str:
        entries = self.list()
        by_type: dict[str, int] = {}
        missing_frontmatter = []
        for entry in entries:
            by_type[entry.memory_type] = by_type.get(entry.memory_type, 0) + 1
            if not entry.title or not entry.updated_at:
                missing_frontmatter.append(entry.name)
        lines = [
            f"memory_root={self.root}",
            f"entries={len(entries)}",
            "types=" + (", ".join(f"{key}={value}" for key, value in sorted(by_type.items())) or "none"),
        ]
        if missing_frontmatter:
            lines.append("missing_or_legacy_frontmatter:")
            lines.extend(f"- {name}" for name in missing_frontmatter[:20])
        else:
            lines.append("frontmatter=ok")
        return "\n".join(lines)

    def render_context(self, *, max_files: int = 8, max_chars_per_file: int = 4000, user_prompt: str = "") -> str:
        entries = self.search(user_prompt, limit=max_files) if user_prompt.strip() else self.list()[:max_files]
        if not entries:
            return ""
        chunks = ["Project memory:"]
        for entry in entries[:max_files]:
            tags = f" tags={list(entry.tags)}" if entry.tags else ""
            score = f" score={entry.score:.2f}" if entry.score else ""
            chunks.append(
                f"## {entry.name} type={entry.memory_type}{tags}{score}\n"
                f"{entry.body[:max_chars_per_file]}"
            )
        return "\n\n".join(chunks)

    def _path(self, name: str, *, memory_type: str = "project") -> Path:
        raw_type = self._safe_type(memory_type)
        stem = re.sub(r"[^a-zA-Z0-9_.-]+", "-", name.strip()).strip(".-")
        if not stem:
            stem = "memory"
        if not stem.endswith(".md"):
            stem = f"{stem}.md"
        return self.root / raw_type / stem

    def _candidate_paths(self, name: str) -> list[Path]:
        typed = [self._path(name, memory_type=memory_type) for memory_type in ["project", "user", "feedback", "reference"]]
        legacy = self.root / (re.sub(r"[^a-zA-Z0-9_.-]+", "-", name.strip()).strip(".-") or "memory")
        if legacy.suffix != ".md":
            legacy = legacy.with_suffix(".md")
        return [*typed, legacy]

    @staticmethod
    def _safe_type(memory_type: str) -> str:
        raw_type = re.sub(r"[^a-zA-Z0-9_.-]+", "-", memory_type.strip()).strip(".-")
        if raw_type not in {"user", "feedback", "project", "reference"}:
            raw_type = "project"
        return raw_type

    def _read_path(self, path: Path) -> MemoryEntry:
        raw = path.read_text(encoding="utf-8", errors="replace")
        metadata, body = _split_frontmatter(raw)
        relative_name = str(path.relative_to(self.root).with_suffix("")).replace("\\", "/")
        memory_type = str(metadata.get("type") or path.parent.name if path.parent != self.root else "project")
        tags = _as_tuple(metadata.get("tags"))
        paths = _as_tuple(metadata.get("paths"))
        return MemoryEntry(
            name=relative_name,
            path=path,
            body=body,
            memory_type=self._safe_type(memory_type),
            title=str(metadata.get("title") or path.stem),
            tags=tags,
            source=str(metadata.get("source") or ""),
            paths=paths,
            created_at=str(metadata.get("created_at") or ""),
            updated_at=str(metadata.get("updated_at") or ""),
        )

    @staticmethod
    def _with_score(entry: MemoryEntry, score: float) -> MemoryEntry:
        return MemoryEntry(
            name=entry.name,
            path=entry.path,
            body=entry.body,
            memory_type=entry.memory_type,
            title=entry.title,
            tags=entry.tags,
            source=entry.source,
            paths=entry.paths,
            created_at=entry.created_at,
            updated_at=entry.updated_at,
            score=score,
        )

    def _score(self, entry: MemoryEntry, query: str) -> float:
        terms = _terms(query)
        if not terms:
            return 0.0
        raw_haystacks = {
            "name": entry.name,
            "title": entry.title,
            "body": entry.body,
            "tags": " ".join(entry.tags),
            "paths": " ".join(entry.paths),
        }
        score = 0.0
        weights = {"name": 4.0, "title": 4.0, "tags": 3.0, "paths": 3.0, "body": 1.0}
        for term in terms:
            for key, raw_text in raw_haystacks.items():
                tokens = set(_terms(raw_text))
                normalized = _normalize_for_phrase(raw_text)
                if term in tokens:
                    score += weights[key]
                elif key == "paths" and term in normalized:
                    score += weights[key] * 0.5
        normalized_query = _normalize_for_phrase(query)
        if len(normalized_query) >= 8:
            for key, raw_text in raw_haystacks.items():
                if normalized_query in _normalize_for_phrase(raw_text):
                    score += weights[key] * 1.5
        if score <= 0:
            return 0.0
        type_weight = {"user": 1.2, "feedback": 1.15, "project": 1.0, "reference": 0.9}.get(entry.memory_type, 1.0)
        score *= type_weight
        if entry.updated_at:
            score += 0.25
        return score


def _split_frontmatter(raw: str) -> tuple[dict[str, Any], str]:
    if not raw.startswith("---\n"):
        return {}, raw
    _, rest = raw.split("---\n", 1)
    if "\n---\n" not in rest:
        return {}, raw
    frontmatter, body = rest.split("\n---\n", 1)
    try:
        loaded = yaml.safe_load(frontmatter) or {}
    except yaml.YAMLError:
        return {}, raw
    return loaded if isinstance(loaded, dict) else {}, body


def _dump_frontmatter(metadata: dict[str, Any], body: str) -> str:
    rendered = yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True).strip()
    return f"---\n{rendered}\n---\n{body.strip()}\n"


def _as_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if isinstance(value, list | tuple):
        return tuple(str(item) for item in value if str(item).strip())
    return (str(value),)


def _title_from_name(name: str) -> str:
    return re.sub(r"[-_]+", " ", name).strip().title() or "Memory"


def _infer_tags(body: str) -> list[str]:
    tags = re.findall(r"#([A-Za-z0-9_.-]+)", body)
    keywords = []
    for word in ["pytest", "ruff", "deepseek", "api", "memory", "permission", "windows", "docker", "ssh"]:
        if re.search(rf"\b{re.escape(word)}\b", body, re.IGNORECASE):
            keywords.append(word)
    return sorted(dict.fromkeys([*tags, *keywords]))[:12]


def _infer_paths(body: str) -> list[str]:
    matches = re.findall(r"(?:(?:[A-Za-z]:)?[\\/]?[\w.-]+(?:[\\/][\w.-]+)+\.\w+|[\w.-]+/\S+)", body)
    return sorted(dict.fromkeys(matches))[:20]


def _terms(query: str) -> list[str]:
    return [term.casefold() for term in re.findall(r"[\w.-]{2,}", query)][:32]


def _normalize_for_phrase(text: str) -> str:
    return re.sub(r"\s+", " ", text.casefold().replace("\\", "/")).strip()
