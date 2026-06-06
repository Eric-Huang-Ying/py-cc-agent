from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ContextSection:
    priority: int
    order: int
    text: str


@dataclass
class ContextBudget:
    max_chars: int = 80_000
    max_tokens: int | None = 20_000
    used_chars: int = 0
    used_tokens: int = 0
    sections: list[ContextSection] = field(default_factory=list)
    _next_order: int = 0

    def add(self, text: str, *, priority: int = 100) -> None:
        if not text.strip():
            return
        self.sections.append(ContextSection(priority=priority, order=self._next_order, text=text))
        self._next_order += 1

    def render(self) -> str:
        self.used_chars = 0
        self.used_tokens = 0
        rendered: list[str] = []
        for section in sorted(self.sections, key=lambda item: (item.priority, item.order)):
            char_remaining = self.max_chars - self.used_chars
            token_remaining = self.max_tokens - self.used_tokens if self.max_tokens is not None else None
            remaining = char_remaining
            if token_remaining is not None:
                remaining = min(remaining, max(0, token_remaining * 4))
            if remaining <= 0:
                break
            content = section.text
            if len(content) > remaining:
                content = content[:remaining] + "\n\n[... context budget truncated ...]"
            rendered.append(f"<!-- priority={section.priority} -->\n{content}")
            self.used_chars += len(content)
            self.used_tokens += estimate_tokens(content)
        return "\n\n".join(rendered)


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    ascii_chars = sum(1 for char in text if ord(char) < 128)
    non_ascii_chars = len(text) - ascii_chars
    return max(1, ascii_chars // 4 + non_ascii_chars // 2)
