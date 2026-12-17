"""Журнал родительской сессии и дочерних поручений."""

from dataclasses import dataclass, field


@dataclass
class Journal:
    events: list[dict] = field(default_factory=list)

    def add(self, **payload) -> None:
        self.events.append(payload)
