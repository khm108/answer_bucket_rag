from dataclasses import dataclass, field
from typing import Any


@dataclass
class QASample:
    id: str | None
    question: str
    answers: list[str]
    context: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "question": self.question,
            "context": self.context,
            "answers": self.answers,
            "meta": self.meta,
        }
