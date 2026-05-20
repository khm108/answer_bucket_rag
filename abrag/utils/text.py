import json
import re
from typing import Any


def normalize_text(s: str) -> str:
    """Normalize text for EM and contains scoring."""
    s = (s or "").lower().strip()
    s = re.sub(r"[\t\n\r]", " ", s)
    s = re.sub(r"[^a-z0-9가-힣\s]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def normalize_answer(text: str) -> str:
    """Normalize model-extracted candidate answers for bucket grouping."""
    if not text:
        return ""
    s = text.strip().lower()
    s = s.strip(" \t\n\r\"'.,;:()[]{}")
    s = re.sub(r"(\d),(\d)", r"\1\2", s)
    s = re.sub(r"\s+", " ", s)
    return s


def flatten_gold_answers(raw_answers: Any) -> list[str]:
    """Flatten answer formats including NQ-style dicts and JSON-string lists."""
    out = []
    if raw_answers is None:
        return out

    if isinstance(raw_answers, dict):
        raw_answers = raw_answers.get("text", []) or raw_answers.get("answer", []) or []

    if isinstance(raw_answers, list):
        values = raw_answers
    else:
        values = [raw_answers]

    for a in values:
        if a is None:
            continue
        s = str(a).strip()
        if not s:
            continue
        if s.startswith("[") and s.endswith("]"):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    out.extend(str(x).strip() for x in parsed if str(x).strip())
                    continue
            except Exception:
                pass
        out.append(s)

    return out


def build_ctx_text_from_result(res: dict[str, Any]) -> str:
    """Build context text from a search result dictionary."""
    title = res.get("title") or ""
    snippet = res.get("snippet") or res.get("text") or res.get("context") or ""
    if title and snippet:
        return f"{title}. {snippet}"
    return title or snippet
