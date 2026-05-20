import json
from pathlib import Path
from typing import Any


def load_json(path: str | Path):
    """Load a UTF-8 JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path: str | Path):
    """Save an object as an indented UTF-8 JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def detect_samples(obj):
    """Return the sample list from common QA JSON formats."""
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for key in ("samples", "records", "items", "results", "entries"):
            if isinstance(obj.get(key), list):
                return obj[key]
    raise ValueError("Unknown JSON sample structure")


def read_qa_json(path: str | Path):
    """Read a QA JSON file and return header plus samples."""
    data = load_json(path)
    if isinstance(data, dict) and isinstance(data.get("samples"), list):
        return {k: v for k, v in data.items() if k != "samples"}, data["samples"]
    if isinstance(data, list):
        return {"source_input": str(path)}, data
    return {"source_input": str(path)}, [data]


def load_existing_items(path: str | Path):
    """Load existing JSON/JSONL output for resume."""
    path = Path(path)
    if not path.exists():
        return [], set()

    items = []
    seen = set()

    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                items.append(obj)
                qid = obj.get("id", obj.get("_idx"))
                if qid is not None:
                    seen.add(str(qid))
        return items, seen

    data = load_json(path)
    raw_items = detect_samples(data)
    for obj in raw_items:
        items.append(obj)
        qid = obj.get("id", obj.get("_idx"))
        if qid is not None:
            seen.add(str(qid))
    return items, seen


def write_jsonl_item(path: str | Path, obj: dict[str, Any]):
    """Append one object to a JSONL file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
