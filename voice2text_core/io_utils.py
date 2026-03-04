"""I/O and data normalization helpers."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Dict, Optional


def normalize_language(language: Optional[str]) -> Optional[str]:
    """Normalize user language option to model input, mapping auto aliases to None."""
    if language is None:
        return None

    text = language.strip()
    if not text:
        return None

    if text.lower() in {
        "auto",
        "chinese/english",
        "chinese-english",
        "zh/en",
        "zh-en",
        "chinese/english/japanese",
        "chinese-english-japanese",
        "zh/en/ja",
        "zh-en-ja",
    }:
        return None
    return text


def to_jsonable(value: Any) -> Any:
    """Convert dataclasses/pydantic-like objects to JSON-serializable structures."""
    if dataclasses.is_dataclass(value):
        return to_jsonable(dataclasses.asdict(value))
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, tuple):
        return [to_jsonable(v) for v in value]
    if isinstance(value, list):
        return [to_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {k: to_jsonable(v) for k, v in value.items()}
    return value


def read_json_dict(path: Path) -> Dict[str, Any]:
    """Load json file as dict, returning empty dict on missing/invalid shape."""
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        return data
    return {}


def write_json_dict(path: Path, data: Dict[str, Any]) -> None:
    """Write dict to json file (utf-8), creating parent dirs automatically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def append_output_line(output_file: Optional[Path], line: str) -> None:
    """Append one output line to file when output_file is configured."""
    if output_file is None:
        return
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("a", encoding="utf-8") as f:
        f.write(line + "\n")

