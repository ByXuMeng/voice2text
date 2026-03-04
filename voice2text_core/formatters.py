"""Output formatter helpers for json/text modes."""

from __future__ import annotations

import re
from typing import Any, List

from .io_utils import to_jsonable


def format_asr_text(results: Any) -> str:
    """Return plain transcript text only (one line per sample)."""
    rows = to_jsonable(results)
    if not isinstance(rows, list):
        return str(rows)

    texts: List[str] = []
    for row in rows:
        if isinstance(row, dict):
            text = str(row.get("text", "")).strip()
            if text:
                texts.append(text)
        elif row is not None:
            text = str(row).strip()
            if text:
                texts.append(text)
    return "\n".join(texts)


def _join_aligned_tokens(tokens: List[str]) -> str:
    """Join aligner tokens to sentence-like plain text."""
    text = " ".join(t for t in tokens if t)

    # Remove spaces before right-side punctuations.
    right_punctuations = (
        ",",
        ".",
        "!",
        "?",
        ";",
        ":",
        ")",
        "]",
        "}",
        '"',
        "'",
        "\u3002",
        "\uff0c",
        "\uff01",
        "\uff1f",
        "\uff1b",
        "\uff1a",
        "\uff09",
        "\u3011",
        "\u300b",
        "\u3001",
        "\u201d",
        "\u2019",
    )
    for ch in right_punctuations:
        text = text.replace(f" {ch}", ch)

    # Remove spaces after left-side punctuations.
    left_punctuations = (
        "(",
        "[",
        "{",
        "\uff08",
        "\u3010",
        "\u300a",
        "\u201c",
        "\u2018",
    )
    for ch in left_punctuations:
        text = text.replace(f"{ch} ", ch)

    # Remove spaces inserted between adjacent CJK characters.
    text = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", text)
    return text.strip()


def format_align_text(results: Any) -> str:
    """Return align results as plain text only."""
    rows = to_jsonable(results)
    if not isinstance(rows, list):
        return str(rows)

    merged: List[str] = []
    for row in rows:
        items: List[Any] = []
        if isinstance(row, dict):
            raw_items = row.get("items")
            if isinstance(raw_items, list):
                items = raw_items

        tokens: List[str] = []
        for it in items:
            if isinstance(it, dict):
                token = str(it.get("text", "")).strip()
                if token:
                    tokens.append(token)
        if tokens:
            merged.append(_join_aligned_tokens(tokens))
    return "\n".join(merged)
