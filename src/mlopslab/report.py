"""Saves the numbers of a lab next to its script, so that a change in the results shows up in git."""

from __future__ import annotations

import json
from pathlib import Path


def save(folder: Path, results: dict) -> None:
    text = json.dumps(_rounded(results), indent=2, ensure_ascii=False)
    (folder / "results.json").write_text(text + "\n", encoding="utf-8")
    print(text)


def load(folder: Path) -> dict:
    return json.loads((folder / "results.json").read_text(encoding="utf-8"))


def save_rows(path: Path, parts: dict[str, list[dict]]) -> None:
    """Results of long calculations: a list of rows for every part, one row in a line."""
    blocks = [f'"{name}": [\n' + ",\n".join(json.dumps(row) for row in rows) + "\n]" for name, rows in parts.items()]
    path.write_text("{\n" + ",\n".join(blocks) + "\n}\n", encoding="utf-8")


def _rounded(value, digits: int = 4):
    if isinstance(value, dict):
        return {str(k): _rounded(v, digits) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_rounded(v, digits) for v in value]
    if isinstance(value, bool | str | int) or value is None:
        return value
    return round(float(value), digits)
