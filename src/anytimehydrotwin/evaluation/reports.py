from __future__ import annotations

from pathlib import Path

import json


def write_report(path: str | Path, title: str, body: dict) -> None:
    Path(path).write_text(json.dumps({"title": title, **body}, indent=2), encoding="utf-8")
