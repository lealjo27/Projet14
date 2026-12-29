from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

PROCESSED_DIR = Path("/home/jo/Documents/uv/Projet_14/data/processed")
MAX_TEXT_CHARS = 12000
MIN_PROMPT_CHARS = 25


def clean_text(val: Any) -> str:
    if val is None:
        return ""
    text = str(val).replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def looks_truncated_or_noisy(text: str) -> bool:
    low = text.lower().strip()
    if len(text) > MAX_TEXT_CHARS:
        return True
    if re.fullmatch(r"[\W_]+", text):
        return True
    if low.endswith("...") and len(text) < 80:
        return True
    return False


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def print_breakdown(title: str, rows: list[dict[str, Any]]) -> None:
    src_counts = Counter(str(r.get("source") or "unknown") for r in rows)
    lang_counts = Counter(str(r.get("lang") or "unknown") for r in rows)
    print(f"\n--- {title} (total retenu : {len(rows)}) ---")
    print("  Par corpus :", dict(src_counts))
    print("  Par langue :", dict(lang_counts))

    if any("label_type" in r for r in rows):
        lbl_counts = Counter(str(r.get("label_type") or "unspecified") for r in rows)
        print("  Par label_type :", dict(lbl_counts))