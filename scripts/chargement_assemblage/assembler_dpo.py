from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

import pandas as pd

from dataset_utils import (
    MIN_PROMPT_CHARS,
    PROCESSED_DIR,
    clean_text,
    looks_truncated_or_noisy,
    print_breakdown,
    save_jsonl,
)
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from scripts.chargement_assemblage.extraire_paires import DATA_DIR, extract_msg_v2

TARGET_DPO_TOTAL = 1500
TARGET_EN = 750
TARGET_FR = 750
SEED = 42

MIN_DPO_RESPONSE_CHARS = 40
MIN_DPO_LEN_DIFF_CHARS = 20

SFT_PATH = PROCESSED_DIR / "sft_assembled.jsonl"
FR_RAW_DIR = DATA_DIR / "frenchmedmcqa"
EN_RAW_DIR = DATA_DIR / "ultramedical-preference"
OUT_PATH = PROCESSED_DIR / "dpo_assembled.jsonl"


def _norm_key(text: Any) -> str:
    return re.sub(r"\s+", " ", clean_text(text)).lower()


def _load_json_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        return [v for v in raw.values() if isinstance(v, dict)]
    if isinstance(raw, list):
        return [x for x in raw if isinstance(x, dict)]
    return []


def _load_blocked_fr_questions(sft_path: Path, fr_dir: Path) -> set[str]:
    blocked: set[str] = set()

    # 1. Exclure les prompts FR déjà retenus dans le SFT
    if sft_path.exists():
        with sft_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("lang") == "fr":
                    first_line = str(rec.get("prompt", "")).split("\n", 1)[0]
                    k = _norm_key(first_line)
                    if k:
                        blocked.add(k)

    # 2. Exclure strictement dev.json et test.json (zéro fuite d'évaluation)
    for split_name in ("dev.json", "test.json"):
        for item in _load_json_records(fr_dir / split_name):
            k = _norm_key(item.get("question"))
            if k:
                blocked.add(k)

    return blocked


def _extract_fr_options(item: dict[str, Any]) -> dict[str, str]:
    answers = item.get("answers")
    if isinstance(answers, dict):
        opts = {
            str(k).strip().upper(): clean_text(v)
            for k, v in sorted(answers.items())
            if clean_text(v)
        }
        if opts:
            return opts

    opts = {}
    for letter in ("a", "b", "c", "d", "e"):
        val = clean_text(item.get(f"answer_{letter}"))
        if val:
            opts[letter.upper()] = val
    return opts


def build_dpo_fr(
    fr_dir: Path,
    sft_path: Path,
    target_size: int = TARGET_FR,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    train_path = fr_dir / "train.json"
    items = _load_json_records(train_path)
    if not items:
        print(f"[Info] FR DPO : {train_path} introuvable ou vide.")
        return []

    blocked = _load_blocked_fr_questions(sft_path, fr_dir)
    rng = random.Random(seed)
    candidates: list[dict[str, Any]] = []

    for i, item in enumerate(items):
        q_raw = clean_text(item.get("question"))
        q_key = _norm_key(q_raw)
        if not q_key or len(q_raw) < MIN_PROMPT_CHARS or q_key in blocked:
            continue
        if looks_truncated_or_noisy(q_raw):
            continue

        options = _extract_fr_options(item)
        correct_raw = item.get("correct_answers") or item.get("correct_answer") or item.get("answer") or ""
        correct_str = (
            " ".join(str(x) for x in correct_raw).upper()
            if isinstance(correct_raw, list)
            else str(correct_raw).upper()
        )

        correct_keys = [k for k in options if k in correct_str]
        wrong_keys = [k for k in options if k not in correct_keys]
        if len(options) < 2 or not correct_keys or not wrong_keys:
            continue

        chosen_k = correct_keys[0]
        rejected_k = rng.choice(wrong_keys)

        chosen_txt = f"Réponse correcte : {chosen_k}) {options[chosen_k]}"
        rejected_txt = f"Réponse correcte : {rejected_k}) {options[rejected_k]}"
        options_block = "\n".join(f"- {k}: {v}" for k, v in options.items())

        candidates.append({
            "source": "FrenchMedMCQA_DPO",
            "lang": "fr",
            "group_id": str(item.get("id") or f"fm_train_{i:05d}"),
            "prompt": f"{q_raw}\n{options_block}",
            "chosen": chosen_txt,
            "rejected": rejected_txt,
            "label_type": "constructed_verified",
        })

    print(f"[Info] FR DPO candidats libres (hors SFT/dev/test) : {len(candidates)}")
    rng.shuffle(candidates)
    return candidates[:target_size]


def _load_ultramedical_df(folder: Path, limit: int) -> pd.DataFrame | None:
    for fname in ("train.parquet", "0000.parquet", "validation.parquet"):
        p = folder / fname
        if p.exists():
            return pd.read_parquet(p).iloc[:limit]

    for fname in ("train.jsonl", "validation.jsonl"):
        p = folder / fname
        if p.exists():
            return pd.read_json(p, lines=True).iloc[:limit]

    return None


def build_dpo_en(
    folder: Path,
    target_size: int = TARGET_EN,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    if not folder.exists():
        print(f"[Info] EN DPO : dossier {folder} introuvable.")
        return []

    df = _load_ultramedical_df(folder, limit=target_size * 6)
    if df is None or df.empty:
        print(f"[Info] EN DPO : aucun fichier exploitable dans {folder}.")
        return []

    seen: set[tuple[str, str, str]] = set()
    candidates: list[dict[str, Any]] = []

    for idx, r in df.iterrows():
        prompt = clean_text(extract_msg_v2(r.get("prompt")) or r.get("prompt"))
        chosen = clean_text(extract_msg_v2(r.get("chosen")))
        rejected = clean_text(extract_msg_v2(r.get("rejected")))

        if len(prompt) < MIN_PROMPT_CHARS:
            continue
        if len(chosen) < MIN_DPO_RESPONSE_CHARS or len(rejected) < MIN_DPO_RESPONSE_CHARS:
            continue
        if (
            looks_truncated_or_noisy(prompt)
            or looks_truncated_or_noisy(chosen)
            or looks_truncated_or_noisy(rejected)
        ):
            continue
        if chosen.lower() == rejected.lower():
            continue
        if abs(len(chosen) - len(rejected)) < MIN_DPO_LEN_DIFF_CHARS and chosen[:120] == rejected[:120]:
            continue

        key = (_norm_key(prompt), _norm_key(chosen), _norm_key(rejected))
        if key in seen:
            continue
        seen.add(key)

        label_type = clean_text(r.get("label_type")) or "unspecified"
        q_score = (2.0 if "human" in label_type.lower() else 1.0) + min(len(chosen), 2000) / 1000.0

        candidates.append({
            "source": "UltraMedical-Preference",
            "lang": "en",
            "group_id": str(r.get("id") or f"um_{idx:05d}"),
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
            "label_type": label_type,
            "_quality_score": round(q_score, 3),
        })

    candidates.sort(key=lambda x: x["_quality_score"], reverse=True)
    rng = random.Random(seed)
    pool = candidates[: max(target_size * 2, target_size)]
    rng.shuffle(pool)
    return pool[:target_size]


def main() -> None:
    rng = random.Random(SEED)

    en_rows = build_dpo_en(EN_RAW_DIR, target_size=TARGET_EN, seed=SEED)
    fr_rows = build_dpo_fr(FR_RAW_DIR, SFT_PATH, target_size=TARGET_FR, seed=SEED)

    # Complément éventuel si l'une des deux langues a moins de 750 paires disponibles
    if len(en_rows) < TARGET_EN and len(fr_rows) > TARGET_FR:
        en_rows.extend(fr_rows[TARGET_FR : TARGET_FR + (TARGET_EN - len(en_rows))])
    if len(fr_rows) < TARGET_FR and len(en_rows) > TARGET_EN:
        fr_rows.extend(en_rows[TARGET_EN : TARGET_EN + (TARGET_FR - len(fr_rows))])

    merged = en_rows[:TARGET_EN] + fr_rows[:TARGET_FR]
    if len(merged) < TARGET_DPO_TOTAL:
        print(
            f"[Attention] Total DPO obtenu : {len(merged)}/{TARGET_DPO_TOTAL} "
            f"(EN={len(en_rows)}, FR={len(fr_rows)})."
        )

    rng.shuffle(merged)
    for idx, rec in enumerate(merged):
        rec["dpo_id"] = f"dpo_{idx:05d}"

    save_jsonl(OUT_PATH, merged)
    print(f"DPO bilingue sauvegardé -> {OUT_PATH}")
    print_breakdown("DPO", merged)


if __name__ == "__main__":
    main()