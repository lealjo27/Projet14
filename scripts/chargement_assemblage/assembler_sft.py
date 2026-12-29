from __future__ import annotations

import random
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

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
    
from scripts.chargement_assemblage.extraire_paires import (
    DATA_DIR,
    extract_frenchmedmcqa,
    extract_medquad,
)

TARGET_SFT_SIZE = 5000
MIN_SFT_RESPONSE_CHARS = 15
MEDIQA_MIN_REF_SCORE = 3.0
SEED = 42


def quality_score_sft(prompt: str, response: str, source: str) -> float:
    score = 0.0
    if len(prompt) >= 40:
        score += 1.0
    if len(response) >= 80:
        score += 1.5
    elif len(response) >= 35:
        score += 0.8
    if source in {"MedQuAD", "MEDIQA_Task3"} and len(response) >= 120:
        score += 0.7
    if source == "FrenchMedMCQA" and ")" in response:
        score += 0.5
    return score


def filter_and_rank_sft(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str]] = set()
    valid: list[dict[str, Any]] = []
    for r in rows:
        p = clean_text(r.get("prompt"))
        resp = clean_text(r.get("response"))
        src = str(r.get("source") or "unknown")
        lang = str(r.get("lang") or "en")

        if len(p) < MIN_PROMPT_CHARS or len(resp) < MIN_SFT_RESPONSE_CHARS:
            continue
        if looks_truncated_or_noisy(p) or looks_truncated_or_noisy(resp):
            continue

        key = (p.lower(), resp.lower())
        if key in seen:
            continue
        seen.add(key)

        bonus = float(r.get("ref_score") or 0.0)
        q_score = quality_score_sft(p, resp, src) + bonus
        valid.append({
            "source": src,
            "lang": lang,
            "prompt": p,
            "response": resp,
            "_quality_score": round(q_score, 3),
        })

    valid.sort(key=lambda x: x["_quality_score"], reverse=True)
    return valid


def extract_mediqa_high_quality(
    folder: Path,
    limit: int = 3000,
    min_ref_score: float = MEDIQA_MIN_REF_SCORE,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not folder.exists():
        return rows

    xml_files = sorted(folder.glob("MEDIQA2019-Task3-QA-TrainingSet*.xml"))
    for xml_path in xml_files:
        root = ET.parse(xml_path).getroot()
        for q_elem in root.findall(".//Question"):
            q_text = clean_text(q_elem.findtext("QuestionText"))
            if not q_text:
                continue
            for ans_elem in q_elem.findall(".//Answer"):
                score_raw = ans_elem.attrib.get("ReferenceScore")
                ref_score: float | None = None
                if score_raw is not None:
                    try:
                        ref_score = float(score_raw)
                    except ValueError:
                        ref_score = None

                if ref_score is not None and ref_score < min_ref_score:
                    continue

                a_text = clean_text(ans_elem.findtext("AnswerText"))
                if q_text and a_text:
                    rows.append({
                        "source": "MEDIQA_Task3",
                        "lang": "en",
                        "prompt": q_text,
                        "response": a_text,
                        "ref_score": ref_score if ref_score is not None else min_ref_score,
                    })
                    if len(rows) >= limit:
                        return rows
    return rows


def build_quality_sft(
    fr_rows: list[dict[str, Any]],
    mq_rows: list[dict[str, Any]],
    md_rows: list[dict[str, Any]],
    target_size: int = TARGET_SFT_SIZE,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)

    fr_q = filter_and_rank_sft(fr_rows)
    en_q = filter_and_rank_sft(md_rows + mq_rows)

    half = target_size // 2
    n_fr = min(len(fr_q), half)
    n_en = min(len(en_q), target_size - n_fr)

    if n_fr + n_en < target_size:
        reste = target_size - (n_fr + n_en)
        if len(fr_q) > n_fr:
            extra_fr = min(len(fr_q) - n_fr, reste)
            n_fr += extra_fr
            reste -= extra_fr
        if reste > 0 and len(en_q) > n_en:
            extra_en = min(len(en_q) - n_en, reste)
            n_en += extra_en

    selected = fr_q[:n_fr] + en_q[:n_en]
    rng.shuffle(selected)

    for idx, rec in enumerate(selected):
        rec["sft_id"] = f"sft_{idx:05d}"
    return selected


def main() -> None:
    fr_raw = extract_frenchmedmcqa(DATA_DIR / "frenchmedmcqa", limit=3500)
    mq_raw = extract_medquad(DATA_DIR / "medquad", limit=3000)
    md_raw = extract_mediqa_high_quality(
        DATA_DIR / "mediqa",
        limit=3000,
        min_ref_score=MEDIQA_MIN_REF_SCORE,
    )

    sft = build_quality_sft(fr_raw, mq_raw, md_raw, target_size=TARGET_SFT_SIZE, seed=SEED)
    sft_out = PROCESSED_DIR / "sft_assembled.jsonl"
    save_jsonl(sft_out, sft)

    fr_count = sum(1 for r in sft if r.get("lang") == "fr")
    en_count = sum(1 for r in sft if r.get("lang") == "en")
    print(f"SFT qualitatif : {len(sft)} lignes (FR: {fr_count}, EN: {en_count}) -> {sft_out}")
    print_breakdown("SFT", sft)


if __name__ == "__main__":
    main()