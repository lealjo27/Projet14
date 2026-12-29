from __future__ import annotations

import ast
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DATA_DIR = Path("/home/jo/Documents/uv/Projet_14/data")


_LITERAL_LIKE_RE = re.compile(r"^\s*(\{.*\}|\[.*\]|\".*\"|'.*')\s*$", flags=re.DOTALL)


def flexible_parse(val: Any, default: Any) -> Any:
    if isinstance(val, np.ndarray):
        val = val.tolist()
    if isinstance(val, (dict, list)):
        return val
    if not isinstance(val, str):
        return default

    s = val.strip()
    if not s:
        return default

    # 1. JSON standard d'abord (ne déclenche jamais de SyntaxWarning decimal)
    if s.startswith(("{", "[", '"')):
        try:
            return json.loads(s)
        except Exception:
            pass

    # 2. ast.literal_eval uniquement si la chaîne a la forme d'un littéral
    # et ne contient pas de nombre collé à des lettres (ex. 32He)
    if _LITERAL_LIKE_RE.match(s) and not re.search(r"\b\d+[A-Za-z_]+\b", s):
        try:
            return ast.literal_eval(s)
        except (SyntaxError, ValueError):
            pass

    return default


def extract_msg_v2(val: Any) -> str:
    if isinstance(val, np.ndarray):
        val = val.tolist()

    parsed = flexible_parse(val, val)
    if isinstance(parsed, np.ndarray):
        parsed = parsed.tolist()

    if isinstance(parsed, list):
        parts = []
        for item in parsed:
            if isinstance(item, np.ndarray):
                item = item.tolist()
            if isinstance(item, dict) and item.get("content"):
                parts.append(str(item["content"]).strip())
            elif isinstance(item, str) and item.strip():
                parts.append(item.strip())
        if parts:
            return "\n".join(parts)

    if isinstance(parsed, dict) and parsed.get("content"):
        return str(parsed["content"]).strip()

    if isinstance(val, str):
        m = re.search(
            r"['\"]content['\"]\s*:\s*['\"](.+?)['\"]\s*(?:,\s*['\"]role['\"]|\s*\})",
            val,
            flags=re.DOTALL,
        )
        if m:
            return m.group(1).strip()
        return val.strip()

    return ""

from pathlib import Path
import json

from pathlib import Path
import json


def _clean_str(val: object) -> str:
    if val is None:
        return ""
    return " ".join(str(val).split()).strip()


def extract_frenchmedmcqa(
    folder: Path,
    splits: tuple[str, ...] = ("train.json", "dev.json", "test.json"),
    limit: int | None = 2500,
    min_question_len: int = 15,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    seen_ids: set[str] = set()

    for split_name in splits:
        path = folder / split_name
        if not path.exists():
            continue

        data = json.loads(path.read_text(encoding="utf-8"))
        items = data.values() if isinstance(data, dict) else data

        for item in items:
            if not isinstance(item, dict):
                continue

            item_id = _clean_str(item.get("id"))
            if item_id and item_id in seen_ids:
                continue

            question = _clean_str(item.get("question"))
            answers = item.get("answers")
            correct_keys = item.get("correct_answers")

            if len(question) < min_question_len or not isinstance(answers, dict) or not answers:
                continue
            if not isinstance(correct_keys, list) or not correct_keys:
                continue

            # Tri des clés d'options (a, b, c, d, e...)
            sorted_keys = sorted(
                [str(k).strip().lower() for k in answers.keys() if _clean_str(answers.get(k))]
            )
            if not sorted_keys:
                continue

            options_lines = [f"- {k.upper()} : {_clean_str(answers[k])}" for k in sorted_keys]

            # Formatage de la réponse à partir de correct_answers (ex. ["c"])
            valid_correct = [str(k).strip().lower() for k in correct_keys if str(k).strip().lower() in answers]
            if not valid_correct:
                continue

            formatted_answers = [
                f"{k.upper()} ({_clean_str(answers[k])})" for k in valid_correct
            ]

            if item_id:
                seen_ids.add(item_id)

            rows.append({
                "source": "FrenchMedMCQA",
                "id": item_id,
                "split": split_name.removesuffix(".json"),
                "lang": "fr",
                "prompt": f"{question}\n" + "\n".join(options_lines),
                "response": "Réponse correcte : " + ", ".join(formatted_answers),
            })

            if limit is not None and len(rows) >= limit:
                return rows

    return rows

def load_judgment_tiers(qrels_path: Path | None) -> tuple[set[str], set[str]]:
    """Retourne (incorrect_ids, excellent_ids) normalisés sans '.txt'."""
    incorrect_ids: set[str] = set()
    excellent_ids: set[str] = set()

    if qrels_path is None or not qrels_path.exists():
        return incorrect_ids, excellent_ids

    with qrels_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            _, judgment, doc_name = parts[0], parts[1], parts[2]
            norm_id = doc_name.strip().removesuffix(".txt")
            judgment = judgment.strip()

            if judgment == "1-Incorrect":
                incorrect_ids.add(norm_id)
            elif judgment == "4-Excellent":
                excellent_ids.add(norm_id)

    return incorrect_ids, excellent_ids


def extract_medquad(
    folder: Path,
    qrels_path: Path | None = None,
    limit: int = 2000,
) -> list[dict[str, str]]:
    path = folder / "All-2479-Answers-retrieved-from-MedQuAD.csv"
    if not path.exists():
        return []

    incorrect_ids, excellent_ids = load_judgment_tiers(qrels_path)
    df = pd.read_csv(path)
    pattern = re.compile(r"Question:\s*(.+?)\s+Answer:\s*(.+)$", flags=re.DOTALL)

    excellent_rows: list[dict[str, str]] = []
    other_rows: list[dict[str, str]] = []

    for _, r in df.iterrows():
        raw_ans = str(r.get("Answer") or "").strip()
        aid = str(r.get("AnswerID") or "").strip()
        norm_aid = aid.removesuffix(".txt")

        if not raw_ans or norm_aid in incorrect_ids:
            continue

        m = pattern.search(raw_ans)
        if m:
            q = re.sub(r"\s*URL:\s*\S+.*$", "", m.group(1), flags=re.DOTALL).strip()
            a = m.group(2).strip()
        else:
            q, a = f"Question ({aid})", raw_ans

        if not (q and a):
            continue

        item = {
            "source": "MedQuAD",
            "answer_id": aid,
            "lang": "en",
            "prompt": q,
            "response": a,
        }

        if norm_aid in excellent_ids:
            excellent_rows.append(item)
        else:
            other_rows.append(item)

    return (excellent_rows + other_rows)[:limit]


def _clean_xml_text(val: str | None) -> str:
    if not val:
        return ""
    return re.sub(r"\s+", " ", val).strip()

def extract_mediqa(
    folder: Path,
    limit: int = 2000,
    min_score: float = 4.0,
    fallback_min_score: float = 3.0,
    min_answer_chars: int = 40,
) -> list[dict[str, Any]]:
    """Extrait en priorité les réponses MEDIQA les mieux notées avant d'appliquer `limit`."""
    if not folder.exists():
        return []

    xml_files = sorted(folder.glob("MEDIQA2019-Task3-QA-TrainingSet*.xml"))
    candidates: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for xml_path in xml_files:
        root = ET.parse(xml_path).getroot()
        for q_elem in root.findall(".//Question"):
            qid = q_elem.attrib.get("QID") or q_elem.attrib.get("id") or ""
            q_text = _clean_xml_text(q_elem.findtext("QuestionText"))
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

                # Ignore les réponses explicitement sous le seuil plancher
                if ref_score is not None and ref_score < fallback_min_score:
                    continue

                a_text = _clean_xml_text(ans_elem.findtext("AnswerText"))
                if len(q_text) < 15 or len(a_text) < min_answer_chars:
                    continue

                key = (q_text.lower(), a_text.lower())
                if key in seen:
                    continue
                seen.add(key)

                effective_score = ref_score if ref_score is not None else fallback_min_score
                tier = 1 if effective_score >= min_score else 0

                candidates.append({
                    "source": "MEDIQA_Task3",
                    "lang": "en",
                    "qid": qid,
                    "file": xml_path.name,
                    "ref_score": effective_score,
                    "prompt": q_text,
                    "response": a_text,
                    "_tier": tier,
                })

    # Priorise d'abord les scores >= min_score, puis le score numérique, puis une longueur équilibrée
    candidates.sort(
        key=lambda r: (
            r["_tier"],
            r["ref_score"],
            min(len(r["response"]), 1500),
        ),
        reverse=True,
    )

    selected = candidates[:limit]
    for r in selected:
        r.pop("_tier", None)
    return selected

def extract_ultramedical(folder: Path, limit: int = 1500) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    if not folder.exists():
        return rows
    for fname in ["train.parquet", "0000.parquet", "validation.parquet"]:
        path = folder / fname
        if not path.exists():
            continue
        df = pd.read_parquet(path).iloc[:limit]
        for _, r in df.iterrows():
            prompt = extract_msg_v2(r.get("prompt")) or str(r.get("prompt") or "").strip()
            chosen = extract_msg_v2(r.get("chosen"))
            rejected = extract_msg_v2(r.get("rejected"))
            if prompt and chosen and rejected:
                rows.append({
                    "source": "UltraMedical-Preference",
                    "lang": "en",
                    "prompt": prompt,
                    "chosen": chosen,
                    "rejected": rejected,
                })
        if rows:
            break
    return rows


def main() -> None:
    fr = extract_frenchmedmcqa(DATA_DIR / "frenchmedmcqa")
    mq = extract_medquad(DATA_DIR / "medquad")
    md = extract_mediqa(DATA_DIR / "mediqa")
    um = extract_ultramedical(DATA_DIR / "ultramedical-preference")

    for name, items in [
        ("FrenchMedMCQA", fr),
        ("MedQuAD", mq),
        ("MEDIQA Task3", md),
        ("UltraMedical", um),
    ]:
        print(f"=== {name} : {len(items)} extrait(s) ===")
        if items:
            preview = {k: (v[:160] + "..." if len(v) > 160 else v) for k, v in items[0].items()}
            print(" ", preview)


if __name__ == "__main__":
    main()