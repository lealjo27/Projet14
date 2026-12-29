from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

LICENSES_BY_SOURCE = {
    "FrenchMedMCQA": "cc-by-4.0",
    "MedQuAD": "cc-by-4.0",
    "MEDIQA_Task3": "a_verifier",  # Mettre à jour dès confirmation de la licence
    "UltraMedical-Preference": "mit",
}


def _text(rec: dict, key: str) -> str:
    val = rec.get(key)
    if val is None:
        return ""
    return val if isinstance(val, str) else str(val)


def strip_prompt_echo(prompt: str, text: str) -> str:
    """Retire le prompt dupliqué en tête d'une réponse DPO (chosen / rejected)."""
    p = (prompt or "").strip()
    t = (text or "").strip()
    if not p or not t:
        return t

    if t.startswith(p):
        return t[len(p) :].lstrip(" \n\r\t:-")

    p_norm = re.sub(r"\s+", " ", p).strip()
    if p_norm and len(p_norm) >= 20:
        t_norm = re.sub(r"\s+", " ", t).strip()
        if t_norm.startswith(p_norm):
            lines = t.splitlines()
            acc = ""
            for idx, line in enumerate(lines):
                acc = f"{acc}\n{line}".strip() if acc else line.strip()
                if re.sub(r"\s+", " ", acc) == p_norm:
                    return "\n".join(lines[idx + 1 :]).lstrip(" \n\r\t:-")

    return t


def _normalize_messages(rec: dict) -> list[dict[str, str]]:
    raw_messages = rec.get("messages")
    if isinstance(raw_messages, list) and raw_messages:
        cleaned: list[dict[str, str]] = []
        for msg in raw_messages:
            if isinstance(msg, dict):
                role = str(msg.get("role") or "user")
                content = _text(msg, "content")
                cleaned.append({"role": role, "content": content})
        if cleaned:
            return cleaned

    return [
        {"role": "user", "content": _text(rec, "prompt")},
        {"role": "assistant", "content": _text(rec, "response")},
    ]


def build_confidence_level(record: dict, calibrated_score: float | None = None) -> dict:
    if isinstance(record.get("confidence_level"), dict):
        return record["confidence_level"]
    if calibrated_score is None:
        return {
            "overall": "uncalibrated",
            "method": "uncalibrated",
            "score": None,
        }
    return {
        "overall": "medium" if calibrated_score >= 0.7 else "low",
        "method": "heuristic_completeness_v1",
        "score": round(float(calibrated_score), 4),
    }


def build_record(rec: dict, kind: str, idx: int, pipeline_version: str, ts: str) -> dict:
    raw_source = rec.get("source")
    fallback_id = f"{kind}_{idx:05d}"

    if isinstance(raw_source, dict):
        dataset = str(raw_source.get("dataset") or "unknown")
        record_id = (
            raw_source.get("record_id")
            or rec.get("sft_id")
            or rec.get("dpo_id")
            or rec.get("id")
            or fallback_id
        )
        license_val = str(raw_source.get("license") or LICENSES_BY_SOURCE.get(dataset, "a_verifier"))
    else:
        dataset = str(raw_source or "unknown")
        record_id = str(rec.get("sft_id") or rec.get("dpo_id") or rec.get("id") or fallback_id)
        license_val = LICENSES_BY_SOURCE.get(dataset, "a_verifier")

    rec_id = str(rec.get("id") or rec.get("sft_id") or rec.get("dpo_id") or fallback_id)
    group_id = str(rec.get("group_id") or f"{dataset.lower()}_{hashlib.md5(rec_id.encode()).hexdigest()[:8]}")
    lang = str(rec.get("lang") or "fr").lower()
    split = str(rec.get("split") or "train")

    q_score = rec.get("_quality_score")
    norm_score = None
    if isinstance(q_score, (int, float)) and not isinstance(q_score, bool):
        norm_score = max(0.0, min(1.0, float(q_score) / 3.0))

    out: dict = {
        "id": rec_id,
        "group_id": group_id,
        "split": split,
        "lang": lang,
    }

    if kind == "sft":
        out["messages"] = _normalize_messages(rec)
    else:
        out["prompt"] = _text(rec, "prompt")
        out["chosen"] = _text(rec, "chosen")
        out["rejected"] = _text(rec, "rejected")

    out["source"] = {
        "dataset": dataset,
        "record_id": str(record_id),
        "license": license_val,
    }
    out["clinical_metadata"] = rec.get("clinical_metadata") or {
        "symptoms": [],
        "history": [],
        "vitals": {
            "hr_bpm": None,
            "bp_sys_mmhg": None,
            "bp_dia_mmhg": None,
            "spo2_pct": None,
            "temp_c": None,
            "rr_rpm": None,
        },
        "triage_level": None,
    }
    out["confidence_level"] = build_confidence_level(rec, norm_score)

    prev_audit = rec.get("audit") if isinstance(rec.get("audit"), dict) else {}
    out["audit"] = {
        "anonymized": bool(prev_audit.get("anonymized", True)),
        "pipeline_version": str(prev_audit.get("pipeline_version") or pipeline_version),
        "timestamp": str(prev_audit.get("timestamp") or ts),
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kind", choices=("sft", "dpo"), required=True)
    parser.add_argument("--pipeline-version", default="presidio_rgpd_fr_en")
    args = parser.parse_args()

    ts = datetime.now(timezone.utc).isoformat()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    skipped = 0
    stripped_chosen = 0
    stripped_rejected = 0

    with args.input.open("r", encoding="utf-8") as fin, args.output.open("w", encoding="utf-8") as fout:
        for idx, raw in enumerate(fin):
            line = raw.strip()
            if not line:
                continue
            rec = json.loads(line)
            norm = build_record(
                rec,
                kind=args.kind,
                idx=idx,
                pipeline_version=args.pipeline_version,
                ts=ts,
            )

            if args.kind == "dpo":
                orig_c = norm["chosen"].strip()
                orig_r = norm["rejected"].strip()
                norm["chosen"] = strip_prompt_echo(norm["prompt"], norm["chosen"])
                norm["rejected"] = strip_prompt_echo(norm["prompt"], norm["rejected"])
                if norm["chosen"].strip() != orig_c:
                    stripped_chosen += 1
                if norm["rejected"].strip() != orig_r:
                    stripped_rejected += 1
                if (
                    not norm["prompt"].strip()
                    or not norm["chosen"].strip()
                    or not norm["rejected"].strip()
                ):
                    skipped += 1
                    continue

            fout.write(json.dumps(norm, ensure_ascii=False) + "\n")
            count += 1

    extra = (
        f", ignorées={skipped}, echo_retiré_chosen={stripped_chosen}, echo_retiré_rejected={stripped_rejected}"
        if args.kind == "dpo"
        else ""
    )
    print(f"Normalisé {count} lignes ({args.kind}{extra}) -> {args.output}")


if __name__ == "__main__":
    main()