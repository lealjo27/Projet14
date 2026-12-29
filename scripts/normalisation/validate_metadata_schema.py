from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

ALLOWED_SPLITS = {"train", "val", "test", "eval_clinical"}
ALLOWED_LANGS = {"fr", "en"}
ALLOWED_CONFIDENCE = {"high", "medium", "low", "uncalibrated"}
ALLOWED_METHODS = {
    "human_review",
    "ner_rule",
    "llm_extracted",
    "heuristic_completeness_v1",
    "uncalibrated",
    "none",
}
ALLOWED_TRIAGE = {None, "urgence_maximale", "urgence_moderee", "soins_differes"}
VITAL_KEYS = (
    "hr_bpm",
    "bp_sys_mmhg",
    "bp_dia_mmhg",
    "spo2_pct",
    "temp_c",
    "rr_rpm",
)


def is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def is_non_empty_str(val: Any) -> bool:
    return isinstance(val, str) and bool(val.strip())


def validate_iso_timestamp(val: Any) -> bool:
    if not isinstance(val, str) or not val.strip():
        return False
    try:
        datetime.fromisoformat(val.replace("Z", "+00:00"))
        return True
    except ValueError:
        return False


def validate_record(
    rec: Any,
    kind: str,
    line_no: int,
    strict_empty_strings: bool = True,
) -> list[str]:
    errors: list[str] = []
    prefix = f"L{line_no}"

    if not isinstance(rec, dict):
        return [f"{prefix}: la ligne n'est pas un objet JSON"]

    # 1. Champs racine communs
    for field in ("id", "group_id", "split", "lang"):
        if field not in rec:
            errors.append(f"{prefix}: clé manquante '{field}'")
        elif not is_non_empty_str(rec[field]):
            errors.append(f"{prefix}: '{field}' doit être une chaîne non vide")

    if "split" in rec and rec["split"] not in ALLOWED_SPLITS:
        errors.append(f"{prefix}: split invalide {rec['split']!r} (attendu: {sorted(ALLOWED_SPLITS)})")

    if "lang" in rec and rec["lang"] not in ALLOWED_LANGS:
        errors.append(f"{prefix}: lang invalide {rec['lang']!r} (attendu: {sorted(ALLOWED_LANGS)})")

    # 2. Payload selon SFT / DPO
    if kind == "sft":
        msgs = rec.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            errors.append(f"{prefix}: SFT exige 'messages' (liste d'au moins 2 tours)")
        else:
            for i, m in enumerate(msgs):
                if not isinstance(m, dict):
                    errors.append(f"{prefix}: messages[{i}] doit être un objet")
                    continue
                if m.get("role") not in {"system", "user", "assistant"}:
                    errors.append(f"{prefix}: messages[{i}].role invalide {m.get('role')!r}")
                if not is_non_empty_str(m.get("content")):
                    errors.append(f"{prefix}: messages[{i}].content vide ou non-str")
    elif kind == "dpo":
        for field in ("prompt", "chosen", "rejected"):
            if field not in rec:
                errors.append(f"{prefix}: DPO exige '{field}'")
            elif not is_non_empty_str(rec[field]):
                errors.append(f"{prefix}: DPO '{field}' vide ou non-str")
        if (
            is_non_empty_str(rec.get("chosen"))
            and is_non_empty_str(rec.get("rejected"))
            and rec["chosen"].strip().lower() == rec["rejected"].strip().lower()
        ):
            errors.append(f"{prefix}: DPO 'chosen' et 'rejected' sont identiques")

    # 3. source
    src = rec.get("source")
    if not isinstance(src, dict):
        errors.append(f"{prefix}: 'source' doit être un objet")
    else:
        if not is_non_empty_str(src.get("dataset")):
            errors.append(f"{prefix}: source.dataset manquant ou vide")
        if "record_id" in src and src["record_id"] is not None and not isinstance(src["record_id"], str):
            errors.append(f"{prefix}: source.record_id doit être str ou null")
        if not is_non_empty_str(src.get("license")):
            errors.append(f"{prefix}: source.license manquant ou vide")
        elif strict_empty_strings and src["license"].strip().lower() in {"", "todo", "unknown", "none"}:
            errors.append(f"{prefix}: source.license suspecte ({src['license']!r})")

    # 4. clinical_metadata
    cm = rec.get("clinical_metadata")
    if not isinstance(cm, dict):
        errors.append(f"{prefix}: 'clinical_metadata' doit être un objet")
    else:
        for lst_field in ("symptoms", "history"):
            val = cm.get(lst_field)
            if not isinstance(val, list):
                errors.append(f"{prefix}: clinical_metadata.{lst_field} doit être une liste")
            elif any(not is_non_empty_str(x) for x in val):
                errors.append(f"{prefix}: clinical_metadata.{lst_field} contient un élément vide/non-str")

        vitals = cm.get("vitals")
        if not isinstance(vitals, dict):
            errors.append(f"{prefix}: clinical_metadata.vitals doit être un objet")
        else:
            for vk in VITAL_KEYS:
                if vk not in vitals:
                    errors.append(f"{prefix}: clinical_metadata.vitals.{vk} manquant")
                elif vitals[vk] is not None and not is_number(vitals[vk]):
                    errors.append(f"{prefix}: clinical_metadata.vitals.{vk} doit être number ou null")

        if "triage_level" in cm and cm["triage_level"] not in ALLOWED_TRIAGE:
            errors.append(f"{prefix}: clinical_metadata.triage_level invalide {cm['triage_level']!r}")

    # 5. confidence_level
    conf = rec.get("confidence_level")
    if not isinstance(conf, dict):
        errors.append(f"{prefix}: 'confidence_level' doit être un objet")
    else:
        if conf.get("overall") not in ALLOWED_CONFIDENCE:
            errors.append(f"{prefix}: confidence_level.overall invalide {conf.get('overall')!r}")
        if conf.get("method") not in ALLOWED_METHODS:
            errors.append(f"{prefix}: confidence_level.method invalide {conf.get('method')!r}")
        score = conf.get("score")
        if "score" in conf and score is not None:
            if not is_number(score) or not (0.0 <= float(score) <= 1.0):
                errors.append(f"{prefix}: confidence_level.score hors [0.0, 1.0] ({score!r})")

    # 6. audit
    audit = rec.get("audit")
    if not isinstance(audit, dict):
        errors.append(f"{prefix}: 'audit' doit être un objet")
    else:
        if not isinstance(audit.get("anonymized"), bool):
            errors.append(f"{prefix}: audit.anonymized doit être un booléen")
        if not is_non_empty_str(audit.get("pipeline_version")):
            errors.append(f"{prefix}: audit.pipeline_version manquant ou vide")
        if not validate_iso_timestamp(audit.get("timestamp")):
            errors.append(f"{prefix}: audit.timestamp invalide ({audit.get('timestamp')!r})")

    return errors


def validate_file(path: Path, kind: str, max_errors: int = 25) -> tuple[bool, dict[str, Any]]:
    total = 0
    invalid = 0
    errors: list[str] = []
    error_kinds: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    seen_ids: set[str] = set()
    dup_ids = 0

    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            total += 1
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                invalid += 1
                error_kinds["json_decode"] += 1
                if len(errors) < max_errors:
                    errors.append(f"L{line_no}: JSON invalide ({exc})")
                continue

            if isinstance(rec, dict):
                rid = rec.get("id")
                if isinstance(rid, str) and rid:
                    if rid in seen_ids:
                        dup_ids += 1
                    seen_ids.add(rid)
                lang_counts[str(rec.get("lang", "missing"))] += 1
                split_counts[str(rec.get("split", "missing"))] += 1

            rec_errors = validate_record(rec, kind=kind, line_no=line_no)
            if rec_errors:
                invalid += 1
                for err in rec_errors:
                    tag = err.split(":", 1)[1].strip().split(" ", 1)[0]
                    error_kinds[tag] += 1
                    if len(errors) < max_errors:
                        errors.append(err)

    ok = (total > 0) and (invalid == 0) and (dup_ids == 0)
    return ok, {
        "file": str(path),
        "kind": kind,
        "records": total,
        "invalid_records": invalid,
        "duplicate_ids": dup_ids,
        "by_lang": dict(lang_counts),
        "by_split": dict(split_counts),
        "top_errors": dict(error_kinds.most_common(10)),
        "sample_errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Valide le schéma de métadonnées JSONL SFT/DPO.")
    parser.add_argument("--sft", type=Path, required=True, help="Chemin du JSONL SFT")
    parser.add_argument("--dpo", type=Path, required=True, help="Chemin du JSONL DPO")
    parser.add_argument("--report", type=Path, default=None, help="Export JSON optionnel du rapport")
    args = parser.parse_args()

    results = []
    all_ok = True
    for path, kind in ((args.sft, "sft"), (args.dpo, "dpo")):
        if not path.exists():
            print(f"[ERREUR] Fichier introuvable : {path}", file=sys.stderr)
            all_ok = False
            continue
        ok, summary = validate_file(path, kind=kind)
        results.append(summary)
        all_ok = all_ok and ok
        status = "OK" if ok else "KO"
        print(
            f"[{status}] {kind.upper()} {path.name} — {summary['records']} lignes, "
            f"{summary['invalid_records']} invalides, {summary['duplicate_ids']} doublons d'id | "
            f"lang={summary['by_lang']} | splits={summary['by_split']}"
        )
        for err in summary["sample_errors"][:10]:
            print(f"   - {err}")

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())