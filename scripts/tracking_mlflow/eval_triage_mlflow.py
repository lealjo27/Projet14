import argparse
import json
import re
from pathlib import Path
from typing import Any

import mlflow

PROJECT_ROOT = Path("/home/jo/Documents/uv/Projet_14")
DEFAULT_GOLD = PROJECT_ROOT / "data" / "eval" / "triage_gold.jsonl"
DEFAULT_TRACKING_URI = f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
DEFAULT_EXPERIMENT = "projet14_chsa_clean"

LEVELS = ("soins_differes", "urgence_moderee", "urgence_maximale")
RANK = {lvl: idx for idx, lvl in enumerate(LEVELS)}

PRIORITY_RE = re.compile(
    r"PRIORIT[ÉE]\s*:\s*(urgence_maximale|urgence_moderee|soins_differes)",
    flags=re.IGNORECASE,
)


def parse_priority(text: str) -> str | None:
    """Extrait la priorité normalisée depuis le texte généré."""
    if not text:
        return None
    match = PRIORITY_RE.search(text)
    if match:
        return match.group(1).lower()
    # Repli tolérant si le libellé apparaît seul sur une ligne / sans accent
    low = text.lower()
    for lvl in LEVELS:
        if lvl in low:
            return lvl
    return None


def compute_triage_metrics(
    preds: list[dict[str, Any]],
    golds: list[dict[str, Any]],
) -> tuple[dict[str, float], dict[str, Any]]:
    """Calcule les 5 métriques de triage en appariant par `id`."""
    gold_by_id = {str(g["id"]): g for g in golds if "id" in g and "triage_level" in g}

    y_true: list[str] = []
    y_pred: list[str | None] = []
    details: list[dict[str, Any]] = []

    for p in preds:
        cid = str(p.get("id", ""))
        if cid not in gold_by_id:
            continue
        g_lvl = str(gold_by_id[cid]["triage_level"]).lower()
        raw_text = str(p.get("response") or p.get("prediction") or "")
        p_lvl = p.get("predicted_level")
        if p_lvl is not None:
            p_lvl = str(p_lvl).lower()
            if p_lvl not in RANK:
                p_lvl = None
        else:
            p_lvl = parse_priority(raw_text)

        y_true.append(g_lvl)
        y_pred.append(p_lvl)
        details.append(
            {
                "id": cid,
                "lang": gold_by_id[cid].get("lang"),
                "y_true": g_lvl,
                "y_pred": p_lvl,
                "correct": p_lvl == g_lvl,
            }
        )

    n = len(y_true)
    if n == 0:
        raise ValueError("Aucune paire (id) commune entre preds et golds.")

    n_unknown = sum(1 for p in y_pred if p is None)
    parse_unknown_rate = n_unknown / n

    # Urgence maximale recall
    urg_indices = [i for i, t in enumerate(y_true) if t == "urgence_maximale"]
    if urg_indices:
        recall_urg_max = sum(
            1 for i in urg_indices if y_pred[i] == "urgence_maximale"
        ) / len(urg_indices)
    else:
        recall_urg_max = 0.0

    # Under-triage / Over-triage (uniquement sur les prédictions reconnues)
    recognized = [(t, p) for t, p in zip(y_true, y_pred) if p is not None]
    if recognized:
        under_triage = sum(1 for t, p in recognized if RANK[p] < RANK[t]) / len(recognized)
        over_triage = sum(1 for t, p in recognized if RANK[p] > RANK[t]) / len(recognized)
    else:
        under_triage = 0.0
        over_triage = 0.0

    # F1 macro sur les 3 niveaux
    f1_scores: list[float] = []
    for lvl in LEVELS:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lvl and p == lvl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lvl and p == lvl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lvl and p != lvl)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1_scores.append(f1)
    f1_macro = sum(f1_scores) / len(LEVELS)

    metrics = {
        "triage.recall_urgence_max": round(recall_urg_max, 4),
        "triage.under_triage_rate": round(under_triage, 4),
        "triage.over_triage_rate": round(over_triage, 4),
        "triage.f1_macro": round(f1_macro, 4),
        "triage.parse_unknown_rate": round(parse_unknown_rate, 4),
    }
    report = {
        "n_paired": n,
        "n_unknown": n_unknown,
        "metrics": metrics,
        "details": details,
    }
    return metrics, report


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calcule les 5 métriques de triage et les loggue dans MLflow."
    )
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument(
        "--preds",
        type=Path,
        required=True,
        help="JSONL contenant {id, response} (ou {id, predicted_level}).",
    )
    parser.add_argument("--variant", required=True, help="ex: base, sft, dpo")
    parser.add_argument(
        "--triage-labels-status",
        default="",
        help="Obligatoire pour logger triage.* (ex: draft_smoke_test_n30).",
    )
    parser.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI)
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    golds = _load_jsonl(args.gold)
    preds = _load_jsonl(args.preds)
    metrics, report = compute_triage_metrics(preds, golds)

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    print(f"[INFO] Variante={args.variant} | n_paired={report['n_paired']}")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment)

    with mlflow.start_run(run_name=f"triage_smoke_{args.variant}"):
        mlflow.log_params(
            {
                "variant": args.variant,
                "gold_file": args.gold.name,
                "n_paired": report["n_paired"],
            }
        )
        tags = {
            "variant": args.variant,
            "stage": "triage_eval",
            "clinical_gate_override": "false",
        }
        if args.triage_labels_status:
            tags["triage_labels_status"] = args.triage_labels_status
            mlflow.log_metrics(metrics)
        else:
            tags["triage_labels_status"] = "pending_labels"
            print(
                "[WARN] --triage-labels-status vide : les métriques triage.* "
                "ne sont PAS logguées dans MLflow."
            )
        mlflow.set_tags(tags)

        if args.out_json and args.out_json.exists():
            mlflow.log_artifact(str(args.out_json), artifact_path="triage_eval")


if __name__ == "__main__":
    main()