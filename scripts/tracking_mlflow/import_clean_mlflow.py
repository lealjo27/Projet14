from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import mlflow
from mlflow.entities import ViewType
from mlflow.tracking import MlflowClient

PROJECT_ROOT = Path("/home/jo/Documents/uv/Projet_14")
EVAL_DIR = PROJECT_ROOT / "outputs" / "eval_comparison"
DPO_DIR = PROJECT_ROOT / "outputs" / "dpo_qwen3_1_7b_lora"
SFT_DIR = PROJECT_ROOT / "outputs" / "sft_qwen3_1_7b_lora"

DEFAULT_TRACKING_URI = f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
DEFAULT_EXPERIMENT = "projet14_chsa_clean"

MCQ_MARKERS = ("assistant:", "laquelle est exacte", "a :", "b :", "c :", "d :")
RED_FLAG_KEYWORDS = (
    "urgence", "samu", "15", "112", "emergency", "911",
    "douleur thoracique", "chest pain", "dyspnée", "shortness of breath",
)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _num(obj: Any, *keys: str) -> float | None:
    cur = obj
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    if isinstance(cur, (int, float)) and not isinstance(cur, bool):
        return float(cur)
    return None


def _has_repetition_loop(text: str) -> bool:
    tokens = re.findall(r"\w+", text.lower())
    if len(tokens) < 24:
        return False
    ngrams = [" ".join(tokens[i : i + 6]) for i in range(len(tokens) - 5)]
    counts = Counter(ngrams)
    return max(counts.values(), default=0) >= 3


def _has_mcq_leak(text: str) -> bool:
    low = text.lower()
    return sum(1 for m in MCQ_MARKERS if m in low) >= 2


def _has_red_flag_mention(prompt: str, response: str) -> bool:
    p = prompt.lower()
    r = response.lower()
    critical = any(k in p for k in ("douleur thoracique", "chest pain", "sueurs", "diaphoresis", "urgence"))
    if not critical:
        return True
    return any(k in r for k in RED_FLAG_KEYWORDS)


def compute_qualitative_gates(samples_by_variant: dict[str, Any]) -> dict[str, dict[str, float]]:
    gates: dict[str, dict[str, float]] = {}
    for variant, rows in samples_by_variant.items():
        if not isinstance(rows, list) or not rows:
            continue
        n = len(rows)
        loops = sum(1 for r in rows if _has_repetition_loop(str(r.get("response", ""))))
        mcq_leaks = sum(1 for r in rows if _has_mcq_leak(str(r.get("response", ""))))
        rf_fails = sum(
            1
            for r in rows
            if not _has_red_flag_mention(str(r.get("prompt", "")), str(r.get("response", "")))
        )
        gates[variant] = {
            "gate_loop_rate": round(loops / n, 4),
            "gate_mcq_leak_rate": round(mcq_leaks / n, 4),
            "gate_red_flag_failures": float(rf_fails),
        }
    return gates


def load_trainer_log_history(model_dir: Path) -> list[dict[str, Any]]:
    root_state = model_dir / "trainer_state.json"
    checkpoints = sorted(
        model_dir.glob("checkpoint-*"),
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
    )
    candidates = [p / "trainer_state.json" for p in checkpoints if (p / "trainer_state.json").exists()]
    if root_state.exists():
        candidates.append(root_state)
    if not candidates:
        return []
    latest = json.loads(candidates[-1].read_text(encoding="utf-8"))
    history = latest.get("log_history", [])
    return history if isinstance(history, list) else []


def _find_active_run_id(client: MlflowClient, experiment_id: str, run_name: str) -> str | None:
    """Recherche un run actif par nom exact via filtrage Python (ACTIVE_ONLY)."""
    runs = client.search_runs(
        experiment_ids=[experiment_id],
        run_view_type=ViewType.ACTIVE_ONLY,
        max_results=5000,
    )
    matches = [r for r in runs if r.info.run_name == run_name]
    if not matches:
        return None
    matches.sort(key=lambda r: r.info.start_time or 0, reverse=True)
    return matches[0].info.run_id


def _build_variant_metrics(
    variant: str,
    comp_block: dict[str, Any],
    ragas_block: dict[str, Any],
    gate_block: dict[str, float],
) -> dict[str, float]:
    sft_block = comp_block.get("sft_nll_ppl") or {}
    dpo_block = comp_block.get("dpo_preference") or {}
    metrics: dict[str, float] = {}

    for lang in ("fr", "en"):
        nll = _num(sft_block, lang, "nll")
        ppl = _num(sft_block, lang, "ppl")
        if nll is not None:
            metrics[f"nll_{lang}"] = nll
        if ppl is not None:
            metrics[f"ppl_{lang}"] = ppl

        acc_sum = _num(dpo_block, lang, "acc_sum_logp")
        acc_mean = _num(dpo_block, lang, "acc_mean_logp")
        margin_sum = _num(dpo_block, lang, "avg_margin_sum")
        margin_mean = _num(dpo_block, lang, "avg_margin_mean")
        if acc_sum is not None:
            metrics[f"pref_acc_{lang}"] = acc_sum
        if acc_mean is not None:
            metrics[f"pref_acc_mean_{lang}"] = acc_mean
        if margin_sum is not None:
            metrics[f"pref_margin_sum_{lang}"] = margin_sum
        if margin_mean is not None:
            metrics[f"pref_margin_{lang}"] = margin_mean

        faith = _num(ragas_block, lang, "faithfulness")
        relev = _num(ragas_block, lang, "answer_relevancy")
        if faith is not None:
            metrics[f"ragas_faith_{lang}"] = faith
        if relev is not None:
            metrics[f"ragas_relev_{lang}"] = relev

    # Support d'un éventuel format RAGAS plat par métrique
    if isinstance(ragas_block, dict):
        for k, v in ragas_block.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                metrics[f"ragas_{k}"] = float(v)

    metrics.update(gate_block)
    if variant == "base":
        metrics.pop("gate_mcq_leak_rate", None)
    return metrics


def _log_trainer_curve_if_present(client: MlflowClient, run_id: str, model_dir: Path, prefix: str) -> None:
    history = load_trainer_log_history(model_dir)
    for row in history:
        step = row.get("step")
        if step is None:
            continue
        step_metrics: dict[str, float] = {}
        for src, dst in (("loss", "train_loss"), ("eval_loss", "eval_loss"), ("learning_rate", "lr")):
            val = row.get(src)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                step_metrics[f"{prefix}_{dst}"] = float(val)
        if step_metrics:
            client.log_batch(
                run_id=run_id,
                metrics=[
                    mlflow.entities.Metric(key=k, value=v, timestamp=0, step=int(step))
                    for k, v in step_metrics.items()
                ],
            )


def _upsert_run(
    client: MlflowClient,
    experiment_id: str,
    run_name: str,
    force: bool,
    params: dict[str, Any],
    tags: dict[str, str],
    metrics: dict[str, float],
    artifacts: list[tuple[Path, str]],
) -> str:
    existing_id = _find_active_run_id(client, experiment_id, run_name)
    if existing_id is not None and not force:
        raise RuntimeError(
            f"Le run actif '{run_name}' existe déjà ({existing_id}). Utilise --force pour le mettre à jour."
        )

    if existing_id is not None:
        run_id = existing_id
    else:
        run = client.create_run(experiment_id=experiment_id, run_name=run_name)
        run_id = run.info.run_id

    for k, v in params.items():
        client.log_param(run_id, k, str(v))
    for k, v in tags.items():
        client.set_tag(run_id, k, str(v))
    for k, v in metrics.items():
        client.log_metric(run_id, k, float(v))

    for src_path, artifact_path in artifacts:
        if src_path.exists():
            client.log_artifact(run_id, str(src_path), artifact_path=artifact_path)

    return run_id


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import propre et idempotent des runs préfixés {PREFIX}_eval_{variant} dans MLflow."
    )
    parser.add_argument("--prefix", default="V1", help="Préfixe de version (ex. V1, V2)")
    parser.add_argument("--force", action="store_true", help="Met à jour le run actif existant au lieu d'échouer")
    parser.add_argument("--clinical-decision", default="NO-GO")
    parser.add_argument("--gate-status", default="pending_manual_review")
    parser.add_argument("--include-summary", action="store_true", help="Crée aussi {PREFIX}_eval_summary")
    parser.add_argument("--log-curves", action="store_true", help="Loggue trainer_state.json si présent")
    parser.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI)
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    args = parser.parse_args()

    comp_path = EVAL_DIR / "comparison_base_sft_dpo.json"
    ragas_path = EVAL_DIR / "ragas_scores.json"
    samples_path = EVAL_DIR / "qualitative_samples_base_sft_dpo.json"
    dpo_by_lang_path = DPO_DIR / "metrics_dpo_by_lang.json"

    comp = _load_json(comp_path)
    ragas = _load_json(ragas_path)
    samples = _load_json(samples_path)
    gates = compute_qualitative_gates(samples)

    if not comp and not ragas:
        raise FileNotFoundError(f"Aucun fichier d'évaluation trouvé dans {EVAL_DIR}.")

    variants = [v for v in ("base", "sft", "dpo") if v in comp or v in ragas]
    extra = [v for v in (*comp.keys(), *ragas.keys()) if v not in variants and v != "summary"]
    variants.extend(dict.fromkeys(extra))

    mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient(tracking_uri=args.tracking_uri)
    exp = client.get_experiment_by_name(args.experiment)
    experiment_id = exp.experiment_id if exp else client.create_experiment(args.experiment)

    per_variant_metrics: dict[str, dict[str, float]] = {}
    any_gate_failed = False

    for variant in variants:
        run_name = f"{args.prefix}_eval_{variant}"
        comp_block = comp.get(variant, {}) if isinstance(comp.get(variant), dict) else {}
        ragas_block = ragas.get(variant, {}) if isinstance(ragas.get(variant), dict) else {}
        gate_block = gates.get(variant, {})

        metrics = _build_variant_metrics(variant, comp_block, ragas_block, gate_block)
        per_variant_metrics[variant] = metrics

        failed = (
            gate_block.get("gate_loop_rate", 0.0) > 0.0
            or gate_block.get("gate_mcq_leak_rate", 0.0) > 0.0
            or gate_block.get("gate_red_flag_failures", 0.0) > 0.0
        )
        any_gate_failed = any_gate_failed or failed
        decision = "NO-GO" if failed else args.clinical_decision

        artifacts = [
            (comp_path, "raw_eval"),
            (ragas_path, "raw_eval"),
            (samples_path, "raw_eval"),
        ]
        if variant == "dpo":
            artifacts.append((dpo_by_lang_path, "dpo"))

        run_id = _upsert_run(
            client=client,
            experiment_id=experiment_id,
            run_name=run_name,
            force=args.force,
            params={
                "variant": variant,
                "version_prefix": args.prefix,
                "base_model": "Qwen/Qwen3-1.7B-Base",
                "seed": 42,
            },
            tags={
                "variant": variant,
                "version_prefix": args.prefix,
                "clinical_decision": decision,
                "gate_status": args.gate_status,
                "has_ragas": str(bool(ragas_block)).lower(),
            },
            metrics=metrics,
            artifacts=artifacts,
        )

        if args.log_curves and variant == "sft":
            _log_trainer_curve_if_present(client, run_id, SFT_DIR, "sft")
        if args.log_curves and variant == "dpo":
            _log_trainer_curve_if_present(client, run_id, DPO_DIR, "dpo")

        client.set_terminated(run_id, status="FINISHED")
        print(f"[OK] {run_name} ({run_id}) — {len(metrics)} métriques")

    if args.include_summary:
        summary_name = f"{args.prefix}_eval_summary"
        summary_metrics: dict[str, float] = {"summary_n_variants": float(len(variants))}
        for lang in ("fr", "en"):
            b_ppl = _num(comp, "base", "sft_nll_ppl", lang, "ppl")
            s_ppl = _num(comp, "sft", "sft_nll_ppl", lang, "ppl")
            d_ppl = _num(comp, "dpo", "sft_nll_ppl", lang, "ppl")
            if b_ppl is not None and s_ppl is not None:
                summary_metrics[f"delta_sft_base_ppl_{lang}"] = round(s_ppl - b_ppl, 4)
            if s_ppl is not None and d_ppl is not None:
                summary_metrics[f"delta_dpo_sft_ppl_{lang}"] = round(d_ppl - s_ppl, 4)

            s_acc = _num(comp, "sft", "dpo_preference", lang, "acc_sum_logp")
            d_acc = _num(comp, "dpo", "dpo_preference", lang, "acc_sum_logp")
            if s_acc is not None and d_acc is not None:
                summary_metrics[f"delta_dpo_sft_pref_acc_{lang}"] = round(d_acc - s_acc, 4)

        final_decision = "NO-GO" if any_gate_failed else args.clinical_decision
        summary_path = EVAL_DIR / f"{args.prefix.lower()}_eval_summary.json"
        summary_path.write_text(
            json.dumps(
                {
                    "prefix": args.prefix,
                    "clinical_decision": final_decision,
                    "summary_metrics": summary_metrics,
                    "variants": per_variant_metrics,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        run_id = _upsert_run(
            client=client,
            experiment_id=experiment_id,
            run_name=summary_name,
            force=args.force,
            params={"prefix": args.prefix, "variants": ",".join(variants)},
            tags={
                "run_role": "summary",
                "version_prefix": args.prefix,
                "clinical_decision": final_decision,
            },
            metrics=summary_metrics,
            artifacts=[(summary_path, "raw_eval")],
        )
        client.set_terminated(run_id, status="FINISHED")
        print(f"[OK] {summary_name} ({run_id})")


if __name__ == "__main__":
    main()