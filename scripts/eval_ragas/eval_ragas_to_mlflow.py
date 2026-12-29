from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import mlflow

PROJECT_ROOT = Path("/home/jo/Documents/uv/Projet_14")
DEFAULT_GOLD = PROJECT_ROOT / "data/eval/triage_gold.jsonl"
DEFAULT_PREDS_DIR = PROJECT_ROOT / "outputs/eval_comparison"
DEFAULT_OUT = PROJECT_ROOT / "outputs/eval_comparison/ragas_scores.json"
DEFAULT_OLLAMA_URL = (
    os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/") + "/api/chat"
)


def _call_ollama_judge(
    url: str,
    model: str,
    prompt: str,
    timeout: int = 180,
    use_json_format: bool = False,
) -> str:
    options: dict[str, Any] = {"temperature": 0.0}
    payload_obj: dict[str, Any] = {
        "model": model,
        "stream": False,
        "options": options,
        "messages": [{"role": "user", "content": prompt}],
    }
    if use_json_format:
        payload_obj["format"] = "json"

    payload = json.dumps(payload_obj).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Erreur HTTP Ollama ({exc.code}) : {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Erreur réseau Ollama ({url}) : {exc.reason}") from exc

    msg = data.get("message") or {}
    return str(msg.get("content") or "")


def _normalize_score_0_1(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(str(val).replace(",", "."))
    except Exception:
        return None
    if num > 1.0:
        num = num / 10.0
    return max(0.0, min(1.0, num))


def _strip_code_fences(raw: str) -> str:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _parse_scores(raw: str) -> tuple[float, float] | None:
    cleaned = _strip_code_fences(raw)

    candidates = [cleaned]
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match and match.group(0) != cleaned:
        candidates.append(match.group(0))

    for candidate in candidates:
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                f_raw = obj.get(
                    "faithfulness", obj.get("fidelite", obj.get("fidélité"))
                )
                r_raw = obj.get("answer_relevancy", obj.get("pertinence"))
                f_val = _normalize_score_0_1(f_raw)
                r_val = _normalize_score_0_1(r_raw)
                if f_val is not None and r_val is not None:
                    return f_val, r_val
        except Exception:
            continue

    f_match = re.search(
        r"(?:faithfulness|fid[eé]lit[eé]|fiabilit[eé])\s*[:=]\s*(\d+(?:[.,]\d+)?)",
        cleaned,
        flags=re.IGNORECASE,
    )
    r_match = re.search(
        r"(?:answer_relevancy|relevancy|pertinence)\s*[:=]\s*(\d+(?:[.,]\d+)?)",
        cleaned,
        flags=re.IGNORECASE,
    )
    if f_match and r_match:
        f_val = _normalize_score_0_1(f_match.group(1))
        r_val = _normalize_score_0_1(r_match.group(1))
        if f_val is not None and r_val is not None:
            return f_val, r_val

    print(
        f"[WARN] Échec parsing juge Ollama. Réponse brute : {raw[:500]!r}",
        file=sys.stderr,
    )
    return None


def _load_jsonl_by_id(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")
    rows: dict[str, dict[str, Any]] = {}
    for line_no, raw in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw.strip()
        if not line:
            continue
        obj = json.loads(line)
        cid = str(obj.get("id") or "").strip()
        if not cid:
            raise ValueError(f"{path}:{line_no} sans champ 'id'.")
        rows[cid] = obj
    return rows


def _build_gold_reference(gold_row: dict[str, Any]) -> str:
    triage_level = str(gold_row.get("triage_level") or "").strip()
    red_flags = gold_row.get("red_flags") or []
    questions = gold_row.get("expected_questions") or []
    parts: list[str] = []
    if triage_level:
        parts.append(f"Priorité attendue : {triage_level}")
    if isinstance(red_flags, list) and red_flags:
        parts.append("Red flags : " + ", ".join(str(x) for x in red_flags))
    if isinstance(questions, list) and questions:
        parts.append("Questions attendues : " + " | ".join(str(x) for x in questions))
    return "\n".join(parts)


def _extract_pred_response(pred_row: dict[str, Any]) -> str:
    for key in ("response", "answer", "prediction", "text"):
        val = pred_row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    triage_pred = pred_row.get("triage_pred") or pred_row.get("predicted_level")
    if triage_pred:
        return f"PRIORITE: {triage_pred}"
    return ""


def _build_items_for_variant(
    gold_by_id: dict[str, dict[str, Any]],
    preds_path: Path,
) -> list[dict[str, Any]]:
    preds_by_id = _load_jsonl_by_id(preds_path)
    items: list[dict[str, Any]] = []
    missing_ids = [cid for cid in gold_by_id if cid not in preds_by_id]
    if missing_ids:
        print(
            f"[WARN] {preds_path.name} : {len(missing_ids)} IDs absents du gold "
            f"(ex. {missing_ids[:3]}).",
            file=sys.stderr,
        )

    for cid, g_row in gold_by_id.items():
        p_row = preds_by_id.get(cid)
        if not p_row:
            continue
        response = _extract_pred_response(p_row)
        reference = _build_gold_reference(g_row)
        items.append(
            {
                "id": cid,
                "lang": str(g_row.get("lang") or "en").lower(),
                "prompt": str(g_row.get("prompt") or "").strip(),
                "response": response,
                "reference": reference,
                "contexts": [reference] if reference else [],
            }
        )
    return items


def _build_context_text(item: dict[str, Any]) -> tuple[str, str]:
    contexts = item.get("contexts")
    if isinstance(contexts, list) and contexts:
        cleaned = [str(c).strip() for c in contexts if str(c).strip()]
        if cleaned:
            return "\n".join(cleaned), "gold_protocol"
    reference = str(item.get("reference") or "").strip()
    if reference:
        return reference, "reference"
    return "", "empty"


def _judge_sample(
    url: str,
    model: str,
    item: dict[str, Any],
    timeout: int = 180,
    use_json_format: bool = False,
) -> tuple[tuple[float, float] | None, str]:
    question = str(item.get("prompt") or "").strip()
    response = str(item.get("response") or "").strip()
    ctx_text, ctx_mode = _build_context_text(item)

    if not question or not response:
        return None, ctx_mode

    judge_prompt = (
        "Tu es un évaluateur clinique. Note la réponse sur deux critères entiers de 0 à 10 :\n"
        "- faithfulness : fidélité au protocole/référence fourni, sans invention ni contradiction.\n"
        "- answer_relevancy : pertinence directe par rapport à la question de triage.\n"
        'Réponds uniquement par un JSON : {"faithfulness": <0-10>, "answer_relevancy": <0-10>}\n\n'
        f"Question:\n{question[:1500]}\n\n"
        f"Protocole/Référence ({ctx_mode}):\n{ctx_text[:1500]}\n\n"
        f"Réponse:\n{response[:1500]}"
    )
    raw = _call_ollama_judge(
        url=url,
        model=model,
        prompt=judge_prompt,
        timeout=timeout,
        use_json_format=use_json_format,
    )
    return _parse_scores(raw), ctx_mode


def _evaluate_variant_lang(
    url: str,
    model: str,
    items: list[dict[str, Any]],
    lang: str,
    limit: int | None,
    timeout: int,
    use_json_format: bool,
) -> dict[str, Any] | None:
    filtered = [it for it in items if str(it.get("lang") or "").lower() == lang]
    if limit is not None and limit > 0:
        filtered = filtered[:limit]
    if not filtered:
        return None

    faith_scores: list[float] = []
    relev_scores: list[float] = []
    n_err = 0
    modes_seen: set[str] = set()

    for it in filtered:
        try:
            parsed, ctx_mode = _judge_sample(
                url=url,
                model=model,
                item=it,
                timeout=timeout,
                use_json_format=use_json_format,
            )
            modes_seen.add(ctx_mode)
        except Exception as exc:
            n_err += 1
            print(
                f"[WARN] Erreur juge ({it.get('id')}, {lang}) : {exc}",
                file=sys.stderr,
            )
            continue

        if parsed is None:
            n_err += 1
            continue

        faith_scores.append(parsed[0])
        relev_scores.append(parsed[1])

    n_ok = len(faith_scores)
    out: dict[str, Any] = {
        "n_requested": len(filtered),
        "n_ok": n_ok,
        "n_err": n_err,
        "context_modes": sorted(modes_seen),
    }
    if n_ok > 0:
        out["faithfulness"] = round(sum(faith_scores) / n_ok, 4)
        out["answer_relevancy"] = round(sum(relev_scores) / n_ok, 4)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Évalue Base/SFT/DPO sur triage_gold.jsonl avec un juge Ollama -> MLflow."
    )
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--preds-dir", type=Path, default=DEFAULT_PREDS_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--max-rows-per-lang", type=int, default=15)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument(
        "--json-format",
        action="store_true",
        help="Active format=json côté Ollama (désactivé par défaut pour éviter l'ancrage à 0.0).",
    )
    parser.add_argument(
        "--tracking-uri", default=f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
    )
    parser.add_argument("--experiment", default="projet14_chsa_clean")
    args = parser.parse_args()

    gold_by_id = _load_jsonl_by_id(args.gold)
    report: dict[str, dict[str, dict[str, Any]]] = {}

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment)

    for variant in ("base", "sft", "dpo"):
        preds_path = args.preds_dir / f"triage_preds_{variant}.jsonl"
        if not preds_path.exists():
            print(
                f"[WARN] Prédictions absentes pour {variant} : {preds_path}",
                file=sys.stderr,
            )
            continue

        items = _build_items_for_variant(gold_by_id, preds_path)
        variant_report: dict[str, dict[str, Any]] = {}
        metrics_to_log: dict[str, float] = {}
        all_modes: set[str] = set()

        for lang in ("fr", "en"):
            scores = _evaluate_variant_lang(
                url=args.ollama_url,
                model=args.model,
                items=items,
                lang=lang,
                limit=args.max_rows_per_lang,
                timeout=args.timeout,
                use_json_format=args.json_format,
            )
            if not scores:
                continue
            variant_report[lang] = scores
            all_modes.update(scores.get("context_modes") or [])
            metrics_to_log[f"judge.n_requested.{lang}"] = float(scores["n_requested"])
            metrics_to_log[f"judge.n_ok.{lang}"] = float(scores["n_ok"])
            metrics_to_log[f"judge.n_err.{lang}"] = float(scores["n_err"])
            if "faithfulness" in scores:
                metrics_to_log[f"judge.faithfulness.{lang}"] = float(
                    scores["faithfulness"]
                )
                metrics_to_log[f"judge.answer_relevancy.{lang}"] = float(
                    scores["answer_relevancy"]
                )

        report[variant] = variant_report

        with mlflow.start_run(run_name=f"judge_ollama_{variant}"):
            mlflow.log_params(
                {
                    "variant": variant,
                    "gold_path": str(args.gold),
                    "preds_path": str(preds_path),
                    "judge_provider": "ollama_local",
                    "judge_model": args.model,
                    "max_rows_per_lang": args.max_rows_per_lang,
                    "timeout": args.timeout,
                    "ollama_json_format": args.json_format,
                }
            )
            mlflow.set_tags(
                {
                    "variant": variant,
                    "dataset_status": "draft_smoke_test_n30",
                    "clinical_decision": "NO-GO",
                    "clinical_gate_override": "false",
                    "context_mode": ",".join(sorted(all_modes)) or "none",
                }
            )
            if metrics_to_log:
                mlflow.log_metrics(metrics_to_log)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    with mlflow.start_run(run_name="judge_ollama_summary"):
        mlflow.log_param("judge_model", args.model)
        mlflow.set_tags(
            {
                "dataset_status": "draft_smoke_test_n30",
                "clinical_decision": "NO-GO",
                "clinical_gate_override": "false",
            }
        )
        mlflow.log_artifact(str(args.output), artifact_path="eval")

    print(f"[OK] Rapport écrit dans {args.output}")


if __name__ == "__main__":
    main()