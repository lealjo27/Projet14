from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def assign_split(group_id: str, seed: int, val_ratio: float, test_ratio: float, eval_ratio: float) -> str:
    digest = hashlib.sha256(f"{seed}:{group_id}".encode("utf-8")).hexdigest()
    bucket = int(digest[:16], 16) / float(0xFFFFFFFFFFFFFFFF)

    if bucket < eval_ratio:
        return "eval_clinical"
    if bucket < eval_ratio + test_ratio:
        return "test"
    if bucket < eval_ratio + test_ratio + val_ratio:
        return "val"
    return "train"


def split_jsonl(
    input_path: Path,
    kind: str,
    out_dir: Path,
    group_key: str,
    seed: int,
    val_ratio: float,
    test_ratio: float,
    eval_ratio: float,
) -> dict[str, int]:
    groups: dict[str, list[dict]] = defaultdict(list)
    with input_path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            rec = json.loads(line)
            gid = str(rec.get(group_key) or rec.get("id"))
            groups[gid].append(rec)

    split_records: dict[str, list[dict]] = defaultdict(list)
    group_to_split: dict[str, str] = {}

    for gid, recs in groups.items():
        split_name = assign_split(gid, seed, val_ratio, test_ratio, eval_ratio)
        group_to_split[gid] = split_name
        for rec in recs:
            rec["split"] = split_name
            split_records[split_name].append(rec)

    out_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for split_name in ("train", "val", "test", "eval_clinical"):
        recs = split_records[split_name]
        out_file = out_dir / f"{kind}_{split_name}.jsonl"
        with out_file.open("w", encoding="utf-8") as fout:
            for rec in recs:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        counts[split_name] = len(recs)

    # Vérification anti-fuite explicite avant de terminer
    seen_splits_by_group: dict[str, set[str]] = defaultdict(set)
    for split_name, recs in split_records.items():
        for rec in recs:
            seen_splits_by_group[str(rec.get(group_key) or rec.get("id"))].add(split_name)
    leaks = {gid: sorted(s) for gid, s in seen_splits_by_group.items() if len(s) > 1}
    if leaks:
        raise RuntimeError(f"Fuite détectée sur {len(leaks)} groupes ({kind})")

    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft", type=Path, required=True)
    parser.add_argument("--dpo", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--group-key", default="group_id")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--test-ratio", type=float, default=0.10)
    parser.add_argument("--eval-clinical-ratio", type=float, default=0.10)
    args = parser.parse_args()

    sft_counts = split_jsonl(
        args.sft, "sft", args.output_dir, args.group_key, args.seed,
        args.val_ratio, args.test_ratio, args.eval_clinical_ratio,
    )
    dpo_counts = split_jsonl(
        args.dpo, "dpo", args.output_dir, args.group_key, args.seed,
        args.val_ratio, args.test_ratio, args.eval_clinical_ratio,
    )

    print("SFT splits :", sft_counts)
    print("DPO splits :", dpo_counts)


if __name__ == "__main__":
    main()
