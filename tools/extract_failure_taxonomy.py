#!/usr/bin/env python
"""Extract an automatic failure taxonomy from recoverability artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence


def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise SystemExit(f"ERROR: input not found: {path}")
    return json.loads(path.read_text())


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def stage_sort_key(stage_id: str) -> int:
    if stage_id.startswith("S") and stage_id[1:].isdigit():
        return int(stage_id[1:])
    return 99


def classify_stage_record(record: Dict[str, Any], compressed: bool) -> str | None:
    wer = float(record.get("wer", record.get("WER", 0.0)))
    stage_id = str(record.get("stage_id", "S4"))
    stage_status = str(record.get("stage_status", "run"))
    candidate_count = float(record.get("candidate_count_after", record.get("candidate_count", 0)))
    oracle_retained = bool(record.get("oracle_retained", record.get("Oracle@100_retained", False)))
    oracle_rank = record.get("oracle_rank", record.get("Oracle@100_rank"))
    llm_calls = int(record.get("llm_calls", record.get("LLM_calls", 0)))

    if stage_status.startswith("not_run"):
        return None
    if stage_id == "S0" and wer > 0:
        return "early_bottleneck_failure"
    if candidate_count >= 1_000_000 and compressed:
        return "lattice_explosion"
    if not oracle_retained and wer > 0:
        return "oracle_loss"
    if oracle_rank is not None and int(oracle_rank) > 1:
        return "rank_failure"
    if oracle_retained and wer > 0:
        return "rank_failure"
    if llm_calls > 0 and wer > 0:
        return "llm_hallucination"
    if compressed and wer > 0:
        return "lexical_collision"
    return None


def classify_landscape_record(record: Dict[str, Any]) -> str | None:
    wer = float(record.get("WER", 0.0))
    family = str(record.get("mapping_family", ""))
    candidate_count = float(record.get("candidate_count", 0))
    oracle100 = bool(record.get("Oracle@100_retained", False))
    oracle30 = bool(record.get("Oracle@30_retained", False))

    if wer <= 0:
        return None
    if not oracle100:
        return "oracle_loss"
    if not oracle30 and oracle100:
        return "rank_failure"
    if candidate_count >= 100 and family != "identity":
        return "lattice_explosion"
    if family in {"lexical_adversarial", "designed_compressed", "lexicon_optimized_weird", "random_balanced", "random_unbalanced"}:
        return "lexical_collision"
    return "semantic_misrecovery"


def normalize_stage_record(record: Dict[str, Any], failure_type: str, source_artifact: str) -> Dict[str, Any]:
    return {
        "issue_id": "P08",
        "example_id": record.get("uid"),
        "source_artifact": source_artifact,
        "mapping": record.get("mapping"),
        "mapping_family": record.get("mapping_family", "stage_ablation"),
        "stage_id": record.get("stage_id", "S4"),
        "stage_name": record.get("stage_name", "word_ngram_beam"),
        "failure_type": failure_type,
        "recoverable_later": None,
        "reference": record.get("reference"),
        "selected_hyp": record.get("selected_hyp"),
        "wer": record.get("wer", record.get("WER")),
        "cer": record.get("cer", record.get("CER")),
        "oracle_retained": record.get("oracle_retained", record.get("Oracle@100_retained")),
        "oracle_rank": record.get("oracle_rank", record.get("Oracle@100_rank")),
        "candidate_count": record.get("candidate_count_after", record.get("candidate_count")),
        "notes": "",
    }


def annotate_recoverable_later(rows: List[Dict[str, Any]]) -> None:
    grouped: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["mapping"], row["example_id"])].append(row)
    for group_rows in grouped.values():
        group_rows.sort(key=lambda row: stage_sort_key(str(row["stage_id"])))
        for idx, row in enumerate(group_rows):
            later = group_rows[idx + 1 :]
            row["recoverable_later"] = any(float(other.get("wer") or 1.0) <= 0 for other in later)


def extract(stage_path: Path, landscape_paths: Sequence[Path]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    stage_payload = load_json(stage_path)
    for record in stage_payload.get("records", []):
        mapping = str(record.get("mapping", ""))
        compressed = mapping != "identity"
        failure_type = classify_stage_record(record, compressed)
        if failure_type is not None:
            rows.append(normalize_stage_record(record, failure_type, str(stage_path)))

    for path in landscape_paths:
        payload = load_json(path)
        for record in payload.get("records", []):
            failure_type = classify_landscape_record(record)
            if failure_type is not None:
                rows.append(normalize_stage_record(record, failure_type, str(path)))

    annotate_recoverable_later(rows)
    return rows


def summarize(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["mapping_family"], row["stage_id"], row["failure_type"])].append(row)
    out = []
    for (family, stage_id, failure_type), group_rows in sorted(grouped.items()):
        out.append(
            {
                "mapping_family": family,
                "stage_id": stage_id,
                "failure_type": failure_type,
                "n": len(group_rows),
                "mean_wer": mean(float(row.get("wer") or 0.0) for row in group_rows),
                "mean_candidate_count": mean(float(row.get("candidate_count") or 0.0) for row in group_rows),
                "recoverable_later_rate": mean(1.0 if row.get("recoverable_later") else 0.0 for row in group_rows),
            }
        )
    return out


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage-results", default="experiments/stage_ablation/smoke/results.json")
    ap.add_argument("--landscape-results", action="append", default=[])
    ap.add_argument("--out", default="experiments/failure_taxonomy/smoke/failures.json")
    ap.add_argument("--summary-csv", default="experiments/failure_taxonomy/smoke/failure_summary.csv")
    ap.add_argument("--examples-csv", default="experiments/failure_taxonomy/smoke/failure_examples.csv")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    landscape_results = args.landscape_results or ["experiments/adversarial_maps/smoke/results.json"]
    rows = extract(Path(args.stage_results), [Path(path) for path in landscape_results])
    summary = summarize(rows)
    counts = Counter(row["failure_type"] for row in rows)
    payload = {
        "command": " ".join(__import__("sys").argv),
        "stage_results": args.stage_results,
        "landscape_results": landscape_results,
        "failure_type_counts": dict(sorted(counts.items())),
        "summary": summary,
        "failures": rows,
        "notes": [
            "Labels are automatic diagnostics, not manual annotations.",
            "LLM hallucination is included in the taxonomy but not observed because smoke artifacts use no LLM calls.",
            "Semantic misrecovery is a residual automatic category and should be manually reviewed before paper claims.",
        ],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    write_csv(Path(args.summary_csv), summary)
    write_csv(Path(args.examples_csv), rows)
    print(json.dumps({"out": str(out_path), "failures": len(rows), "failure_types": dict(counts)}, indent=2))


if __name__ == "__main__":
    main()
