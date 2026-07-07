#!/usr/bin/env python
"""Run a smoke random-map recoverability distribution."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import run_recoverability_landscape as landscape  # noqa: E402


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def generate_random_map_paths(out_dir: Path, k: int, seeds: Sequence[int]) -> List[Path]:
    paths: List[Path] = []
    for seed in seeds:
        paths.extend(landscape.ensure_random_maps(out_dir, k, seed))
    return paths


def add_oracle_100(summary: Dict[str, Any], records: List[Dict[str, Any]]) -> Dict[str, Any]:
    if "Oracle@100_WER" not in summary:
        summary["Oracle@100_WER"] = mean(record["Oracle@100_WER"] for record in records)
        summary["Oracle@100_retained"] = mean(1.0 if record["Oracle@100_retained"] else 0.0 for record in records)
    return summary


def distribution_rows(summaries: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[int, str], List[Dict[str, Any]]] = {}
    for row in summaries:
        groups.setdefault((int(row["K"]), str(row["mapping_family"])), []).append(row)

    out = []
    for (k, family), rows in sorted(groups.items()):
        wers = [float(row["WER"]) for row in rows]
        seq_accs = [float(row["SeqAcc"]) for row in rows]
        candidates = [float(row["candidate_count"]) for row in rows]
        out.append(
            {
                "K": k,
                "mapping_family": family,
                "n_maps": len(rows),
                "WER_mean": mean(wers),
                "WER_median": statistics.median(wers),
                "WER_min": min(wers),
                "WER_max": max(wers),
                "SeqAcc_mean": mean(seq_accs),
                "candidate_count_mean": mean(candidates),
                "Oracle@30_WER_mean": mean(float(row["Oracle@30_WER"]) for row in rows),
                "Oracle@100_WER_mean": mean(float(row["Oracle@100_WER"]) for row in rows),
                "latency_sec_mean": mean(float(row["latency_sec"]) for row in rows),
            }
        )
    return out


def placement_rows(designed: Sequence[Dict[str, Any]], random_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    random_wers = [float(row["WER"]) for row in random_rows]
    if not random_wers:
        return []
    sorted_wers = sorted(random_wers)
    out = []
    for row in designed:
        wer = float(row["WER"])
        better_or_equal = sum(1 for value in sorted_wers if value >= wer)
        percentile = better_or_equal / len(sorted_wers)
        if wer <= sorted_wers[0]:
            placement = "random-top-or-better"
        elif wer <= statistics.median(sorted_wers):
            placement = "better-than-random-median"
        else:
            placement = "worse-than-random-median"
        out.append(
            {
                "mapping": row["mapping"],
                "mapping_family": row["mapping_family"],
                "K": row["K"],
                "WER": wer,
                "random_WER_median": statistics.median(sorted_wers),
                "random_percentile_lower_is_better": percentile,
                "placement": placement,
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
    ap.add_argument("--test-file", default="data/train.txt")
    ap.add_argument("--max-examples", type=int, default=3)
    ap.add_argument("--beam-width", type=int, default=100)
    ap.add_argument("--random-k", type=int, default=8)
    ap.add_argument("--seeds", default="7,8,9", help="Comma-separated seeds; each yields balanced and unbalanced maps.")
    ap.add_argument("--generated-map-dir", default="src/mappings/random_distribution")
    ap.add_argument("--designed-map", action="append", default=["src/mappings/identity.json", "src/mappings/medium_compression1.json"])
    ap.add_argument("--out", default="experiments/random_map_distribution/smoke/results.json")
    ap.add_argument("--map-csv", default="experiments/random_map_distribution/smoke/random_map_metrics.csv")
    ap.add_argument("--distribution-csv", default="experiments/random_map_distribution/smoke/distribution_summary.csv")
    ap.add_argument("--placement-csv", default="experiments/random_map_distribution/smoke/designed_placement.csv")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
    random_paths = generate_random_map_paths(Path(args.generated_map_dir), args.random_k, seeds)
    examples = landscape.load_examples(Path(args.test_file), args.max_examples)

    random_summaries: List[Dict[str, Any]] = []
    designed_summaries: List[Dict[str, Any]] = []
    records: List[Dict[str, Any]] = []
    for path in random_paths:
        summary, map_records = landscape.evaluate_mapping(path, examples, args.beam_width)
        random_summaries.append(add_oracle_100(summary, map_records))
        records.extend(map_records)
    for designed_path in [Path(path) for path in args.designed_map]:
        summary, map_records = landscape.evaluate_mapping(designed_path, examples, args.beam_width)
        designed_summaries.append(add_oracle_100(summary, map_records))
        records.extend(map_records)

    dist = distribution_rows(random_summaries)
    placement = placement_rows(designed_summaries, random_summaries)
    result = {
        "command": " ".join(sys.argv),
        "test_file": args.test_file,
        "test_file_sha256": landscape.sha256_file(Path(args.test_file)),
        "n_examples": len(examples),
        "random_k": args.random_k,
        "seeds": seeds,
        "generated_maps": [str(path) for path in random_paths],
        "random_map_metrics": random_summaries,
        "designed_map_metrics": designed_summaries,
        "distribution_summary": dist,
        "designed_placement": placement,
        "records": records,
        "notes": [
            "Smoke distribution uses deterministic balanced and unbalanced random maps.",
            "No LLM calls are made.",
            "Oracle@100 is evaluated with beam-width 100 in this smoke command.",
        ],
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    write_csv(Path(args.map_csv), random_summaries)
    write_csv(Path(args.distribution_csv), dist)
    write_csv(Path(args.placement_csv), placement)
    print(
        json.dumps(
            {
                "out": str(out_path),
                "random_maps": len(random_summaries),
                "distribution_csv": args.distribution_csv,
                "placement_csv": args.placement_csv,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
