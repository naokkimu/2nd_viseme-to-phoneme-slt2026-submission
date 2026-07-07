#!/usr/bin/env python
"""Generate adversarial phoneme-token maps that maximize lexical ambiguity."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import optimize_weird_maps as weird  # noqa: E402
import run_recoverability_landscape as landscape  # noqa: E402


def choose_adversarial_merge(
    groups: Sequence[Sequence[str]],
    pronunciations: Dict[str, List[str]],
    counts: weird.Counter[str],
) -> Tuple[int, int, float]:
    worst: Tuple[int, int, float] | None = None
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            merged = weird.merge_groups(groups, i, j)
            score = weird.objective(merged, pronunciations, counts)
            candidate = (i, j, score)
            if worst is None:
                worst = candidate
                continue
            worst_group_names = (groups[worst[0]], groups[worst[1]])
            candidate_group_names = (groups[i], groups[j])
            if (score, candidate_group_names) > (worst[2], worst_group_names):
                worst = candidate
    if worst is None:
        raise RuntimeError("No merge candidate available.")
    return worst


def groups_to_adversarial_mapping(groups: Sequence[Sequence[str]], map_id: str, target_k: int, objective_value: float) -> Dict[str, Any]:
    mapping = weird.groups_to_mapping(groups, map_id, target_k, objective_value)
    mapping["metadata"]["family"] = "lexical_adversarial"
    mapping["metadata"]["objective"] = "maximize frequency-weighted lexical collision plus signature entropy on smoke train subset"
    return mapping


def optimize_all_targets(
    target_ks: Sequence[int],
    pronunciations: Dict[str, List[str]],
    counts: weird.Counter[str],
    out_dir: Path,
) -> Tuple[List[Path], List[Dict[str, Any]]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = sorted(set(target_ks), reverse=True)
    groups: List[List[str]] = [[phoneme] for phoneme in weird.PHONEMES]
    trace: List[Dict[str, Any]] = []
    paths: List[Path] = []
    target_set = set(targets)

    while len(groups) >= min(targets):
        current_score = weird.objective(groups, pronunciations, counts)
        if len(groups) in target_set:
            map_id = f"lexical_adversarial_k{len(groups)}"
            path = out_dir / f"{map_id}.json"
            path.write_text(json.dumps(groups_to_adversarial_mapping(groups, map_id, len(groups), current_score), indent=2))
            paths.append(path)
        if len(groups) == min(targets):
            break
        i, j, next_score = choose_adversarial_merge(groups, pronunciations, counts)
        trace.append(
            {
                "step": len(trace) + 1,
                "from_k": len(groups),
                "to_k": len(groups) - 1,
                "merged_a": sorted(groups[i]),
                "merged_b": sorted(groups[j]),
                "objective_before": current_score,
                "objective_after": next_score,
                "delta": next_score - current_score,
            }
        )
        groups = weird.merge_groups(groups, i, j)
    return paths, trace


def failure_examples(records: Sequence[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    failures = []
    for record in records:
        if record["mapping_family"] != "lexical_adversarial":
            continue
        if record["WER"] <= 0 and record["Oracle@100_retained"]:
            continue
        failure_type = "oracle_loss" if not record["Oracle@100_retained"] else "rank_or_selection_failure"
        failures.append(
            {
                "uid": record["uid"],
                "mapping": record["mapping"],
                "K": record["K"],
                "failure_type": failure_type,
                "reference": record["reference"],
                "selected_hyp": record["selected_hyp"],
                "WER": record["WER"],
                "CER": record["CER"],
                "Oracle@30_WER": record["Oracle@30_WER"],
                "Oracle@100_WER": record["Oracle@100_WER"],
                "candidate_count": record["candidate_count"],
            }
        )
        if len(failures) >= limit:
            break
    return failures


def matched_comparisons(summaries: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_k: Dict[int, List[Dict[str, Any]]] = {}
    for row in summaries:
        by_k.setdefault(int(row["K"]), []).append(row)

    comparisons = []
    for k, rows in sorted(by_k.items()):
        adversarial = [row for row in rows if row["mapping_family"] == "lexical_adversarial"]
        controls = [row for row in rows if row["mapping_family"] != "lexical_adversarial"]
        for adv in adversarial:
            for ctrl in controls:
                comparisons.append(
                    {
                        "K": k,
                        "adversarial": adv["mapping"],
                        "control": ctrl["mapping"],
                        "control_family": ctrl["mapping_family"],
                        "WER_delta_adv_minus_control": adv["WER"] - ctrl["WER"],
                        "Oracle@30_delta_adv_minus_control": adv["Oracle@30_WER"] - ctrl["Oracle@30_WER"],
                        "Oracle@100_delta_adv_minus_control": adv["Oracle@100_WER"] - ctrl["Oracle@100_WER"],
                        "candidate_count_delta_adv_minus_control": adv["candidate_count"] - ctrl["candidate_count"],
                    }
                )
    return comparisons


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
    ap.add_argument("--target-ks", default="9,8")
    ap.add_argument("--beam-width", type=int, default=100)
    ap.add_argument("--out-dir", default="src/mappings/adversarial")
    ap.add_argument("--trace-out", default="experiments/adversarial_maps/smoke/merge_trace.json")
    ap.add_argument("--results-out", default="experiments/adversarial_maps/smoke/results.json")
    ap.add_argument("--summary-csv", default="experiments/adversarial_maps/smoke/summary.csv")
    ap.add_argument("--comparison-csv", default="experiments/adversarial_maps/smoke/matched_comparisons.csv")
    ap.add_argument("--failures-out", default="experiments/adversarial_maps/smoke/failure_examples.json")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    target_ks = [int(part) for part in args.target_ks.split(",") if part.strip()]
    examples = landscape.load_examples(Path(args.test_file), args.max_examples)
    counts = weird.word_counts(examples)
    pronunciations = weird.first_pronunciations(counts.keys(), weird.ensure_cmudict())
    map_paths, trace = optimize_all_targets(target_ks, pronunciations, counts, Path(args.out_dir))

    baseline_paths = [
        Path("src/mappings/identity.json"),
        Path("src/mappings/medium_compression1.json"),
        Path("src/mappings/strong_9.json"),
        Path("src/mappings/optimized_weird/lexicon_optimized_weird_k8.json"),
        Path("src/mappings/random_distribution/random_balanced_k8_seed7.json"),
        Path("src/mappings/random_distribution/random_unbalanced_k8_seed7.json"),
    ]
    summaries: List[Dict[str, Any]] = []
    records: List[Dict[str, Any]] = []
    for path in baseline_paths + sorted(map_paths):
        if not path.exists():
            continue
        summary, map_records = landscape.evaluate_mapping(path, examples, args.beam_width)
        summaries.append(summary)
        records.extend(map_records)

    trace_payload = {
        "command": " ".join(sys.argv),
        "target_ks": target_ks,
        "n_examples": len(examples),
        "n_lexicon_words": len(pronunciations),
        "generated_maps": [str(path) for path in sorted(map_paths)],
        "trace": trace,
    }
    trace_path = Path(args.trace_out)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path.write_text(json.dumps(trace_payload, indent=2))

    failures = failure_examples(records, limit=20)
    failures_path = Path(args.failures_out)
    failures_path.parent.mkdir(parents=True, exist_ok=True)
    failures_path.write_text(json.dumps(failures, indent=2))

    comparisons = matched_comparisons(summaries)
    result = {
        "command": " ".join(sys.argv),
        "test_file": args.test_file,
        "test_file_sha256": landscape.sha256_file(Path(args.test_file)),
        "target_ks": target_ks,
        "generated_maps": [str(path) for path in sorted(map_paths)],
        "merge_trace": str(trace_path),
        "failure_examples": str(failures_path),
        "summary": summaries,
        "matched_comparisons": comparisons,
        "records": records,
        "notes": [
            "Adversarial optimization maximizes the same lexical collision objective minimized by optimized weird maps.",
            "Optimization is train-smoke only; do not treat as held-out performance.",
            "No LLM calls are made.",
        ],
    }
    results_path = Path(args.results_out)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(result, indent=2))
    write_csv(Path(args.summary_csv), summaries)
    write_csv(Path(args.comparison_csv), comparisons)
    print(
        json.dumps(
            {
                "results": str(results_path),
                "trace": str(trace_path),
                "failures": str(failures_path),
                "maps": len(map_paths),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
