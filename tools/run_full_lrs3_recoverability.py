#!/usr/bin/env python
"""Run a full transcript-only recoverability sweep for paper-facing evidence."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import run_recoverability_landscape as landscape  # noqa: E402


DEFAULT_K_VALUES = [4, 6, 8, 10, 12, 15, 20]
DEFAULT_DESIGNED_MAPS = [
    "src/mappings/identity.json",
    "src/mappings/minimal_compression.json",
    "src/mappings/medium_compression1.json",
    "src/mappings/medium_compression2.json",
    "src/mappings/medium_12.json",
    "src/mappings/light_15.json",
    "src/mappings/strong_9.json",
    "src/mappings/best_mapping.json",
    "src/mappings/max_compression.json",
    "src/mappings/optimized_weird/lexicon_optimized_weird_k8.json",
    "src/mappings/optimized_weird/lexicon_optimized_weird_k10.json",
    "src/mappings/optimized_weird/lexicon_optimized_weird_k12.json",
    "src/mappings/optimized_weird/lexicon_optimized_weird_k15.json",
    "src/mappings/optimized_weird/lexicon_optimized_weird_k20.json",
    "src/mappings/adversarial/lexical_adversarial_k8.json",
    "src/mappings/adversarial/lexical_adversarial_k9.json",
]


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def parse_int_list(raw: str) -> List[int]:
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def parse_seed_spec(raw: str) -> List[int]:
    raw = raw.strip()
    if ".." in raw:
        start, end = raw.split("..", 1)
        return list(range(int(start), int(end) + 1))
    return parse_int_list(raw)


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def load_examples_with_manifest(path: Path, max_examples: int) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    if not path.exists():
        raise SystemExit(f"ERROR: input not found: {path}")

    uid_missing = 0
    source_missing = 0
    raw_count = None
    if path.suffix == ".json":
        payload = json.loads(path.read_text())
        if isinstance(payload, dict) and "test_cases" in payload:
            payload = payload["test_cases"]
        if not isinstance(payload, list):
            raise SystemExit("ERROR: JSON input must be a list or contain test_cases list.")
        raw_count = len(payload)
        selected = payload if max_examples <= 0 else payload[:max_examples]
        examples: List[Dict[str, str]] = []
        for idx, item in enumerate(selected):
            if not isinstance(item, dict) or "text" not in item:
                continue
            if "uid" not in item:
                uid_missing += 1
            if "source" not in item:
                source_missing += 1
            examples.append(
                {
                    "uid": str(item.get("uid", f"json_{idx:04d}")),
                    "source": str(item.get("source", path.stem)),
                    "text": str(item["text"]),
                }
            )
    else:
        examples = landscape.load_examples(path, max_examples)
        raw_count = len(examples)

    manifest = {
        "path": str(path),
        "sha256": landscape.sha256_file(path),
        "raw_count": raw_count,
        "n_examples": len(examples),
        "max_examples": max_examples,
        "uid_missing_filled": uid_missing,
        "source_missing_filled": source_missing,
        "uid_policy": "preserve_if_present_else_json_index",
        "source_policy": "preserve_if_present_else_input_stem",
    }
    return examples, manifest


def full_random_map_paths(out_dir: Path, k_values: Sequence[int], seeds: Sequence[int]) -> List[Path]:
    paths: List[Path] = []
    for k in k_values:
        k_dir = out_dir / f"k{k}"
        k_dir.mkdir(parents=True, exist_ok=True)
        for seed in seeds:
            for path in ensure_full_random_maps(k_dir, k, seed):
                paths.append(path)
    return paths


def ensure_full_random_maps(out_dir: Path, k: int, seed: int) -> List[Path]:
    import random

    rng = random.Random(seed)
    shuffled = list(landscape.PHONEMES)
    rng.shuffle(shuffled)
    specs = [
        ("random_balanced", landscape.chunk_balanced(shuffled, k)),
        ("random_unbalanced", landscape.chunk_unbalanced(shuffled, k, random.Random(seed + 1))),
    ]
    paths: List[Path] = []
    for family, groups in specs:
        map_id = f"{family}_k{k}_seed{seed}"
        mapping = landscape.groups_to_mapping(groups, map_id, family, seed)
        mapping.setdefault("metadata", {})["generation"] = "deterministic full random map"
        path = out_dir / f"{map_id}.json"
        path.write_text(json.dumps(mapping, indent=2))
        paths.append(path)
    return paths


def available_designed_maps(paths: Sequence[str]) -> Tuple[List[Path], List[Dict[str, Any]]]:
    available: List[Path] = []
    blockers: List[Dict[str, Any]] = []
    for raw in paths:
        path = Path(raw)
        if path.exists():
            available.append(path)
        else:
            blockers.append(
                {
                    "area": "designed_map",
                    "planned_value": raw,
                    "status": "blocked",
                    "blocker": "mapping_file_missing",
                }
            )
    return available, blockers


def evaluate_all(
    map_paths: Sequence[Path],
    examples: Sequence[Dict[str, str]],
    beam_width: int,
    corpus_id: str,
    run_scale: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    summaries: List[Dict[str, Any]] = []
    records: List[Dict[str, Any]] = []
    total = len(map_paths)
    for idx, path in enumerate(map_paths, 1):
        print(json.dumps({"event": "evaluate_map_start", "index": idx, "total": total, "mapping_file": str(path)}), flush=True)
        summary, map_records = landscape.evaluate_mapping(path, examples, beam_width)
        summary.update({"corpus_id": corpus_id, "run_scale": run_scale, "beam_width": beam_width})
        for record in map_records:
            record.update({"corpus_id": corpus_id, "run_scale": run_scale, "beam_width": beam_width})
        summaries.append(summary)
        records.extend(map_records)
    return summaries, records


def distribution_rows(summaries: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[int, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in summaries:
        if str(row["mapping_family"]).startswith("random_"):
            groups[(int(row["K"]), str(row["mapping_family"]))].append(row)

    out: List[Dict[str, Any]] = []
    for (k, family), rows in sorted(groups.items()):
        wers = [float(row["WER"]) for row in rows]
        out.append(
            {
                "corpus_id": rows[0]["corpus_id"],
                "run_scale": rows[0]["run_scale"],
                "K": k,
                "mapping_family": family,
                "n_maps": len(rows),
                "WER_mean": mean(wers),
                "WER_median": statistics.median(wers),
                "WER_min": min(wers),
                "WER_max": max(wers),
                "SeqAcc_mean": mean(float(row["SeqAcc"]) for row in rows),
                "candidate_count_mean": mean(float(row["candidate_count"]) for row in rows),
                "Oracle@30_WER_mean": mean(float(row["Oracle@30_WER"]) for row in rows),
                "Oracle@30_retained_mean": mean(float(row["Oracle@30_retained"]) for row in rows),
                "Oracle@100_WER_mean": mean(float(row["Oracle@100_WER"]) for row in rows),
                "Oracle@100_retained_mean": mean(float(row["Oracle@100_retained"]) for row in rows),
                "latency_sec_mean": mean(float(row["latency_sec"]) for row in rows),
            }
        )
    return out


def budget_rows(summaries: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in summaries:
        base = {
            "corpus_id": row["corpus_id"],
            "run_scale": row["run_scale"],
            "mapping": row["mapping"],
            "mapping_family": row["mapping_family"],
            "K": row["K"],
            "compression_rate": row["compression_rate"],
            "beam_width": row["beam_width"],
            "n": row["n"],
            "SeqAcc": row["SeqAcc"],
            "WER": row["WER"],
            "CER": row["CER"],
            "candidate_count": row["candidate_count"],
            "latency_sec": row["latency_sec"],
            "latency_cost_proxy": row["latency_cost_proxy"],
            "LLM_calls": row["LLM_calls"],
            "mapping_file": row["mapping_file"],
            "mapping_sha256": row["mapping_sha256"],
        }
        for budget in (30, 100):
            out.append(
                {
                    **base,
                    "candidate_budget": budget,
                    "Oracle@budget_WER": row[f"Oracle@{budget}_WER"],
                    "Oracle@budget_retained": row[f"Oracle@{budget}_retained"],
                }
            )
    return out


def coverage_rows(k_values: Sequence[int], seeds: Sequence[int], summaries: Sequence[Dict[str, Any]], blockers: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    by_group: Dict[Tuple[int, str], int] = defaultdict(int)
    for row in summaries:
        if str(row["mapping_family"]).startswith("random_"):
            by_group[(int(row["K"]), str(row["mapping_family"]))] += 1
    for k in k_values:
        for family in ("random_balanced", "random_unbalanced"):
            observed = by_group[(k, family)]
            rows.append(
                {
                    "area": "random_map_distribution",
                    "planned_field": "K/family/seeds",
                    "planned_value": f"K={k};family={family};seeds={len(seeds)}",
                    "observed": observed == len(seeds),
                    "observed_value": observed,
                    "run_scale": "full",
                    "status": "complete" if observed == len(seeds) else "blocked",
                    "blocker": "" if observed == len(seeds) else "missing_random_map_rows",
                }
            )
    rows.extend(blockers)
    return rows


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test-file", default="data/public_lrs3_500.json")
    ap.add_argument("--corpus-id", default="public_lrs3_500")
    ap.add_argument("--max-examples", type=int, default=500, help="Use <=0 for all examples.")
    ap.add_argument("--k-values", default="4,6,8,10,12,15,20")
    ap.add_argument("--seeds", default="1001..1030")
    ap.add_argument("--beam-width", type=int, default=100)
    ap.add_argument("--generated-map-dir", default="src/mappings/random_distribution_full")
    ap.add_argument("--designed-map", action="append", default=[])
    ap.add_argument("--out-dir", default="experiments/full_lrs3_recoverability")
    return ap.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger().setLevel(logging.WARNING)
    logging.getLogger("beam_search_viseme").setLevel(logging.WARNING)
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    k_values = parse_int_list(args.k_values)
    seeds = parse_seed_spec(args.seeds)
    examples, data_manifest = load_examples_with_manifest(Path(args.test_file), args.max_examples)
    designed_raw = args.designed_map or DEFAULT_DESIGNED_MAPS
    designed_paths, blockers = available_designed_maps(designed_raw)
    random_paths = full_random_map_paths(Path(args.generated_map_dir), k_values, seeds)
    map_paths = designed_paths + random_paths

    summaries, records = evaluate_all(map_paths, examples, args.beam_width, args.corpus_id, "full")
    result = {
        "command": " ".join(sys.argv),
        "run_scale": "full",
        "corpus_id": args.corpus_id,
        "data_manifest": data_manifest,
        "k_values": k_values,
        "seeds": seeds,
        "beam_width": args.beam_width,
        "candidate_budgets": [30, 100],
        "designed_maps": [str(path) for path in designed_paths],
        "generated_random_maps": [str(path) for path in random_paths],
        "blockers": blockers,
        "notes": [
            "Transcript-only recoverability; no neural recognizability claim.",
            "No paid LLM/API calls are made.",
            f"Oracle@30 and Oracle@100 are derived from a deterministic beam-width {args.beam_width} candidate list.",
        ],
    }
    result_path = out_dir / "results.json"
    result_path.write_text(json.dumps({**result, "summary": summaries, "records": records}, indent=2))
    write_csv(out_dir / "map_summary.csv", summaries)
    write_csv(out_dir / "records.csv", records)
    write_csv(out_dir / "distribution_summary.csv", distribution_rows(summaries))
    write_csv(out_dir / "budget_summary.csv", budget_rows(summaries))
    write_csv(out_dir / "coverage_matrix.csv", coverage_rows(k_values, seeds, summaries, blockers))
    (out_dir / "run_manifest.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({"out_dir": str(out_dir), "maps": len(summaries), "records": len(records), "blockers": len(blockers)}, indent=2))


if __name__ == "__main__":
    main()
