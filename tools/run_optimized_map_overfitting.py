#!/usr/bin/env python
"""Check whether train-optimized weird maps overfit their optimization split."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence


TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import analyze_collision_groups as collisions  # noqa: E402
import optimize_weird_maps as weird  # noqa: E402
import run_recoverability_landscape as landscape  # noqa: E402


BASELINE_MAPS = [
    Path("src/mappings/identity.json"),
    Path("src/mappings/medium_compression1.json"),
    Path("src/mappings/random_distribution/random_balanced_k8_seed7.json"),
    Path("src/mappings/adversarial/lexical_adversarial_k8.json"),
]


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def read_all_text_examples(path: Path) -> List[Dict[str, str]]:
    examples: List[Dict[str, str]] = []
    for idx, line in enumerate(path.read_text().splitlines()):
        text = line.strip()
        if text:
            examples.append({"uid": f"line_{idx:04d}", "source": path.stem, "text": text})
    return examples


def load_external_examples(path: Path, max_examples: int) -> List[Dict[str, str]]:
    return landscape.load_examples(path, max_examples)


def split_examples(path: Path, train_n: int, dev_n: int) -> Dict[str, List[Dict[str, str]]]:
    examples = read_all_text_examples(path)
    if len(examples) < train_n + dev_n:
        raise SystemExit(f"ERROR: need at least {train_n + dev_n} examples in {path}, found {len(examples)}")
    train = examples[:train_n]
    dev = examples[train_n : train_n + dev_n]
    return {
        "train": [
            {**example, "uid": f"train_{idx:04d}", "source": "lrs3_train_head_smoke_train"}
            for idx, example in enumerate(train)
        ],
        "heldout": [
            {**example, "uid": f"heldout_{idx:04d}", "source": "lrs3_train_head_smoke_heldout"}
            for idx, example in enumerate(dev)
        ],
    }


def update_mapping_metadata(path: Path, split_protocol: Dict[str, Any]) -> None:
    payload = json.loads(path.read_text())
    payload.setdefault("metadata", {})
    payload["metadata"].update(
        {
            "family": "lexicon_optimized_weird",
            "split": "train_only_smoke",
            "split_protocol": split_protocol,
            "heldout_guardrail": "This map was optimized only on the train split; held-out and external metrics are evaluation-only.",
        }
    )
    path.write_text(json.dumps(payload, indent=2))


def optimize_train_maps(
    train_examples: Sequence[Dict[str, str]],
    target_ks: Sequence[int],
    out_dir: Path,
    split_protocol: Dict[str, Any],
) -> tuple[List[Path], List[Dict[str, Any]]]:
    counts = weird.word_counts(train_examples)
    pronunciations = weird.first_pronunciations(counts.keys(), weird.ensure_cmudict())
    map_paths, trace = weird.optimize_all_targets(target_ks, pronunciations, counts, out_dir)
    for path in map_paths:
        update_mapping_metadata(path, split_protocol)
    return sorted(map_paths), trace


def rank_rows(rows: Sequence[Dict[str, Any]], key: str) -> Dict[str, float]:
    ordered = sorted(rows, key=lambda row: row[key])
    ranks: Dict[str, float] = {}
    i = 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and ordered[j + 1][key] == ordered[i][key]:
            j += 1
        rank = (i + j + 2) / 2
        for idx in range(i, j + 1):
            ranks[ordered[idx]["mapping"]] = rank
        i = j + 1
    return ranks


def add_split(row: Dict[str, Any], split_id: str, corpus_id: str) -> Dict[str, Any]:
    return {"split_id": split_id, "corpus_id": corpus_id, **row}


def evaluate_splits(
    splits: Dict[str, List[Dict[str, str]]],
    map_paths: Sequence[Path],
    beam_width: int,
) -> Dict[str, List[Dict[str, Any]]]:
    summaries: List[Dict[str, Any]] = []
    records: List[Dict[str, Any]] = []
    collision_summary: List[Dict[str, Any]] = []
    for split_id, examples in splits.items():
        corpus_id = examples[0]["source"] if examples else split_id
        for path in map_paths:
            summary, split_records = landscape.evaluate_mapping(path, examples, beam_width)
            summaries.append(add_split(summary, split_id, corpus_id))
            records.extend(add_split(record, split_id, corpus_id) for record in split_records)
            collision = collisions.evaluate_mapping(path, examples, beam_width)
            collision_summary.append(add_split(collision["summary"], split_id, corpus_id))
    return {"summary": summaries, "records": records, "collision_summary": collision_summary}


def generalization_rows(
    summaries: Sequence[Dict[str, Any]],
    collision_summary: Sequence[Dict[str, Any]],
    optimized_maps: Sequence[str],
) -> List[Dict[str, Any]]:
    by_split: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for row in summaries:
        by_split.setdefault(row["split_id"], {})[row["mapping"]] = row
    ranks_by_split = {
        split_id: rank_rows(list(rows.values()), "WER")
        for split_id, rows in by_split.items()
    }
    train_rows = by_split.get("train", {})
    train_ranks = ranks_by_split.get("train", {})
    collision_by_split: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for row in collision_summary:
        collision_by_split.setdefault(row["split_id"], {})[row["mapping"]] = row

    rows: List[Dict[str, Any]] = []
    for mapping in optimized_maps:
        train = train_rows.get(mapping)
        if train is None:
            continue
        train_collision = collision_by_split.get("train", {}).get(mapping, {})
        for split_id, split_rows in sorted(by_split.items()):
            row = split_rows.get(mapping)
            if row is None:
                continue
            split_collision = collision_by_split.get(split_id, {}).get(mapping, {})
            rows.append(
                {
                    "mapping": mapping,
                    "target_k": row["K"],
                    "eval_split_id": split_id,
                    "eval_corpus_id": row["corpus_id"],
                    "train_WER": train["WER"],
                    "eval_WER": row["WER"],
                    "WER_gap_vs_train": row["WER"] - train["WER"],
                    "train_Oracle@100_WER": train["Oracle@100_WER"],
                    "eval_Oracle@100_WER": row["Oracle@100_WER"],
                    "Oracle@100_WER_gap_vs_train": row["Oracle@100_WER"] - train["Oracle@100_WER"],
                    "train_rank": train_ranks.get(mapping),
                    "eval_rank": ranks_by_split.get(split_id, {}).get(mapping),
                    "rank_drop_vs_train": (ranks_by_split.get(split_id, {}).get(mapping, 0.0) - train_ranks.get(mapping, 0.0)),
                    "train_frequency_weighted_collision": train_collision.get("frequency_weighted_collision"),
                    "eval_frequency_weighted_collision": split_collision.get("frequency_weighted_collision"),
                    "frequency_weighted_collision_shift": (
                        split_collision.get("frequency_weighted_collision", 0.0)
                        - train_collision.get("frequency_weighted_collision", 0.0)
                    ),
                    "train_high_frequency_collision": train_collision.get("high_frequency_collision"),
                    "eval_high_frequency_collision": split_collision.get("high_frequency_collision"),
                    "high_frequency_collision_shift": (
                        split_collision.get("high_frequency_collision", 0.0)
                        - train_collision.get("high_frequency_collision", 0.0)
                    ),
                }
            )
    return rows


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_split_manifest(path: Path, splits: Dict[str, Sequence[Dict[str, str]]], split_protocol: Dict[str, Any]) -> None:
    payload = {
        "split_protocol": split_protocol,
        "splits": {
            split_id: {
                "n_examples": len(examples),
                "uids": [example["uid"] for example in examples],
                "texts": [example["text"] for example in examples],
            }
            for split_id, examples in splits.items()
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def write_report(path: Path, generalization: Sequence[Dict[str, Any]], summaries: Sequence[Dict[str, Any]], split_protocol: Dict[str, Any]) -> None:
    lines = [
        "# Train-Split Optimized Map Overfitting Check",
        "",
        "Optimized weird maps are generated from the train split only, then evaluated on train, held-out, and external transcript domains.",
        "",
        "## Split Protocol",
        "",
        f"- {split_protocol['description']}",
        "",
        "## Generalization Gaps",
        "",
    ]
    for row in generalization:
        lines.append(
            f"- {row['mapping']} on {row['eval_split_id']}: WER_gap={row['WER_gap_vs_train']:.4f}, "
            f"Oracle@100_gap={row['Oracle@100_WER_gap_vs_train']:.4f}, rank_drop={row['rank_drop_vs_train']}, "
            f"collision_shift={row['frequency_weighted_collision_shift']:.4f}"
        )
    lines.extend(["", "## Split Rankings", ""])
    for split_id in sorted({row["split_id"] for row in summaries}):
        rows = sorted([row for row in summaries if row["split_id"] == split_id], key=lambda row: row["WER"])
        lines.append("- " + split_id + ": " + ", ".join(f"{row['mapping']} WER={row['WER']:.3f}" for row in rows))
    lines.extend(
        [
            "",
            "Interpretation guardrail: retained train advantage is only smoke evidence. Any paper claim needs larger held-out coverage and must keep split provenance attached.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-file", default="data/train.txt")
    ap.add_argument("--external-file", default="data/domain_generalization/harvard_sentences_smoke.json")
    ap.add_argument("--train-examples", type=int, default=3)
    ap.add_argument("--heldout-examples", type=int, default=3)
    ap.add_argument("--external-examples", type=int, default=3)
    ap.add_argument("--target-ks", default="12,8")
    ap.add_argument("--beam-width", type=int, default=30)
    ap.add_argument("--map-out-dir", default="src/mappings/optimized_weird_split")
    ap.add_argument("--out", default="experiments/optimized_overfitting/smoke/results.json")
    ap.add_argument("--summary-csv", default="experiments/optimized_overfitting/smoke/split_summary.csv")
    ap.add_argument("--records-csv", default="experiments/optimized_overfitting/smoke/split_records.csv")
    ap.add_argument("--collision-csv", default="experiments/optimized_overfitting/smoke/collision_summary.csv")
    ap.add_argument("--generalization-csv", default="experiments/optimized_overfitting/smoke/generalization_gaps.csv")
    ap.add_argument("--trace-out", default="experiments/optimized_overfitting/smoke/merge_trace.json")
    ap.add_argument("--split-manifest", default="experiments/optimized_overfitting/smoke/split_manifest.json")
    ap.add_argument("--report", default="experiments/optimized_overfitting/smoke/report.md")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    target_ks = [int(part) for part in args.target_ks.split(",") if part.strip()]
    source_path = Path(args.source_file)
    external_path = Path(args.external_file)
    base_splits = split_examples(source_path, args.train_examples, args.heldout_examples)
    external_examples = load_external_examples(external_path, args.external_examples)
    splits = {
        "train": base_splits["train"],
        "heldout": base_splits["heldout"],
        "external_harvard": [
            {**example, "source": "harvard_ieee_sentence_smoke_external"}
            for example in external_examples
        ],
    }
    split_protocol = {
        "description": "Use data/train.txt fixed prefix examples 0..train_n-1 for optimization, next heldout_n examples for held-out evaluation, and P18 Harvard/IEEE smoke JSON for external transcript evaluation.",
        "source_file": str(source_path),
        "source_sha256": landscape.sha256_file(source_path),
        "external_file": str(external_path),
        "external_sha256": landscape.sha256_file(external_path),
        "train_examples": args.train_examples,
        "heldout_examples": args.heldout_examples,
        "external_examples": args.external_examples,
        "target_ks": target_ks,
        "beam_width": args.beam_width,
        "optimization_uses_splits": ["train"],
        "evaluation_only_splits": ["heldout", "external_harvard"],
    }
    optimized_paths, trace = optimize_train_maps(base_splits["train"], target_ks, Path(args.map_out_dir), split_protocol)
    map_paths = [path for path in BASELINE_MAPS if path.exists()] + optimized_paths
    evaluated = evaluate_splits(splits, map_paths, args.beam_width)
    optimized_names = [json.loads(path.read_text()).get("metadata", {}).get("map_id", path.stem) for path in optimized_paths]
    generalization = generalization_rows(evaluated["summary"], evaluated["collision_summary"], optimized_names)

    payload = {
        "command": " ".join(sys.argv),
        "split_protocol": split_protocol,
        "optimized_map_paths": [str(path) for path in optimized_paths],
        "map_paths": [str(path) for path in map_paths],
        "merge_trace": trace,
        "summary": evaluated["summary"],
        "records": evaluated["records"],
        "collision_summary": evaluated["collision_summary"],
        "generalization_gaps": generalization,
        "notes": [
            "Optimized maps are fit only on the train split.",
            "Held-out and external split metrics are evaluation-only.",
            "This is a smoke overfitting check, not full paper-level coverage.",
        ],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    Path(args.trace_out).write_text(json.dumps(trace, indent=2))
    write_split_manifest(Path(args.split_manifest), splits, split_protocol)
    write_csv(Path(args.summary_csv), evaluated["summary"])
    write_csv(Path(args.records_csv), evaluated["records"])
    write_csv(Path(args.collision_csv), evaluated["collision_summary"])
    write_csv(Path(args.generalization_csv), generalization)
    write_report(Path(args.report), generalization, evaluated["summary"], split_protocol)
    print(
        json.dumps(
            {
                "out": str(out_path),
                "optimized_maps": optimized_names,
                "splits": list(splits),
                "generalization_rows": len(generalization),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
