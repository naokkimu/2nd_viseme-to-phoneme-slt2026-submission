#!/usr/bin/env python
"""Run transcript-domain generalization smoke checks."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import analyze_collision_groups as collisions  # noqa: E402
import run_recoverability_landscape as landscape  # noqa: E402
import run_stage_ablation as stages  # noqa: E402


DEFAULT_CORPORA = [
    {
        "corpus_id": "lrs3_train_head_smoke",
        "path": "data/train.txt",
        "domain": "existing_lrs3_style_train_transcripts",
        "provenance": "Existing repository data/train.txt; used as the current in-repo transcript baseline.",
        "filtering_rules": ["Read non-empty lines in file order.", "Use fixed prefix subset for smoke evaluation."],
    },
    {
        "corpus_id": "harvard_ieee_sentence_smoke",
        "path": "data/domain_generalization/harvard_sentences_smoke.json",
        "domain": "phonetically_balanced_speech_test_sentences",
        "provenance": "Small public speech-test sentence subset recorded in the JSON metadata.",
        "filtering_rules": ["Read JSON test_cases in file order.", "Use fixed prefix subset for smoke evaluation."],
    },
]

DEFAULT_MAPS = [
    "src/mappings/identity.json",
    "src/mappings/medium_compression1.json",
    "src/mappings/random_distribution/random_balanced_k8_seed7.json",
    "src/mappings/optimized_weird/lexicon_optimized_weird_k8.json",
    "src/mappings/adversarial/lexical_adversarial_k8.json",
]


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def rank_map(rows: Sequence[Dict[str, Any]], key: str, reverse: bool = False) -> Dict[str, float]:
    ordered = sorted(rows, key=lambda row: row[key], reverse=reverse)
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


def pearson(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mx = mean(xs)
    my = mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    denx = sum((x - mx) ** 2 for x in xs) ** 0.5
    deny = sum((y - my) ** 2 for y in ys) ** 0.5
    if denx == 0 or deny == 0:
        return None
    return num / (denx * deny)


def spearman_from_ranks(a: Dict[str, float], b: Dict[str, float]) -> Optional[float]:
    shared = sorted(set(a) & set(b))
    return pearson([a[key] for key in shared], [b[key] for key in shared])


def load_corpus_metadata(spec: Dict[str, Any]) -> Dict[str, Any]:
    path = Path(spec["path"])
    out = dict(spec)
    out["path"] = str(path)
    out["sha256"] = landscape.sha256_file(path)
    if path.suffix == ".json":
        payload = json.loads(path.read_text())
        for key in ("corpus_id", "domain", "provenance", "filtering_rules", "license_note"):
            if key in payload:
                out[key] = payload[key]
    return out


def add_corpus(row: Dict[str, Any], corpus: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "corpus_id": corpus["corpus_id"],
        "corpus_path": corpus["path"],
        "corpus_sha256": corpus["sha256"],
        **row,
    }


def evaluate_corpus(corpus: Dict[str, Any], map_paths: Sequence[Path], max_examples: int, beam_width: int) -> Dict[str, List[Dict[str, Any]]]:
    examples = landscape.load_examples(Path(corpus["path"]), max_examples)
    recoverability: List[Dict[str, Any]] = []
    recoverability_records: List[Dict[str, Any]] = []
    collision_summary: List[Dict[str, Any]] = []
    collision_groups: List[Dict[str, Any]] = []
    stage_records: List[Dict[str, Any]] = []

    for map_path in map_paths:
        summary, records = landscape.evaluate_mapping(map_path, examples, beam_width)
        recoverability.append(add_corpus(summary, corpus))
        recoverability_records.extend(add_corpus(record, corpus) for record in records)

        collision = collisions.evaluate_mapping(map_path, examples, beam_width)
        collision_summary.append(add_corpus(collision["summary"], corpus))
        for group in collision["groups"][:20]:
            collision_groups.append(add_corpus(group, corpus))

        processor = stages.BeamSearchVisemeProcessor(beam_width=beam_width, mapping_file=str(map_path), exact_topk_K_eval=beam_width)
        map_id = map_path.stem
        for example in examples:
            stage_records.extend(add_corpus(record, corpus) for record in stages.evaluate_one(processor, map_id, example))

    stage_summary = [add_corpus(row, corpus) for row in stages.summarize(stage_records)]
    return {
        "recoverability_summary": recoverability,
        "recoverability_records": recoverability_records,
        "collision_summary": collision_summary,
        "collision_groups": collision_groups,
        "stage_summary": stage_summary,
        "stage_records": stage_records,
    }


def stability_rows(recoverability: Sequence[Dict[str, Any]], collision_summary: Sequence[Dict[str, Any]], stage_summary: Sequence[Dict[str, Any]], baseline_corpus_id: str) -> List[Dict[str, Any]]:
    by_corpus: Dict[str, List[Dict[str, Any]]] = {}
    for row in recoverability:
        by_corpus.setdefault(row["corpus_id"], []).append(row)
    baseline = by_corpus[baseline_corpus_id]
    base_wer_ranks = rank_map(baseline, "WER")
    base_oracle_ranks = rank_map(baseline, "Oracle@100_WER")
    rows = []
    for corpus_id, corpus_rows in sorted(by_corpus.items()):
        wer_ranks = rank_map(corpus_rows, "WER")
        oracle_ranks = rank_map(corpus_rows, "Oracle@100_WER")
        rows.append(
            {
                "corpus_id": corpus_id,
                "baseline_corpus_id": baseline_corpus_id,
                "metric": "WER_rank_spearman",
                "value": spearman_from_ranks(base_wer_ranks, wer_ranks),
                "n_maps": len(set(base_wer_ranks) & set(wer_ranks)),
            }
        )
        rows.append(
            {
                "corpus_id": corpus_id,
                "baseline_corpus_id": baseline_corpus_id,
                "metric": "Oracle@100_WER_rank_spearman",
                "value": spearman_from_ranks(base_oracle_ranks, oracle_ranks),
                "n_maps": len(set(base_oracle_ranks) & set(oracle_ranks)),
            }
        )

    base_collision = {(row["mapping"]): row for row in collision_summary if row["corpus_id"] == baseline_corpus_id}
    for row in collision_summary:
        base = base_collision.get(row["mapping"])
        if base is None:
            continue
        rows.append(
            {
                "corpus_id": row["corpus_id"],
                "baseline_corpus_id": baseline_corpus_id,
                "mapping": row["mapping"],
                "metric": "frequency_weighted_collision_shift",
                "value": row["frequency_weighted_collision"] - base["frequency_weighted_collision"],
                "n_maps": 1,
            }
        )
        rows.append(
            {
                "corpus_id": row["corpus_id"],
                "baseline_corpus_id": baseline_corpus_id,
                "mapping": row["mapping"],
                "metric": "high_frequency_collision_shift",
                "value": row["high_frequency_collision"] - base["high_frequency_collision"],
                "n_maps": 1,
            }
        )

    base_stage = {
        (row["mapping"], row["stage_id"]): row
        for row in stage_summary
        if row["corpus_id"] == baseline_corpus_id
    }
    for row in stage_summary:
        base = base_stage.get((row["mapping"], row["stage_id"]))
        if base is None:
            continue
        rows.append(
            {
                "corpus_id": row["corpus_id"],
                "baseline_corpus_id": baseline_corpus_id,
                "mapping": row["mapping"],
                "stage_id": row["stage_id"],
                "stage_name": row["stage_name"],
                "metric": "stage_gain_shift",
                "value": row["stage_gain"] - base["stage_gain"],
                "n_maps": 1,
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


def write_report(path: Path, corpora: Sequence[Dict[str, Any]], recoverability: Sequence[Dict[str, Any]], stability: Sequence[Dict[str, Any]]) -> None:
    lines = [
        "# Dataset and Domain Generalization Smoke",
        "",
        "This transcript-only smoke compares map rankings and ambiguity signals across explicitly documented corpus domains.",
        "",
        "## Corpora",
        "",
    ]
    for corpus in corpora:
        lines.append(f"- {corpus['corpus_id']}: {corpus['domain']}; provenance={corpus['provenance']}")
    lines.extend(["", "## Recoverability Ranking", ""])
    for corpus_id in sorted({row["corpus_id"] for row in recoverability}):
        rows = sorted([row for row in recoverability if row["corpus_id"] == corpus_id], key=lambda row: row["WER"])
        ranking = ", ".join(f"{row['mapping']} WER={row['WER']:.3f}" for row in rows)
        lines.append(f"- {corpus_id}: {ranking}")
    lines.extend(["", "## Stability Metrics", ""])
    for row in stability:
        if row["metric"].endswith("spearman"):
            lines.append(f"- {row['corpus_id']} {row['metric']} vs {row['baseline_corpus_id']}: {row['value']}")
    lines.extend(
        [
            "",
            "Guardrail: these results test transcript-domain sensitivity only. They do not establish acoustic, visual, EMG, or neural recognizer generalization.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-examples", type=int, default=3)
    ap.add_argument("--beam-width", type=int, default=30)
    ap.add_argument("--mapping-file", action="append", default=[])
    ap.add_argument("--out", default="experiments/domain_generalization/smoke/results.json")
    ap.add_argument("--summary-csv", default="experiments/domain_generalization/smoke/corpus_map_summary.csv")
    ap.add_argument("--records-csv", default="experiments/domain_generalization/smoke/corpus_records.csv")
    ap.add_argument("--collision-csv", default="experiments/domain_generalization/smoke/collision_summary.csv")
    ap.add_argument("--stage-csv", default="experiments/domain_generalization/smoke/stage_summary.csv")
    ap.add_argument("--stability-csv", default="experiments/domain_generalization/smoke/stability_summary.csv")
    ap.add_argument("--report", default="experiments/domain_generalization/smoke/report.md")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    corpora = [load_corpus_metadata(spec) for spec in DEFAULT_CORPORA]
    map_paths = [Path(path) for path in (args.mapping_file or DEFAULT_MAPS)]
    all_recoverability: List[Dict[str, Any]] = []
    all_records: List[Dict[str, Any]] = []
    all_collision: List[Dict[str, Any]] = []
    all_collision_groups: List[Dict[str, Any]] = []
    all_stage: List[Dict[str, Any]] = []
    all_stage_records: List[Dict[str, Any]] = []

    for corpus in corpora:
        result = evaluate_corpus(corpus, map_paths, args.max_examples, args.beam_width)
        all_recoverability.extend(result["recoverability_summary"])
        all_records.extend(result["recoverability_records"])
        all_collision.extend(result["collision_summary"])
        all_collision_groups.extend(result["collision_groups"])
        all_stage.extend(result["stage_summary"])
        all_stage_records.extend(result["stage_records"])

    baseline_corpus_id = corpora[0]["corpus_id"]
    stability = stability_rows(all_recoverability, all_collision, all_stage, baseline_corpus_id)
    payload = {
        "command": " ".join(sys.argv),
        "max_examples": args.max_examples,
        "beam_width": args.beam_width,
        "corpora": corpora,
        "map_paths": [str(path) for path in map_paths],
        "recoverability_summary": all_recoverability,
        "recoverability_records": all_records,
        "collision_summary": all_collision,
        "collision_groups_top20": all_collision_groups,
        "stage_summary": all_stage,
        "stage_records": all_stage_records,
        "stability_summary": stability,
        "notes": [
            "Corpus provenance is explicit per corpus_id; domains are not mixed silently.",
            "Harvard/IEEE smoke text is a small speech-test sentence subset, not LRS3 or neural data.",
            "S5-S7 stage rows remain not_run_unconfigured through the stage-ablation helper.",
        ],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    write_csv(Path(args.summary_csv), all_recoverability)
    write_csv(Path(args.records_csv), all_records)
    write_csv(Path(args.collision_csv), all_collision)
    write_csv(Path(args.stage_csv), all_stage)
    write_csv(Path(args.stability_csv), stability)
    write_report(Path(args.report), corpora, all_recoverability, stability)
    print(json.dumps({"out": str(out_path), "corpora": len(corpora), "maps": len(map_paths), "stability_rows": len(stability)}, indent=2))


if __name__ == "__main__":
    main()
