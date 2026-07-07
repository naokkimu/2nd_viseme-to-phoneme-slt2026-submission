#!/usr/bin/env python
"""Generate lexicon-optimized weird phoneme-token maps by greedy merging."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import nltk
from nltk.corpus import cmudict


TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import run_recoverability_landscape as landscape  # noqa: E402


PHONEMES = landscape.PHONEMES
VOWELS = landscape.VOWELS


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s']", "", text)
    return " ".join(text.split())


def ensure_cmudict() -> Dict[str, List[List[str]]]:
    try:
        return cmudict.dict()
    except LookupError:
        nltk.download("cmudict", quiet=True)
        return cmudict.dict()


def word_counts(examples: Sequence[Dict[str, str]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for example in examples:
        counts.update(normalize_text(example["text"]).split())
    return counts


def first_pronunciations(words: Iterable[str], pronouncing_dict: Dict[str, List[List[str]]]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for word in words:
        pronunciations = pronouncing_dict.get(word)
        if pronunciations:
            out[word] = [phoneme.strip("0123456789") for phoneme in pronunciations[0]]
    return out


def group_lookup(groups: Sequence[Sequence[str]]) -> Dict[str, int]:
    return {phoneme: idx for idx, group in enumerate(groups) for phoneme in group}


def word_signature(pronunciation: Sequence[str], lookup: Dict[str, int]) -> Tuple[int, ...]:
    return tuple(lookup.get(phoneme, -1) for phoneme in pronunciation)


def objective(groups: Sequence[Sequence[str]], pronunciations: Dict[str, List[str]], counts: Counter[str]) -> float:
    lookup = group_lookup(groups)
    signatures: Dict[Tuple[int, ...], List[str]] = defaultdict(list)
    for word, pronunciation in pronunciations.items():
        signatures[word_signature(pronunciation, lookup)].append(word)

    collision_loss = 0.0
    entropy_loss = 0.0
    for words in signatures.values():
        if len(words) <= 1:
            continue
        weights = [float(counts[word]) for word in words]
        total = sum(weights)
        collision_loss += total * (len(words) - 1)
        probs = [weight / total for weight in weights if total > 0]
        entropy_loss += total * (-sum(prob * math.log2(prob) for prob in probs))
    return collision_loss + entropy_loss


def merge_groups(groups: Sequence[Sequence[str]], i: int, j: int) -> List[List[str]]:
    out = [list(group) for idx, group in enumerate(groups) if idx not in {i, j}]
    out.append(sorted(set(groups[i]) | set(groups[j])))
    return sorted(out, key=lambda group: (len(group), group))


def choose_best_merge(groups: Sequence[Sequence[str]], pronunciations: Dict[str, List[str]], counts: Counter[str]) -> Tuple[int, int, float]:
    best: Tuple[int, int, float] | None = None
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            merged = merge_groups(groups, i, j)
            score = objective(merged, pronunciations, counts)
            candidate = (i, j, score)
            if best is None:
                best = candidate
                continue
            best_group_names = (groups[best[0]], groups[best[1]])
            candidate_group_names = (groups[i], groups[j])
            if (score, candidate_group_names) < (best[2], best_group_names):
                best = candidate
    if best is None:
        raise RuntimeError("No merge candidate available.")
    return best


def groups_to_mapping(groups: Sequence[Sequence[str]], map_id: str, target_k: int, objective_value: float) -> Dict[str, Any]:
    consonants: Dict[str, List[str]] = {}
    vowels: Dict[str, List[str]] = {}
    for idx, group in enumerate(sorted(groups, key=lambda g: (g[0], len(g))), 1):
        key = f"weird_{idx:02d}"
        values = sorted(group)
        if all(phoneme in VOWELS for phoneme in values):
            vowels[key] = values
        else:
            consonants[key] = values
    return {
        "metadata": {
            "map_id": map_id,
            "family": "lexicon_optimized_weird",
            "target_k": target_k,
            "n_tokens": len(groups),
            "objective": "frequency-weighted lexical collision plus signature entropy on smoke train subset",
            "objective_value": objective_value,
            "split": "train-smoke",
        },
        "consonants": consonants,
        "vowels": vowels,
    }


def optimize_all_targets(
    target_ks: Sequence[int],
    pronunciations: Dict[str, List[str]],
    counts: Counter[str],
    out_dir: Path,
) -> Tuple[List[Path], List[Dict[str, Any]]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = sorted(set(target_ks), reverse=True)
    groups: List[List[str]] = [[phoneme] for phoneme in PHONEMES]
    trace: List[Dict[str, Any]] = []
    paths: List[Path] = []
    target_set = set(targets)

    while len(groups) >= min(targets):
        current_score = objective(groups, pronunciations, counts)
        if len(groups) in target_set:
            map_id = f"lexicon_optimized_weird_k{len(groups)}"
            path = out_dir / f"{map_id}.json"
            path.write_text(json.dumps(groups_to_mapping(groups, map_id, len(groups), current_score), indent=2))
            paths.append(path)
        if len(groups) == min(targets):
            break
        i, j, next_score = choose_best_merge(groups, pronunciations, counts)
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
        groups = merge_groups(groups, i, j)
    return paths, trace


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
    ap.add_argument("--target-ks", default="20,15,12,10,8")
    ap.add_argument("--beam-width", type=int, default=30)
    ap.add_argument("--out-dir", default="src/mappings/optimized_weird")
    ap.add_argument("--trace-out", default="experiments/optimized_weird/smoke/merge_trace.json")
    ap.add_argument("--results-out", default="experiments/optimized_weird/smoke/results.json")
    ap.add_argument("--summary-csv", default="experiments/optimized_weird/smoke/summary.csv")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    target_ks = [int(part) for part in args.target_ks.split(",") if part.strip()]
    examples = landscape.load_examples(Path(args.test_file), args.max_examples)
    counts = word_counts(examples)
    pronunciations = first_pronunciations(counts.keys(), ensure_cmudict())
    map_paths, trace = optimize_all_targets(target_ks, pronunciations, counts, Path(args.out_dir))

    baseline_paths = [
        Path("src/mappings/identity.json"),
        Path("src/mappings/medium_compression1.json"),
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

    result = {
        "command": " ".join(sys.argv),
        "test_file": args.test_file,
        "test_file_sha256": landscape.sha256_file(Path(args.test_file)),
        "target_ks": target_ks,
        "generated_maps": [str(path) for path in sorted(map_paths)],
        "merge_trace": str(trace_path),
        "summary": summaries,
        "records": records,
        "notes": [
            "Optimization is train-smoke only; do not treat as held-out performance.",
            "Objective minimizes frequency-weighted lexical collisions and signature entropy on the smoke subset.",
            "No LLM calls are made.",
        ],
    }
    results_path = Path(args.results_out)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(result, indent=2))
    write_csv(Path(args.summary_csv), summaries)
    print(json.dumps({"results": str(results_path), "trace": str(trace_path), "maps": len(map_paths)}, indent=2))


if __name__ == "__main__":
    main()
