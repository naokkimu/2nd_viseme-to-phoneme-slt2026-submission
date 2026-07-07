#!/usr/bin/env python
"""Correlate intrinsic map metrics with end-to-end recoverability metrics."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import optimize_weird_maps as weird  # noqa: E402
import run_recoverability_landscape as landscape  # noqa: E402


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def load_artifact_summaries(paths: Sequence[Path]) -> List[Dict[str, Any]]:
    by_mapping: Dict[str, Dict[str, Any]] = {}
    for path in paths:
        payload = json.loads(path.read_text())
        for row in payload.get("summary", []):
            mapping = str(row.get("mapping"))
            if not mapping or "mapping_file" not in row:
                continue
            # Keep the first comparable row for each mapping to avoid overweighting
            # maps repeated across smoke artifacts.
            by_mapping.setdefault(mapping, dict(row, source_artifact=str(path)))
    return list(by_mapping.values())


def group_lookup(mapping: Dict[str, Any]) -> Dict[str, str]:
    lookup: Dict[str, str] = {}
    for section in ("consonants", "vowels"):
        for token, phonemes in mapping.get(section, {}).items():
            for phoneme in phonemes:
                lookup[phoneme] = token
    return lookup


def signature(pronunciation: Sequence[str], lookup: Dict[str, str]) -> Tuple[str, ...]:
    return tuple(lookup.get(phoneme.strip("0123456789"), "UNK") for phoneme in pronunciation)


def word_pairs(words: Sequence[str]) -> Iterable[Tuple[str, str]]:
    for i, a in enumerate(words):
        for b in words[i + 1 :]:
            yield a, b


def hamming_like_distance(a: Sequence[str], b: Sequence[str]) -> int:
    length = max(len(a), len(b))
    diff = abs(len(a) - len(b))
    diff += sum(1 for x, y in zip(a, b) if x != y)
    return diff if length > 0 else 0


def intrinsic_metrics(mapping_path: Path, examples: Sequence[Dict[str, str]], beam_width: int) -> Dict[str, Any]:
    mapping = landscape.load_mapping(mapping_path)
    map_id = mapping.get("metadata", {}).get("map_id", mapping_path.stem)
    family = mapping.get("metadata", {}).get("family", landscape.classify_family(mapping_path))
    lookup = group_lookup(mapping)
    counts = weird.word_counts(examples)
    pronouncing_dict = weird.ensure_cmudict()
    pronunciations = weird.first_pronunciations(counts.keys(), pronouncing_dict)

    sig_to_words: Dict[Tuple[str, ...], List[str]] = defaultdict(list)
    for word, pron in pronunciations.items():
        sig_to_words[signature(pron, lookup)].append(word)

    total_weight = sum(counts.values()) or 1
    entropy = 0.0
    collision_weight = 0.0
    high_frequency_collision = 0.0
    minimal_pair_collision = 0.0
    high_threshold = max(1, sorted(counts.values(), reverse=True)[max(0, min(4, len(counts) - 1))]) if counts else 1

    for words in sig_to_words.values():
        if len(words) <= 1:
            continue
        weights = [counts[word] for word in words]
        group_total = sum(weights)
        probs = [weight / group_total for weight in weights if group_total > 0]
        entropy += (group_total / total_weight) * (-sum(prob * math.log2(prob) for prob in probs))
        collision_weight += group_total
        if any(counts[word] >= high_threshold for word in words):
            high_frequency_collision += group_total
        for a, b in word_pairs(words):
            pa = pronunciations.get(a, [])
            pb = pronunciations.get(b, [])
            if hamming_like_distance(pa, pb) == 1:
                minimal_pair_collision += counts[a] + counts[b]

    processor = landscape.BeamSearchVisemeProcessor(beam_width=beam_width, mapping_file=str(mapping_path))
    candidate_counts = []
    retained = []
    ranks = []
    for example in examples:
        candidates = processor.process_sentence(example["text"])
        candidate_counts.append(len(candidates))
        norm_ref = landscape.normalize_text(example["text"])
        rank: Optional[int] = None
        for idx, (text, _score) in enumerate(candidates, 1):
            if landscape.normalize_text(text) == norm_ref:
                rank = idx
                break
        retained.append(1.0 if rank is not None else 0.0)
        ranks.append(float(rank if rank is not None else beam_width + 1))

    return {
        "mapping": map_id,
        "mapping_file": str(mapping_path),
        "mapping_family": family,
        "K": landscape.count_tokens(mapping),
        "H_W_given_token_signature": entropy,
        "mean_candidate_count_intrinsic": mean(candidate_counts),
        "frequency_weighted_collision": collision_weight / total_weight,
        "minimal_pair_collision": minimal_pair_collision / total_weight,
        "high_frequency_collision": high_frequency_collision / total_weight,
        "correct_word_retained_rate": mean(retained),
        "correct_candidate_rank": mean(ranks),
        "n_words": len(pronunciations),
        "n_examples": len(examples),
    }


def pearson(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mx = mean(xs)
    my = mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    denx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    deny = math.sqrt(sum((y - my) ** 2 for y in ys))
    if denx == 0 or deny == 0:
        return None
    return num / (denx * deny)


def ranks(values: Sequence[float]) -> List[float]:
    order = sorted(enumerate(values), key=lambda item: item[1])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and order[j + 1][1] == order[i][1]:
            j += 1
        rank = (i + j + 2) / 2
        for k in range(i, j + 1):
            out[order[k][0]] = rank
        i = j + 1
    return out


def spearman(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    return pearson(ranks(xs), ranks(ys))


def bootstrap_ci(xs: Sequence[float], ys: Sequence[float], seed: int, n_boot: int) -> Tuple[Optional[float], Optional[float]]:
    if len(xs) < 3:
        return None, None
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        idxs = [rng.randrange(len(xs)) for _ in xs]
        r = pearson([xs[i] for i in idxs], [ys[i] for i in idxs])
        if r is not None:
            vals.append(r)
    if not vals:
        return None, None
    vals.sort()
    lo = vals[int(0.025 * (len(vals) - 1))]
    hi = vals[int(0.975 * (len(vals) - 1))]
    return lo, hi


def merge_rows(intrinsic: Sequence[Dict[str, Any]], summaries: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    intrinsic_by_mapping = {row["mapping"]: row for row in intrinsic}
    out = []
    for summary in summaries:
        mapping = summary["mapping"]
        intr = intrinsic_by_mapping.get(mapping)
        if intr is None:
            continue
        out.append({**intr, **{f"end_to_end_{k}": v for k, v in summary.items() if k not in intr}})
    return out


def correlation_rows(rows: Sequence[Dict[str, Any]], seed: int, n_boot: int) -> List[Dict[str, Any]]:
    intrinsic_cols = [
        "H_W_given_token_signature",
        "mean_candidate_count_intrinsic",
        "frequency_weighted_collision",
        "minimal_pair_collision",
        "high_frequency_collision",
        "correct_word_retained_rate",
        "correct_candidate_rank",
    ]
    outcome_cols = [
        "end_to_end_SeqAcc",
        "end_to_end_WER",
        "end_to_end_CER",
        "end_to_end_Oracle@30_WER",
        "end_to_end_Oracle@100_WER",
        "end_to_end_candidate_count",
        "end_to_end_latency_sec",
        "end_to_end_LLM_calls",
    ]
    out = []
    for intr in intrinsic_cols:
        for outcome in outcome_cols:
            pairs = [(float(row[intr]), float(row[outcome])) for row in rows if intr in row and outcome in row]
            if len(pairs) < 3:
                continue
            xs, ys = zip(*pairs)
            r = pearson(xs, ys)
            rho = spearman(xs, ys)
            lo, hi = bootstrap_ci(xs, ys, seed, n_boot)
            out.append(
                {
                    "intrinsic_metric": intr,
                    "outcome_metric": outcome.replace("end_to_end_", ""),
                    "n": len(pairs),
                    "pearson_r": r,
                    "spearman_rho": rho,
                    "pearson_ci_low": lo,
                    "pearson_ci_high": hi,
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


def write_report(path: Path, result: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    strongest = result["strongest_predictors"][:5]
    weak = sorted(
        [row for row in result["correlations"] if row["pearson_r"] is not None],
        key=lambda row: abs(float(row["pearson_r"])),
    )[:5]

    def rows_to_lines(rows: Sequence[Dict[str, Any]]) -> str:
        lines = []
        for row in rows:
            lines.append(
                f"- `{row['intrinsic_metric']}` vs `{row['outcome_metric']}`: "
                f"Pearson r={float(row['pearson_r']):.3f}, Spearman rho={float(row['spearman_rho']):.3f}, n={row['n']}"
            )
        return "\n".join(lines) if lines else "- None"

    text = f"""# Intrinsic Recoverability Smoke Report

This report summarizes smoke-scale associations between intrinsic map metrics and end-to-end recoverability metrics. These are correlations only, not causal estimates.

## Inputs

- Maps analyzed: {result['n_maps']}
- Test file: `{result['test_file']}`
- Artifacts: {', '.join(f'`{path}`' for path in result['artifacts'])}

## Strongest Associations

{rows_to_lines(strongest)}

## Weakest Associations

{rows_to_lines(weak)}

## Interpretation Guardrails

- Use these metrics as design-screening signals, not as proof of recoverability.
- Bootstrap intervals are unstable at this smoke sample size.
- `LLM_calls` correlations are undefined when all included runs use zero LLM calls.
"""
    path.write_text(text)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test-file", default="data/train.txt")
    ap.add_argument("--max-examples", type=int, default=3)
    ap.add_argument("--beam-width", type=int, default=100)
    ap.add_argument("--artifact", action="append", default=[])
    ap.add_argument("--out", default="experiments/intrinsic_recoverability/smoke/results.json")
    ap.add_argument("--metric-csv", default="experiments/intrinsic_recoverability/smoke/intrinsic_vs_end_to_end.csv")
    ap.add_argument("--correlation-csv", default="experiments/intrinsic_recoverability/smoke/correlation_summary.csv")
    ap.add_argument("--report", default="experiments/intrinsic_recoverability/smoke/report.md")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--bootstrap", type=int, default=200)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    artifact_paths = [Path(path) for path in args.artifact] or [
        Path("experiments/adversarial_maps/smoke/results.json"),
        Path("experiments/optimized_weird/smoke/results.json"),
        Path("experiments/random_map_distribution/smoke/results.json"),
    ]
    summaries = load_artifact_summaries(artifact_paths)
    examples = landscape.load_examples(Path(args.test_file), args.max_examples)
    intrinsic = []
    seen_paths = set()
    for summary in summaries:
        mapping_path = Path(summary["mapping_file"])
        if not mapping_path.exists() or mapping_path in seen_paths:
            continue
        seen_paths.add(mapping_path)
        intrinsic.append(intrinsic_metrics(mapping_path, examples, args.beam_width))

    merged = merge_rows(intrinsic, summaries)
    correlations = correlation_rows(merged, args.seed, args.bootstrap)
    strongest = sorted(
        [row for row in correlations if row["pearson_r"] is not None],
        key=lambda row: abs(float(row["pearson_r"])),
        reverse=True,
    )[:10]
    result = {
        "command": " ".join(sys.argv),
        "test_file": args.test_file,
        "test_file_sha256": landscape.sha256_file(Path(args.test_file)),
        "artifacts": [str(path) for path in artifact_paths],
        "n_maps": len(merged),
        "intrinsic_vs_end_to_end": merged,
        "correlations": correlations,
        "strongest_predictors": strongest,
        "notes": [
            "Correlations are smoke-scale associations only, not causal claims.",
            "Bootstrap confidence intervals are nonparametric over maps and unstable for small n.",
            "Only maps with comparable summary metrics and available mapping files are included.",
        ],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    write_csv(Path(args.metric_csv), merged)
    write_csv(Path(args.correlation_csv), correlations)
    write_report(Path(args.report), result)
    print(json.dumps({"out": str(out_path), "maps": len(merged), "correlations": len(correlations)}, indent=2))


if __name__ == "__main__":
    main()
