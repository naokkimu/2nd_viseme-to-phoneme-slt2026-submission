#!/usr/bin/env python
"""Analyze minimal-pair and high-frequency token collisions."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from nltk import distance


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from beam_search_viseme import BeamSearchVisemeProcessor  # noqa: E402

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import optimize_weird_maps as weird  # noqa: E402
import run_recoverability_landscape as landscape  # noqa: E402


PROBE_PAIRS = [("to", "do"), ("to", "two"), ("bat", "pat"), ("can", "man"), ("right", "light")]


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def group_lookup(mapping: Dict[str, Any]) -> Dict[str, str]:
    lookup: Dict[str, str] = {}
    for section in ("consonants", "vowels"):
        for token, phonemes in mapping.get(section, {}).items():
            for phoneme in phonemes:
                lookup[phoneme] = token
    return lookup


def signature(pronunciation: Sequence[str], lookup: Dict[str, str]) -> Tuple[str, ...]:
    return tuple(lookup.get(phoneme.strip("0123456789"), "UNK") for phoneme in pronunciation)


def phoneme_distance(a: Sequence[str], b: Sequence[str]) -> int:
    aa = [p.strip("0123456789") for p in a]
    bb = [p.strip("0123456789") for p in b]
    return distance.edit_distance(aa, bb)


def word_error_contribution(reference: str, hypothesis: str) -> Dict[str, float]:
    ref = landscape.normalize_text(reference).split()
    hyp = landscape.normalize_text(hypothesis).split()
    if not ref:
        return {}
    out: Dict[str, float] = defaultdict(float)
    for idx, word in enumerate(ref):
        hyp_word = hyp[idx] if idx < len(hyp) else ""
        if word != hyp_word:
            out[word] += 1.0 / len(ref)
    return out


def candidate_rank(reference: str, candidates: Sequence[Tuple[str, float]]) -> Optional[int]:
    norm = landscape.normalize_text(reference)
    for idx, (text, _score) in enumerate(candidates, 1):
        if landscape.normalize_text(text) == norm:
            return idx
    return None


def collision_groups(mapping_path: Path, examples: Sequence[Dict[str, str]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Tuple[str, ...]], Counter[str]]:
    mapping = landscape.load_mapping(mapping_path)
    lookup = group_lookup(mapping)
    counts = weird.word_counts(examples)
    pronouncing_dict = weird.ensure_cmudict()
    pronunciations = weird.first_pronunciations(counts.keys(), pronouncing_dict)
    sig_to_words: Dict[Tuple[str, ...], List[str]] = defaultdict(list)
    word_to_signature: Dict[str, Tuple[str, ...]] = {}
    for word, pron in pronunciations.items():
        sig = signature(pron, lookup)
        sig_to_words[sig].append(word)
        word_to_signature[word] = sig

    total_weight = sum(counts.values()) or 1
    high_threshold = max(1, sorted(counts.values(), reverse=True)[max(0, min(4, len(counts) - 1))]) if counts else 1
    groups = []
    for idx, (sig, words) in enumerate(sorted(sig_to_words.items(), key=lambda item: (-len(item[1]), item[0])), 1):
        if len(words) <= 1:
            continue
        words = sorted(words, key=lambda word: (-counts[word], word))
        pair_count = 0
        minimal_pair_count = 0
        examples_pairs = []
        for i, a in enumerate(words):
            for b in words[i + 1 :]:
                pair_count += 1
                pa = pronunciations.get(a, [])
                pb = pronunciations.get(b, [])
                if phoneme_distance(pa, pb) == 1:
                    minimal_pair_count += 1
                    if len(examples_pairs) < 5:
                        examples_pairs.append(f"{a}/{b}")
        group_weight = sum(counts[word] for word in words)
        high_words = [word for word in words if counts[word] >= high_threshold]
        groups.append(
            {
                "group_id": f"g{idx:04d}",
                "token_signature": " ".join(sig),
                "word_count": len(words),
                "corpus_token_count": group_weight,
                "frequency_weighted_collision": group_weight / total_weight,
                "minimal_pair_count": minimal_pair_count,
                "pair_count": pair_count,
                "minimal_pair_collision_rate": minimal_pair_count / pair_count if pair_count else 0.0,
                "high_frequency_word_count": len(high_words),
                "high_frequency_words": " ".join(high_words[:10]),
                "example_words": " ".join(words[:12]),
                "minimal_pair_examples": " ".join(examples_pairs),
            }
        )
    return mapping, groups, word_to_signature, counts


def evaluate_mapping(mapping_path: Path, examples: Sequence[Dict[str, str]], beam_width: int) -> Dict[str, Any]:
    mapping, groups, word_to_signature, counts = collision_groups(mapping_path, examples)
    map_id = mapping.get("metadata", {}).get("map_id", mapping_path.stem)
    family = mapping.get("metadata", {}).get("family", landscape.classify_family(mapping_path))
    map_type = mapping.get("metadata", {}).get("map_type", family)
    group_by_signature = {row["token_signature"]: row for row in groups}
    group_metrics: Dict[str, Dict[str, Any]] = {
        row["group_id"]: {
            **row,
            "mapping": map_id,
            "mapping_family": family,
            "map_type": map_type,
            "WER_contribution": 0.0,
            "rank_collapse_count": 0,
            "rank_observation_count": 0,
        }
        for row in groups
    }
    sig_to_group_id = {row["token_signature"]: row["group_id"] for row in groups}
    processor = BeamSearchVisemeProcessor(beam_width=beam_width, mapping_file=str(mapping_path))
    records = []
    for example in examples:
        start = time.perf_counter()
        candidates = processor.process_sentence(example["text"])
        latency_sec = time.perf_counter() - start
        selected = candidates[0][0] if candidates else ""
        rank = candidate_rank(example["text"], candidates)
        errors = word_error_contribution(example["text"], selected)
        touched_group_ids = set()
        for word, contribution in errors.items():
            sig = word_to_signature.get(word)
            if sig is None:
                continue
            group_id = sig_to_group_id.get(" ".join(sig))
            if group_id is None:
                continue
            group_metrics[group_id]["WER_contribution"] += contribution
            touched_group_ids.add(group_id)
        ref_words = landscape.normalize_text(example["text"]).split()
        for word in ref_words:
            sig = word_to_signature.get(word)
            if sig is None:
                continue
            group_id = sig_to_group_id.get(" ".join(sig))
            if group_id is None:
                continue
            group_metrics[group_id]["rank_observation_count"] += 1
            if rank is None or rank > 1:
                group_metrics[group_id]["rank_collapse_count"] += 1
        records.append(
            {
                "uid": example["uid"],
                "source": example["source"],
                "mapping": map_id,
                "mapping_family": family,
                "map_type": map_type,
                "stage": "word_ngram_beam",
                "reference": example["text"],
                "selected_hyp": selected,
                "WER": landscape.wer(example["text"], selected),
                "CER": landscape.cer(example["text"], selected),
                "candidate_count": len(candidates),
                "correct_rank": rank,
                "rank_collapse": rank is None or rank > 1,
                "latency_sec": latency_sec,
                "collision_groups_with_errors": " ".join(sorted(touched_group_ids)),
            }
        )
    group_rows = []
    for row in group_metrics.values():
        obs = row["rank_observation_count"]
        row["rank_collapse_rate"] = row["rank_collapse_count"] / obs if obs else 0.0
        group_rows.append(row)
    group_rows.sort(key=lambda row: (-row["WER_contribution"], -row["frequency_weighted_collision"], row["group_id"]))
    total_collision_weight = sum(row["frequency_weighted_collision"] for row in group_rows)
    weighted_minimal = sum(row["frequency_weighted_collision"] * row["minimal_pair_collision_rate"] for row in group_rows)
    high_freq_collision = sum(row["frequency_weighted_collision"] for row in group_rows if row["high_frequency_word_count"] > 0)
    summary = {
        "mapping": map_id,
        "mapping_file": str(mapping_path),
        "mapping_sha256": landscape.sha256_file(mapping_path),
        "mapping_family": family,
        "map_type": map_type,
        "K": landscape.count_tokens(mapping),
        "n_examples": len(examples),
        "collision_group_count": len(group_rows),
        "frequency_weighted_collision": total_collision_weight,
        "minimal_pair_collision_rate": weighted_minimal / total_collision_weight if total_collision_weight else 0.0,
        "high_frequency_collision": high_freq_collision,
        "WER": mean(row["WER"] for row in records),
        "CER": mean(row["CER"] for row in records),
        "rank_collapse_rate": mean(1.0 if row["rank_collapse"] else 0.0 for row in records),
        "candidate_count": mean(row["candidate_count"] for row in records),
        "latency_sec": mean(row["latency_sec"] for row in records),
    }
    probes = probe_pairs(mapping, counts, map_id, family)
    return {"summary": summary, "groups": group_rows, "records": records, "probes": probes}


def probe_pairs(mapping: Dict[str, Any], counts: Counter[str], map_id: str, family: str) -> List[Dict[str, Any]]:
    lookup = group_lookup(mapping)
    pronouncing_dict = weird.ensure_cmudict()
    rows = []
    for a, b in PROBE_PAIRS:
        prons = weird.first_pronunciations([a, b], pronouncing_dict)
        if a not in prons or b not in prons:
            continue
        sig_a = signature(prons[a], lookup)
        sig_b = signature(prons[b], lookup)
        rows.append(
            {
                "mapping": map_id,
                "mapping_family": family,
                "probe_pair": f"{a}/{b}",
                "a_in_evaluated_corpus": counts.get(a, 0) > 0,
                "b_in_evaluated_corpus": counts.get(b, 0) > 0,
                "a_count": counts.get(a, 0),
                "b_count": counts.get(b, 0),
                "same_token_signature": sig_a == sig_b,
                "same_phoneme_sequence": phoneme_distance(prons[a], prons[b]) == 0,
                "phoneme_distance": phoneme_distance(prons[a], prons[b]),
                "token_signature_a": " ".join(sig_a),
                "token_signature_b": " ".join(sig_b),
                "quantitative_use": "yes" if counts.get(a, 0) > 0 or counts.get(b, 0) > 0 else "lexicon_only_probe",
            }
        )
    return rows


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, summary: Sequence[Dict[str, Any]], groups: Sequence[Dict[str, Any]], probes: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Minimal-Pair and High-Frequency Collision Analysis",
        "",
        "This smoke separates candidate-count effects from high-frequency and minimal-pair-like token collisions.",
        "",
        "## Summary",
        "",
    ]
    for row in summary:
        lines.append(
            f"- {row['mapping']} ({row['mapping_family']}): "
            f"freq_weighted_collision={row['frequency_weighted_collision']:.4f}, "
            f"minimal_pair_collision_rate={row['minimal_pair_collision_rate']:.4f}, "
            f"high_frequency_collision={row['high_frequency_collision']:.4f}, "
            f"rank_collapse_rate={row['rank_collapse_rate']:.4f}, WER={row['WER']:.4f}"
        )
    lines.extend(["", "## Top Collision Groups", ""])
    for row in list(groups)[:10]:
        lines.append(
            f"- {row['mapping']} {row['group_id']}: words=[{row['example_words']}], "
            f"WER_contribution={row['WER_contribution']:.4f}, "
            f"rank_collapse_rate={row['rank_collapse_rate']:.4f}, "
            f"minimal_pairs=[{row['minimal_pair_examples']}]"
        )
    lines.extend(["", "## Probe Pairs", ""])
    for row in probes:
        lines.append(
            f"- {row['mapping']} {row['probe_pair']}: same_signature={row['same_token_signature']}, "
            f"corpus_counts=({row['a_count']},{row['b_count']}), quantitative_use={row['quantitative_use']}"
        )
    lines.extend(
        [
            "",
            "Do not treat lexicon-only probes as quantitative corpus evidence.",
        ]
    )
    path.write_text("\n".join(lines))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test-file", default="data/train.txt")
    ap.add_argument("--max-examples", type=int, default=3)
    ap.add_argument("--beam-width", type=int, default=100)
    ap.add_argument("--mapping-file", action="append", default=[])
    ap.add_argument("--out", default="experiments/collision_analysis/smoke/results.json")
    ap.add_argument("--summary-csv", default="experiments/collision_analysis/smoke/collision_summary.csv")
    ap.add_argument("--groups-csv", default="experiments/collision_analysis/smoke/collision_groups.csv")
    ap.add_argument("--records-csv", default="experiments/collision_analysis/smoke/collision_records.csv")
    ap.add_argument("--probes-csv", default="experiments/collision_analysis/smoke/probe_pairs.csv")
    ap.add_argument("--report", default="experiments/collision_analysis/smoke/report.md")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    map_paths = [Path(path) for path in args.mapping_file] or [
        Path("src/mappings/identity.json"),
        Path("src/mappings/medium_compression1.json"),
        Path("src/mappings/phonology_stress/stress_consonants_collapsed_vowels_preserved.json"),
    ]
    examples = landscape.load_examples(Path(args.test_file), args.max_examples)
    summaries: List[Dict[str, Any]] = []
    groups: List[Dict[str, Any]] = []
    records: List[Dict[str, Any]] = []
    probes: List[Dict[str, Any]] = []
    for path in map_paths:
        result = evaluate_mapping(path, examples, args.beam_width)
        summaries.append(result["summary"])
        groups.extend(result["groups"])
        records.extend(result["records"])
        probes.extend(result["probes"])
    payload = {
        "command": " ".join(sys.argv),
        "test_file": args.test_file,
        "test_file_sha256": landscape.sha256_file(Path(args.test_file)),
        "n_examples": len(examples),
        "beam_width": args.beam_width,
        "summary": summaries,
        "collision_groups": groups,
        "records": records,
        "probe_pairs": probes,
        "notes": [
            "Minimal-pair-like means edit distance 1 between CMUdict first pronunciations after stress stripping.",
            "Probe pairs are quantitative only when present in the evaluated corpus subset.",
            "Homophones are not treated as compression failures solely because they share pronunciation.",
        ],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    write_csv(Path(args.summary_csv), summaries)
    write_csv(Path(args.groups_csv), groups)
    write_csv(Path(args.records_csv), records)
    write_csv(Path(args.probes_csv), probes)
    write_report(Path(args.report), summaries, groups, probes)
    print(json.dumps({"out": str(out_path), "summary_rows": len(summaries), "groups": len(groups), "records": len(records)}, indent=2))


if __name__ == "__main__":
    main()
