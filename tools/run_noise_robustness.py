#!/usr/bin/env python
"""Evaluate robustness of compressed-token recovery under synthetic token noise."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from beam_search_viseme import BeamSearchVisemeProcessor  # noqa: E402

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import run_recoverability_landscape as landscape  # noqa: E402


NOISE_TYPES = [
    "substitution",
    "deletion",
    "insertion",
    "dropout",
    "adjacent_class_confusion",
    "class_specific_confusion",
]


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def parse_int_list(raw: str) -> List[int]:
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def parse_str_list(raw: str) -> List[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def default_map_paths() -> List[Path]:
    candidates = [
        Path("src/mappings/medium_compression1.json"),
        Path("src/mappings/random_distribution/random_balanced_k8_seed7.json"),
        Path("src/mappings/optimized_weird/lexicon_optimized_weird_k8.json"),
        Path("src/mappings/adversarial/lexical_adversarial_k8.json"),
    ]
    return [path for path in candidates if path.exists()]


def first_word_tokens(processor: BeamSearchVisemeProcessor, word: str) -> List[str]:
    pronunciations = processor.word_to_phonemes(word)
    if not pronunciations:
        return [word]
    return processor.phonemes_to_visemes(pronunciations[0])


def sentence_tokens(processor: BeamSearchVisemeProcessor, text: str) -> List[List[str]]:
    return [first_word_tokens(processor, word) for word in landscape.normalize_text(text).split()]


def token_inventory(processor: BeamSearchVisemeProcessor) -> List[str]:
    return sorted(set(processor.viseme_map.values()))


def deterministic_rng(seed: int, *parts: Any) -> random.Random:
    key = "|".join(str(part) for part in (seed, *parts))
    return random.Random(key)


def maybe_apply(rate: int, rng: random.Random) -> bool:
    return rng.random() < (rate / 100.0)


def adjacent_token(token: str, inventory: Sequence[str], rng: random.Random) -> str:
    if token not in inventory:
        return token
    idx = inventory.index(token)
    choices = []
    if idx > 0:
        choices.append(inventory[idx - 1])
    if idx + 1 < len(inventory):
        choices.append(inventory[idx + 1])
    return rng.choice(choices) if choices else token


def class_specific_target(inventory: Sequence[str]) -> str:
    return inventory[0] if inventory else "UNK"


def inject_noise(tokens: Sequence[str], noise_type: str, rate: int, inventory: Sequence[str], rng: random.Random) -> List[str]:
    if rate <= 0:
        return list(tokens)
    out: List[str] = []
    target = class_specific_target(inventory)
    for token in tokens:
        if noise_type == "deletion" and maybe_apply(rate, rng):
            continue
        if noise_type == "dropout" and maybe_apply(rate, rng):
            out.append("DROPOUT")
            continue
        if noise_type == "substitution" and maybe_apply(rate, rng):
            choices = [item for item in inventory if item != token]
            out.append(rng.choice(choices) if choices else token)
            continue
        if noise_type == "adjacent_class_confusion" and maybe_apply(rate, rng):
            out.append(adjacent_token(token, inventory, rng))
            continue
        if noise_type == "class_specific_confusion" and token == target and maybe_apply(rate, rng):
            out.append(adjacent_token(token, inventory, rng))
            continue
        out.append(token)
        if noise_type == "insertion" and maybe_apply(rate, rng):
            out.append(rng.choice(list(inventory)) if inventory else "INS")
    return out


def word_candidates_from_tokens(
    processor: BeamSearchVisemeProcessor,
    word: str,
    tokens: Sequence[str],
    noisy: bool,
    max_candidates: int,
) -> List[str]:
    if not tokens:
        return ["noise_gap"]
    if not noisy and (len(tokens) == 1 and tokens[0] == word):
        return [word]
    found = processor.find_matching_words(list(tokens))
    candidates = [candidate for candidate, _score in found[:max_candidates]]
    if candidates:
        return candidates
    return ["noise_unk"] if noisy else [word]


def decode_noisy_tokens(
    processor: BeamSearchVisemeProcessor,
    words: Sequence[str],
    tokenized_words: Sequence[Sequence[str]],
    noisy_flags: Sequence[bool],
    max_word_candidates: int,
) -> List[Tuple[str, float]]:
    beam: List[Tuple[List[str], float]] = [([], 0.0)]
    for word, tokens, noisy in zip(words, tokenized_words, noisy_flags):
        candidates = word_candidates_from_tokens(processor, word, tokens, noisy, max_word_candidates)
        new_beam = []
        for seq, _score in beam:
            for cand in candidates[: processor.beam_width]:
                new_seq = seq + [cand]
                new_beam.append((new_seq, processor.calculate_sequence_score(new_seq)))
        beam = sorted(new_beam, key=lambda item: item[1], reverse=True)[: processor.beam_width]
    seen = set()
    out = []
    for seq, score in beam:
        text = " ".join(seq)
        if text not in seen:
            out.append((text, score))
            seen.add(text)
    return out


def oracle_at_k(reference: str, candidates: Sequence[Tuple[str, float]], k: int) -> Dict[str, Any]:
    top = candidates[:k]
    if not top:
        return {"wer": 1.0, "retained": False, "rank": None}
    norm_ref = landscape.normalize_text(reference)
    rank: Optional[int] = None
    for idx, (text, _score) in enumerate(top, 1):
        if landscape.normalize_text(text) == norm_ref:
            rank = idx
            break
    return {
        "wer": min(landscape.wer(reference, text) for text, _score in top),
        "retained": rank is not None,
        "rank": rank,
    }


def evaluate_setting(
    mapping_path: Path,
    examples: Sequence[Dict[str, str]],
    noise_type: str,
    rate: int,
    seed: int,
    beam_width: int,
    max_word_candidates: int,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    mapping = landscape.load_mapping(mapping_path)
    map_id = mapping.get("metadata", {}).get("map_id", mapping_path.stem)
    family = mapping.get("metadata", {}).get("family", landscape.classify_family(mapping_path))
    processor = BeamSearchVisemeProcessor(beam_width=beam_width, mapping_file=str(mapping_path))
    inventory = token_inventory(processor)
    records: List[Dict[str, Any]] = []
    for example in examples:
        words = landscape.normalize_text(example["text"]).split()
        clean_tokens = sentence_tokens(processor, example["text"])
        noisy_tokens = []
        noisy_flags = []
        changed_token_count = 0
        total_token_count = sum(len(tokens) for tokens in clean_tokens)
        for pos, tokens in enumerate(clean_tokens):
            rng = deterministic_rng(seed, map_id, example["uid"], noise_type, rate, pos)
            changed = inject_noise(tokens, noise_type, rate, inventory, rng)
            noisy_tokens.append(changed)
            noisy_flags.append(list(changed) != list(tokens))
            changed_token_count += sum(1 for a, b in zip(tokens, changed) if a != b) + abs(len(tokens) - len(changed))
        start = time.perf_counter()
        candidates = decode_noisy_tokens(processor, words, noisy_tokens, noisy_flags, max_word_candidates)
        latency_sec = time.perf_counter() - start
        selected = candidates[0][0] if candidates else ""
        oracle30 = oracle_at_k(example["text"], candidates, 30)
        oracle100 = oracle_at_k(example["text"], candidates, 100)
        records.append(
            {
                "uid": example["uid"],
                "source": example["source"],
                "mapping": map_id,
                "mapping_family": family,
                "K": landscape.count_tokens(mapping),
                "compression_rate": 1.0 - (landscape.count_tokens(mapping) / landscape.TOTAL_PHONEMES),
                "noise_type": noise_type,
                "noise_rate": rate,
                "seed": seed,
                "reference": example["text"],
                "selected_hyp": selected,
                "SeqAcc": landscape.seq_acc(example["text"], selected),
                "WER": landscape.wer(example["text"], selected),
                "CER": landscape.cer(example["text"], selected),
                "Oracle@30_WER": oracle30["wer"],
                "Oracle@30_retained": oracle30["retained"],
                "Oracle@30_rank": oracle30["rank"],
                "Oracle@100_WER": oracle100["wer"],
                "Oracle@100_retained": oracle100["retained"],
                "Oracle@100_rank": oracle100["rank"],
                "candidate_count": len(candidates),
                "changed_token_count": changed_token_count,
                "total_token_count": total_token_count,
                "observed_noise_rate": changed_token_count / total_token_count if total_token_count else 0.0,
                "latency_sec": latency_sec,
                "LLM_calls": 0,
            }
        )
    summary = {
        "mapping": map_id,
        "mapping_file": str(mapping_path),
        "mapping_sha256": landscape.sha256_file(mapping_path),
        "mapping_family": family,
        "K": landscape.count_tokens(mapping),
        "compression_rate": 1.0 - (landscape.count_tokens(mapping) / landscape.TOTAL_PHONEMES),
        "noise_type": noise_type,
        "noise_rate": rate,
        "seed": seed,
        "n": len(records),
        "SeqAcc": mean(1.0 if row["SeqAcc"] else 0.0 for row in records),
        "WER": mean(row["WER"] for row in records),
        "CER": mean(row["CER"] for row in records),
        "Oracle@30_WER": mean(row["Oracle@30_WER"] for row in records),
        "Oracle@30_retained": mean(1.0 if row["Oracle@30_retained"] else 0.0 for row in records),
        "Oracle@100_WER": mean(row["Oracle@100_WER"] for row in records),
        "Oracle@100_retained": mean(1.0 if row["Oracle@100_retained"] else 0.0 for row in records),
        "candidate_count": mean(row["candidate_count"] for row in records),
        "observed_noise_rate": mean(row["observed_noise_rate"] for row in records),
        "latency_sec": mean(row["latency_sec"] for row in records),
        "LLM_calls": 0,
    }
    return summary, records


def add_robustness_metrics(summaries: List[Dict[str, Any]]) -> None:
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in summaries:
        grouped[(row["mapping"], row["noise_type"])].append(row)
    for (_mapping, _noise_type), rows in grouped.items():
        rows.sort(key=lambda row: row["noise_rate"])
        if not rows:
            continue
        max_rate = max(row["noise_rate"] for row in rows)
        baseline = next((row for row in rows if row["noise_rate"] == 0), rows[0])
        if max_rate > 0:
            last = rows[-1]
            slope = (last["WER"] - baseline["WER"]) / (max_rate / 100.0)
        else:
            slope = 0.0
        area = 0.0
        for prev, cur in zip(rows, rows[1:]):
            width = (cur["noise_rate"] - prev["noise_rate"]) / 100.0
            area += width * ((prev["WER"] + cur["WER"]) / 2.0)
        aurc = area / (max_rate / 100.0) if max_rate > 0 else baseline["WER"]
        for row in rows:
            row["clean_WER"] = baseline["WER"]
            row["WER_delta_from_clean"] = row["WER"] - baseline["WER"]
            row["robustness_slope"] = slope
            row["AURC"] = aurc


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, summaries: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = [row for row in summaries if row["noise_rate"] == 0]
    noisy = [row for row in summaries if row["noise_rate"] > 0]
    lines = [
        "# Noise Robustness Smoke Report",
        "",
        "This smoke separates clean-token recoverability from robustness under deterministic synthetic upstream token errors.",
        "",
        "Do not interpret these perturbations as a learned neural recognizer confusion model.",
        "",
        "## Clean Recoverability",
        "",
    ]
    for row in sorted(clean, key=lambda r: (r["mapping"], r["noise_type"])):
        lines.append(f"- {row['mapping']} {row['noise_type']}: clean WER={row['WER']:.4f}, Oracle@100={row['Oracle@100_WER']:.4f}")
    lines.extend(["", "## Robustness Slopes", ""])
    seen = set()
    for row in sorted(noisy, key=lambda r: (-r.get("robustness_slope", 0.0), r["mapping"], r["noise_type"])):
        key = (row["mapping"], row["noise_type"])
        if key in seen:
            continue
        seen.add(key)
        lines.append(
            f"- {row['mapping']} {row['noise_type']}: slope={row['robustness_slope']:.4f}, "
            f"AURC={row['AURC']:.4f}, max_rate={max(r['noise_rate'] for r in summaries if (r['mapping'], r['noise_type']) == key)}"
        )
    path.write_text("\n".join(lines))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test-file", default="data/train.txt")
    ap.add_argument("--max-examples", type=int, default=2)
    ap.add_argument("--beam-width", type=int, default=30)
    ap.add_argument("--max-word-candidates", type=int, default=30)
    ap.add_argument("--rates", default="0,10")
    ap.add_argument("--noise-types", default=",".join(NOISE_TYPES))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--mapping-file", action="append", default=[])
    ap.add_argument("--out", default="experiments/noise_robustness/smoke/results.json")
    ap.add_argument("--summary-csv", default="experiments/noise_robustness/smoke/noise_summary.csv")
    ap.add_argument("--records-csv", default="experiments/noise_robustness/smoke/noise_records.csv")
    ap.add_argument("--report", default="experiments/noise_robustness/smoke/report.md")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    rates = parse_int_list(args.rates)
    noise_types = parse_str_list(args.noise_types)
    map_paths = [Path(path) for path in args.mapping_file] or default_map_paths()
    examples = landscape.load_examples(Path(args.test_file), args.max_examples)
    summaries: List[Dict[str, Any]] = []
    records: List[Dict[str, Any]] = []
    for mapping_path in map_paths:
        for noise_type in noise_types:
            for rate in rates:
                summary, setting_records = evaluate_setting(
                    mapping_path,
                    examples,
                    noise_type,
                    rate,
                    args.seed,
                    args.beam_width,
                    args.max_word_candidates,
                )
                summaries.append(summary)
                records.extend(setting_records)
    add_robustness_metrics(summaries)
    payload = {
        "command": " ".join(sys.argv),
        "test_file": args.test_file,
        "test_file_sha256": landscape.sha256_file(Path(args.test_file)),
        "n_examples": len(examples),
        "beam_width": args.beam_width,
        "max_word_candidates": args.max_word_candidates,
        "rates": rates,
        "noise_types": noise_types,
        "seed": args.seed,
        "mappings": [str(path) for path in map_paths],
        "summary": summaries,
        "records": records,
        "notes": [
            "Noise is injected over deterministic transcript-derived token sequences.",
            "Adjacent/class-specific confusion are synthetic token-neighborhood proxies, not empirical recognizer confusions.",
            "No neural training or LLM calls are used.",
        ],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    write_csv(Path(args.summary_csv), summaries)
    write_csv(Path(args.records_csv), records)
    write_report(Path(args.report), summaries)
    print(json.dumps({"out": str(out_path), "summary_rows": len(summaries), "records": len(records)}, indent=2))


if __name__ == "__main__":
    main()
