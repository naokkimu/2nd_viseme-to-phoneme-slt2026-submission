#!/usr/bin/env python
"""Run a smoke recoverability landscape over token maps."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from nltk import distance


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from beam_search_viseme import BeamSearchVisemeProcessor  # noqa: E402


PHONEMES = [
    "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH", "EH", "ER", "EY",
    "F", "G", "HH", "IH", "IY", "JH", "K", "L", "M", "N", "NG", "OW", "OY", "P",
    "R", "S", "SH", "T", "TH", "UH", "UW", "V", "W", "Y", "Z", "ZH",
]
VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}
TOTAL_PHONEMES = len(PHONEMES)


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s']", "", text)
    return " ".join(text.split())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_examples(path: Path, max_examples: int) -> List[Dict[str, str]]:
    if not path.exists():
        raise SystemExit(f"ERROR: input not found: {path}")
    if path.suffix == ".json":
        payload = json.loads(path.read_text())
        if isinstance(payload, dict) and "test_cases" in payload:
            payload = payload["test_cases"]
        if not isinstance(payload, list):
            raise SystemExit("ERROR: JSON input must be a list or contain test_cases list.")
        return [
            {
                "uid": str(item.get("uid", f"json_{idx:04d}")),
                "source": str(item.get("source", path.stem)),
                "text": str(item["text"]),
            }
            for idx, item in enumerate(payload[:max_examples])
            if isinstance(item, dict) and "text" in item
        ]

    out = []
    for idx, line in enumerate(path.read_text().splitlines()):
        text = line.strip()
        if text:
            out.append({"uid": f"line_{idx:04d}", "source": path.stem, "text": text})
        if len(out) >= max_examples:
            break
    return out


def wer(reference: str, hypothesis: str) -> float:
    ref = normalize_text(reference).split()
    hyp = normalize_text(hypothesis).split()
    if not ref:
        return 1.0
    return distance.edit_distance(ref, hyp) / len(ref)


def cer(reference: str, hypothesis: str) -> float:
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    if not ref:
        return 1.0
    return distance.edit_distance(ref, hyp) / len(ref)


def seq_acc(reference: str, hypothesis: str) -> bool:
    return normalize_text(reference) == normalize_text(hypothesis)


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def load_mapping(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text())


def count_tokens(mapping: Dict[str, Any]) -> int:
    return len(mapping.get("consonants", {})) + len(mapping.get("vowels", {}))


def classify_family(path: Path) -> str:
    name = path.stem
    if name == "identity":
        return "identity"
    if name.startswith("random_balanced"):
        return "random_balanced"
    if name.startswith("random_unbalanced"):
        return "random_unbalanced"
    if "viseme" in name or "compression" in name or name in {"light_15", "medium_12", "strong_9", "best_mapping", "max_compression"}:
        return "designed_compressed"
    return "designed"


def chunk_balanced(items: Sequence[str], k: int) -> List[List[str]]:
    return [list(items[i::k]) for i in range(k)]


def chunk_unbalanced(items: Sequence[str], k: int, rng: random.Random) -> List[List[str]]:
    groups = [[] for _ in range(k)]
    shuffled = list(items)
    rng.shuffle(shuffled)
    for idx, phoneme in enumerate(shuffled):
        if idx < k:
            groups[idx].append(phoneme)
        else:
            weights = [1.0 / (i + 1) for i in range(k)]
            groups[rng.choices(range(k), weights=weights, k=1)[0]].append(phoneme)
    return groups


def groups_to_mapping(groups: Sequence[Sequence[str]], map_id: str, family: str, seed: int) -> Dict[str, Any]:
    consonants: Dict[str, List[str]] = {}
    vowels: Dict[str, List[str]] = {}
    for idx, group in enumerate(groups, 1):
        key = f"{family}_{idx:02d}"
        group_list = sorted(group)
        if all(p in VOWELS for p in group_list):
            vowels[key] = group_list
        elif all(p not in VOWELS for p in group_list):
            consonants[key] = group_list
        else:
            # Mixed groups are legal for the processor; keep them under consonants.
            consonants[key] = group_list
    return {
        "metadata": {
            "map_id": map_id,
            "family": family,
            "seed": seed,
            "n_tokens": len(groups),
            "generation": "deterministic smoke random map",
        },
        "consonants": consonants,
        "vowels": vowels,
    }


def ensure_random_maps(out_dir: Path, k: int, seed: int) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    shuffled = list(PHONEMES)
    rng.shuffle(shuffled)
    specs = [
        ("random_balanced", chunk_balanced(shuffled, k)),
        ("random_unbalanced", chunk_unbalanced(shuffled, k, random.Random(seed + 1))),
    ]
    paths = []
    for family, groups in specs:
        map_id = f"{family}_k{k}_seed{seed}"
        path = out_dir / f"{map_id}.json"
        path.write_text(json.dumps(groups_to_mapping(groups, map_id, family, seed), indent=2))
        paths.append(path)
    return paths


def oracle_at_k(reference: str, candidates: Sequence[Tuple[str, float]], k: int) -> Dict[str, Any]:
    top = candidates[:k]
    if not top:
        return {"wer": 1.0, "retained": False, "rank": None}
    normalized_ref = normalize_text(reference)
    rank: Optional[int] = None
    for idx, (text, _score) in enumerate(top, 1):
        if normalize_text(text) == normalized_ref:
            rank = idx
            break
    return {
        "wer": min(wer(reference, text) for text, _score in top),
        "retained": rank is not None,
        "rank": rank,
    }


def evaluate_mapping(path: Path, examples: Sequence[Dict[str, str]], beam_width: int) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    mapping = load_mapping(path)
    map_id = mapping.get("metadata", {}).get("map_id", path.stem)
    family = mapping.get("metadata", {}).get("family", classify_family(path))
    k = count_tokens(mapping)
    processor = BeamSearchVisemeProcessor(beam_width=beam_width, mapping_file=str(path))
    records: List[Dict[str, Any]] = []
    for example in examples:
        start = time.perf_counter()
        candidates = processor.process_sentence(example["text"])
        latency_sec = time.perf_counter() - start
        selected = candidates[0][0] if candidates else ""
        oracle_30 = oracle_at_k(example["text"], candidates, 30)
        oracle_100 = oracle_at_k(example["text"], candidates, 100)
        records.append(
            {
                "uid": example["uid"],
                "source": example["source"],
                "mapping": map_id,
                "mapping_family": family,
                "K": k,
                "compression_rate": 1.0 - (k / TOTAL_PHONEMES),
                "reference": example["text"],
                "selected_hyp": selected,
                "SeqAcc": seq_acc(example["text"], selected),
                "WER": wer(example["text"], selected),
                "CER": cer(example["text"], selected),
                "Oracle@30_WER": oracle_30["wer"],
                "Oracle@30_retained": oracle_30["retained"],
                "Oracle@30_rank": oracle_30["rank"],
                "Oracle@100_WER": oracle_100["wer"],
                "Oracle@100_retained": oracle_100["retained"],
                "Oracle@100_rank": oracle_100["rank"],
                "candidate_count": len(candidates),
                "latency_sec": latency_sec,
                "latency_cost_proxy": latency_sec,
                "LLM_calls": 0,
            }
        )
    summary = {
        "mapping": map_id,
        "mapping_file": str(path),
        "mapping_sha256": sha256_file(path),
        "mapping_family": family,
        "K": k,
        "compression_rate": 1.0 - (k / TOTAL_PHONEMES),
        "n": len(records),
        "SeqAcc": mean(1.0 if row["SeqAcc"] else 0.0 for row in records),
        "WER": mean(row["WER"] for row in records),
        "CER": mean(row["CER"] for row in records),
        "Oracle@30_WER": mean(row["Oracle@30_WER"] for row in records),
        "Oracle@30_retained": mean(1.0 if row["Oracle@30_retained"] else 0.0 for row in records),
        "Oracle@100_WER": mean(row["Oracle@100_WER"] for row in records),
        "Oracle@100_retained": mean(1.0 if row["Oracle@100_retained"] else 0.0 for row in records),
        "candidate_count": mean(row["candidate_count"] for row in records),
        "latency_sec": mean(row["latency_sec"] for row in records),
        "latency_cost_proxy": mean(row["latency_cost_proxy"] for row in records),
        "LLM_calls": sum(row["LLM_calls"] for row in records),
    }
    return summary, records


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
    ap.add_argument("--beam-width", type=int, default=30)
    ap.add_argument("--random-k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--mapping-file", action="append", default=[])
    ap.add_argument("--generated-map-dir", default="src/mappings/generated")
    ap.add_argument("--out", default="experiments/recoverability_landscape/smoke/results.json")
    ap.add_argument("--csv-out", default="experiments/recoverability_landscape/smoke/landscape_summary.csv")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    generated_maps = ensure_random_maps(Path(args.generated_map_dir), args.random_k, args.seed)
    default_maps = [
        Path("src/mappings/identity.json"),
        Path("src/mappings/medium_compression1.json"),
        Path("src/mappings/strong_9.json"),
    ]
    map_paths = [Path(path) for path in args.mapping_file] if args.mapping_file else default_maps
    map_paths.extend(generated_maps)
    examples = load_examples(Path(args.test_file), args.max_examples)
    summaries: List[Dict[str, Any]] = []
    records: List[Dict[str, Any]] = []
    for path in map_paths:
        summary, map_records = evaluate_mapping(path, examples, args.beam_width)
        summaries.append(summary)
        records.extend(map_records)
    result = {
        "command": " ".join(sys.argv),
        "test_file": args.test_file,
        "test_file_sha256": sha256_file(Path(args.test_file)),
        "n_examples": len(examples),
        "beam_width": args.beam_width,
        "generated_maps": [str(path) for path in generated_maps],
        "summary": summaries,
        "records": records,
        "notes": [
            "Transcript-only recoverability landscape; no neural recognizability claim.",
            "Random maps are deterministic and saved under generated-map-dir.",
            "Baseline landscape uses no LLM calls.",
        ],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    write_csv(Path(args.csv_out), summaries)
    print(json.dumps({"out": str(out_path), "csv_out": args.csv_out, "summary_rows": len(summaries)}, indent=2))


if __name__ == "__main__":
    main()
