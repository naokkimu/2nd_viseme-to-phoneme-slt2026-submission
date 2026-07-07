#!/usr/bin/env python
"""Run a small stage-wise ambiguity recovery ablation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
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


STAGES = [
    ("S0", "token_only"),
    ("S1", "trie_prefix_candidates"),
    ("S2", "dictionary_exact_match"),
    ("S3", "dictionary_unigram"),
    ("S4", "word_ngram_beam"),
    ("S5", "phoneme_phonotactic_lm"),
    ("S6", "llm_rerank"),
    ("S7", "rrf"),
]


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


def safe_product(values: Sequence[int], cap: int = 10**12) -> int:
    product = 1
    for value in values:
        product *= max(1, value)
        if product > cap:
            return cap
    return product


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


def first_pronunciation_tokens(processor: BeamSearchVisemeProcessor, text: str) -> List[str]:
    out: List[str] = []
    for word in normalize_text(text).split():
        pronunciations = processor.word_to_phonemes(word)
        if pronunciations:
            out.extend(p.strip("0123456789") for p in pronunciations[0])
    return out


def per(processor: BeamSearchVisemeProcessor, reference: str, hypothesis: str) -> float:
    ref = first_pronunciation_tokens(processor, reference)
    hyp = first_pronunciation_tokens(processor, hypothesis)
    if not ref:
        return 1.0
    return distance.edit_distance(ref, hyp) / len(ref)


def mapping_id(path: Path) -> str:
    return path.stem


def word_candidates(processor: BeamSearchVisemeProcessor, word: str) -> List[str]:
    return processor._word_position_candidates(word)  # noqa: SLF001 - local experiment script.


def token_signature(processor: BeamSearchVisemeProcessor, text: str) -> str:
    signatures = []
    for word in normalize_text(text).split():
        pronunciations = processor.word_to_phonemes(word)
        if not pronunciations:
            signatures.append(word)
            continue
        signatures.append("".join(processor.phonemes_to_visemes(pronunciations[0])))
    return " ".join(signatures)


def full_oracle_rank(reference: str, candidates: Sequence[Tuple[str, float]]) -> Optional[int]:
    normalized_ref = normalize_text(reference)
    for idx, (text, _score) in enumerate(candidates, 1):
        if normalize_text(text) == normalized_ref:
            return idx
    return None


def make_stage_record(
    *,
    example: Dict[str, str],
    map_id: str,
    stage_id: str,
    stage_name: str,
    stage_status: str,
    candidate_count_before: int,
    candidate_count_after: int,
    oracle_retained: bool,
    oracle_rank: Optional[int],
    selected_hyp: str,
    latency_sec: float,
    llm_calls: int = 0,
) -> Dict[str, Any]:
    return {
        "uid": example["uid"],
        "source": example["source"],
        "mapping": map_id,
        "stage_id": stage_id,
        "stage_name": stage_name,
        "stage_status": stage_status,
        "reference": example["text"],
        "candidate_count_before": candidate_count_before,
        "candidate_count_after": candidate_count_after,
        "oracle_retained": oracle_retained,
        "oracle_rank": oracle_rank,
        "selected_hyp": selected_hyp,
        "seq_acc": seq_acc(example["text"], selected_hyp),
        "wer": wer(example["text"], selected_hyp),
        "cer": cer(example["text"], selected_hyp),
        "latency_sec": latency_sec,
        "llm_calls": llm_calls,
    }


def evaluate_one(
    processor: BeamSearchVisemeProcessor,
    map_id: str,
    example: Dict[str, str],
) -> List[Dict[str, Any]]:
    words = normalize_text(example["text"]).split()
    records: List[Dict[str, Any]] = []

    start = time.perf_counter()
    s0_hyp = token_signature(processor, example["text"])
    records.append(
        make_stage_record(
            example=example,
            map_id=map_id,
            stage_id="S0",
            stage_name="token_only",
            stage_status="run",
            candidate_count_before=1,
            candidate_count_after=1,
            oracle_retained=seq_acc(example["text"], s0_hyp),
            oracle_rank=1 if seq_acc(example["text"], s0_hyp) else None,
            selected_hyp=s0_hyp,
            latency_sec=time.perf_counter() - start,
        )
    )

    start = time.perf_counter()
    per_word_candidates = [word_candidates(processor, word) for word in words]
    candidate_counts = [len(candidates) for candidates in per_word_candidates]
    lattice_count = safe_product(candidate_counts)
    oracle_words_retained = all(word in candidates for word, candidates in zip(words, per_word_candidates))
    s1_hyp = " ".join(candidates[0] if candidates else word for word, candidates in zip(words, per_word_candidates))
    records.append(
        make_stage_record(
            example=example,
            map_id=map_id,
            stage_id="S1",
            stage_name="trie_prefix_candidates",
            stage_status="run",
            candidate_count_before=1,
            candidate_count_after=lattice_count,
            oracle_retained=oracle_words_retained,
            oracle_rank=None,
            selected_hyp=s1_hyp,
            latency_sec=time.perf_counter() - start,
        )
    )

    start = time.perf_counter()
    s2_hyp = " ".join(
        word if word in candidates else (candidates[0] if candidates else word)
        for word, candidates in zip(words, per_word_candidates)
    )
    records.append(
        make_stage_record(
            example=example,
            map_id=map_id,
            stage_id="S2",
            stage_name="dictionary_exact_match",
            stage_status="run",
            candidate_count_before=lattice_count,
            candidate_count_after=lattice_count,
            oracle_retained=oracle_words_retained,
            oracle_rank=1 if seq_acc(example["text"], s2_hyp) else None,
            selected_hyp=s2_hyp,
            latency_sec=time.perf_counter() - start,
        )
    )

    start = time.perf_counter()
    s3_hyp = " ".join(candidates[0] if candidates else word for word, candidates in zip(words, per_word_candidates))
    records.append(
        make_stage_record(
            example=example,
            map_id=map_id,
            stage_id="S3",
            stage_name="dictionary_unigram",
            stage_status="run",
            candidate_count_before=lattice_count,
            candidate_count_after=lattice_count,
            oracle_retained=oracle_words_retained,
            oracle_rank=None,
            selected_hyp=s3_hyp,
            latency_sec=time.perf_counter() - start,
        )
    )

    start = time.perf_counter()
    beam_candidates = processor.process_sentence(example["text"])
    s4_hyp = beam_candidates[0][0] if beam_candidates else ""
    s4_rank = full_oracle_rank(example["text"], beam_candidates)
    records.append(
        make_stage_record(
            example=example,
            map_id=map_id,
            stage_id="S4",
            stage_name="word_ngram_beam",
            stage_status="run",
            candidate_count_before=lattice_count,
            candidate_count_after=len(beam_candidates),
            oracle_retained=s4_rank is not None,
            oracle_rank=s4_rank,
            selected_hyp=s4_hyp,
            latency_sec=time.perf_counter() - start,
        )
    )

    prior = records[-1]
    for stage_id, stage_name in STAGES[5:]:
        records.append(
            make_stage_record(
                example=example,
                map_id=map_id,
                stage_id=stage_id,
                stage_name=stage_name,
                stage_status="not_run_unconfigured",
                candidate_count_before=prior["candidate_count_after"],
                candidate_count_after=prior["candidate_count_after"],
                oracle_retained=prior["oracle_retained"],
                oracle_rank=prior["oracle_rank"],
                selected_hyp=prior["selected_hyp"],
                latency_sec=0.0,
                llm_calls=0,
            )
        )
    return add_derived_metrics(records)


def add_derived_metrics(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    s0_wer = records[0]["wer"]
    prev_wer = records[0]["wer"]
    for record in records:
        record["stage_gain"] = prev_wer - record["wer"]
        record["headroom_recovered"] = ((s0_wer - record["wer"]) / s0_wer) if s0_wer > 0 else 0.0
        record["remaining_ambiguity"] = max(0, record["candidate_count_after"] - 1)
        prev_wer = record["wer"]
    return records


def summarize(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
    for record in records:
        groups.setdefault((record["mapping"], record["stage_id"], record["stage_name"]), []).append(record)
    out = []
    for (map_id, stage_id, stage_name), rows in sorted(groups.items()):
        out.append(
            {
                "mapping": map_id,
                "stage_id": stage_id,
                "stage_name": stage_name,
                "n": len(rows),
                "seq_acc": mean(1.0 if row["seq_acc"] else 0.0 for row in rows),
                "wer": mean(row["wer"] for row in rows),
                "cer": mean(row["cer"] for row in rows),
                "candidate_count_after": mean(row["candidate_count_after"] for row in rows),
                "oracle_retained": mean(1.0 if row["oracle_retained"] else 0.0 for row in rows),
                "latency_sec": mean(row["latency_sec"] for row in rows),
                "llm_calls": sum(row["llm_calls"] for row in rows),
                "stage_gain": mean(row["stage_gain"] for row in rows),
                "headroom_recovered": mean(row["headroom_recovered"] for row in rows),
                "remaining_ambiguity": mean(row["remaining_ambiguity"] for row in rows),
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
    ap.add_argument("--mapping-file", action="append", default=[])
    ap.add_argument("--beam-width", type=int, default=30)
    ap.add_argument("--out", default="experiments/stage_ablation/smoke/results.json")
    ap.add_argument("--csv-out", default="experiments/stage_ablation/smoke/stage_summary.csv")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    mapping_files = args.mapping_file or [
        "src/mappings/identity.json",
        "src/mappings/medium_compression1.json",
    ]
    examples = load_examples(Path(args.test_file), args.max_examples)
    all_records: List[Dict[str, Any]] = []
    mapping_meta = []
    for mapping_file in mapping_files:
        path = Path(mapping_file)
        processor = BeamSearchVisemeProcessor(
            beam_width=args.beam_width,
            mapping_file=str(path),
            exact_topk_K_eval=args.beam_width,
        )
        map_id = mapping_id(path)
        token_set = sorted(set(processor.viseme_map.values()))
        mapping_meta.append(
            {
                "mapping": map_id,
                "mapping_file": str(path),
                "mapping_sha256": sha256_file(path),
                "n_tokens": len(token_set),
            }
        )
        for example in examples:
            all_records.extend(evaluate_one(processor, map_id, example))

    summary = summarize(all_records)
    result = {
        "command": " ".join(sys.argv),
        "test_file": args.test_file,
        "test_file_sha256": sha256_file(Path(args.test_file)),
        "n_examples": len(examples),
        "mappings": mapping_meta,
        "stages": [{"stage_id": stage_id, "stage_name": stage_name} for stage_id, stage_name in STAGES],
        "summary": summary,
        "records": all_records,
        "notes": [
            "S5-S7 are recorded as not_run_unconfigured in this smoke because no phonotactic LM or paid LLM/RRF path is enabled by default.",
            "S2 is a reference-aware diagnostic of dictionary retention, not a deployable decoder stage.",
        ],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    write_csv(Path(args.csv_out), summary)
    print(json.dumps({"out": str(out_path), "csv_out": args.csv_out, "summary_rows": len(summary)}, indent=2))


if __name__ == "__main__":
    main()
