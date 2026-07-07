#!/usr/bin/env python
"""Compare recovery routes for compressed-token decoding."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from collections import defaultdict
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

import run_recoverability_landscape as landscape  # noqa: E402
import run_stage_ablation as stages  # noqa: E402


ROUTES = [
    ("R1", "token_to_1best_phoneme_to_text"),
    ("R2", "token_to_phoneme_lattice_to_word_lattice"),
    ("R3", "token_to_direct_word_lattice"),
    ("R4", "token_to_direct_llm_generation"),
    ("R5", "token_to_word_lattice_llm_rerank"),
    ("R6", "token_to_word_lattice_kenlm_llm_rrf"),
]


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s']", "", text)
    return " ".join(text.split())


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


def phoneme_to_word_index(processor: BeamSearchVisemeProcessor) -> Dict[Tuple[str, ...], List[str]]:
    out: Dict[Tuple[str, ...], List[str]] = defaultdict(list)
    for word, pronunciations in processor.pronouncing_dict.items():
        for pron in pronunciations:
            key = tuple(p.strip("0123456789") for p in pron)
            out[key].append(word)
            break
    for key in out:
        out[key] = sorted(set(out[key]), key=lambda w: (-processor.word_frequencies.get(w, 1e-10), w))
    return out


def token_to_first_phoneme_lookup(processor: BeamSearchVisemeProcessor) -> Dict[str, str]:
    by_token: Dict[str, List[str]] = defaultdict(list)
    for phoneme, token in processor.viseme_map.items():
        by_token[token].append(phoneme)
    return {token: sorted(phonemes)[0] for token, phonemes in by_token.items()}


def source_word_to_tokens(processor: BeamSearchVisemeProcessor, word: str) -> List[str]:
    pronunciations = processor.word_to_phonemes(word)
    if not pronunciations:
        return [word]
    return processor.phonemes_to_visemes(pronunciations[0])


def oracle_metrics(reference: str, candidates: Sequence[Tuple[str, float]], k: int) -> Dict[str, Any]:
    top = candidates[:k]
    if not top:
        return {"wer": 1.0, "retained": False, "rank": None}
    norm_ref = normalize_text(reference)
    rank: Optional[int] = None
    for idx, (text, _score) in enumerate(top, 1):
        if normalize_text(text) == norm_ref:
            rank = idx
            break
    return {
        "wer": min(wer(reference, text) for text, _score in top),
        "retained": rank is not None,
        "rank": rank,
    }


def make_record(
    example: Dict[str, str],
    mapping: str,
    route_id: str,
    route_name: str,
    route_status: str,
    selected_hyp: str,
    candidate_count: int,
    latency_sec: float,
    oracle_30: Dict[str, Any],
    oracle_100: Dict[str, Any],
    llm_calls: int = 0,
    note: str = "",
) -> Dict[str, Any]:
    return {
        "uid": example["uid"],
        "source": example["source"],
        "mapping": mapping,
        "route_id": route_id,
        "route_name": route_name,
        "route_status": route_status,
        "reference": example["text"],
        "selected_hyp": selected_hyp,
        "SeqAcc": seq_acc(example["text"], selected_hyp),
        "WER": wer(example["text"], selected_hyp),
        "CER": cer(example["text"], selected_hyp),
        "Oracle@30_WER": oracle_30["wer"],
        "Oracle@30_retained": oracle_30["retained"],
        "Oracle@30_rank": oracle_30["rank"],
        "Oracle@100_WER": oracle_100["wer"],
        "Oracle@100_retained": oracle_100["retained"],
        "Oracle@100_rank": oracle_100["rank"],
        "candidate_count": candidate_count,
        "latency_sec": latency_sec,
        "LLM_calls": llm_calls,
        "note": note,
    }


def evaluate_r1(processor: BeamSearchVisemeProcessor, mapping: str, example: Dict[str, str]) -> Dict[str, Any]:
    start = time.perf_counter()
    token_to_phoneme = token_to_first_phoneme_lookup(processor)
    by_phonemes = phoneme_to_word_index(processor)
    out_words = []
    for word in normalize_text(example["text"]).split():
        tokens = source_word_to_tokens(processor, word)
        phonemes = tuple(token_to_phoneme.get(token, token) for token in tokens)
        candidates = by_phonemes.get(phonemes)
        out_words.append(candidates[0] if candidates else "_".join(phonemes).lower())
    selected = " ".join(out_words)
    latency = time.perf_counter() - start
    single = [(selected, 0.0)]
    oracle = oracle_metrics(example["text"], single, 1)
    return make_record(example, mapping, "R1", "token_to_1best_phoneme_to_text", "run", selected, 1, latency, oracle, oracle)


def evaluate_r2(processor: BeamSearchVisemeProcessor, mapping: str, example: Dict[str, str]) -> Dict[str, Any]:
    start = time.perf_counter()
    words = normalize_text(example["text"]).split()
    per_word = [stages.word_candidates(processor, word) for word in words]
    selected = " ".join(candidates[0] if candidates else word for word, candidates in zip(words, per_word))
    candidate_count = stages.safe_product([len(candidates) for candidates in per_word])
    retained = all(word in candidates for word, candidates in zip(words, per_word))
    latency = time.perf_counter() - start
    oracle_wer = 0.0 if retained else wer(example["text"], selected)
    oracle = {"wer": oracle_wer, "retained": retained, "rank": 1 if seq_acc(example["text"], selected) else None}
    return make_record(
        example,
        mapping,
        "R2",
        "token_to_phoneme_lattice_to_word_lattice",
        "run",
        selected,
        candidate_count,
        latency,
        oracle,
        oracle,
        note="Oracle is computed by per-position retention because full lattice enumeration is capped in smoke.",
    )


def evaluate_r3(processor: BeamSearchVisemeProcessor, mapping: str, example: Dict[str, str], beam_width: int) -> Dict[str, Any]:
    start = time.perf_counter()
    candidates = processor.process_sentence(example["text"])
    latency = time.perf_counter() - start
    selected = candidates[0][0] if candidates else ""
    return make_record(
        example,
        mapping,
        "R3",
        "token_to_direct_word_lattice",
        "run",
        selected,
        len(candidates),
        latency,
        oracle_metrics(example["text"], candidates, min(30, beam_width)),
        oracle_metrics(example["text"], candidates, min(100, beam_width)),
    )


def evaluate_routes(mapping_path: Path, examples: Sequence[Dict[str, str]], beam_width: int) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    mapping_data = landscape.load_mapping(mapping_path)
    mapping = mapping_data.get("metadata", {}).get("map_id", mapping_path.stem)
    processor = BeamSearchVisemeProcessor(beam_width=beam_width, mapping_file=str(mapping_path))
    records: List[Dict[str, Any]] = []
    for example in examples:
        records.append(evaluate_r1(processor, mapping, example))
        records.append(evaluate_r2(processor, mapping, example))
        records.append(evaluate_r3(processor, mapping, example, beam_width))
        prior = records[-1]
        for route_id, route_name in ROUTES[3:]:
            records.append(
                make_record(
                    example,
                    mapping,
                    route_id,
                    route_name,
                    "not_run_unconfigured",
                    prior["selected_hyp"],
                    prior["candidate_count"],
                    0.0,
                    {"wer": prior["Oracle@30_WER"], "retained": prior["Oracle@30_retained"], "rank": prior["Oracle@30_rank"]},
                    {"wer": prior["Oracle@100_WER"], "retained": prior["Oracle@100_retained"], "rank": prior["Oracle@100_rank"]},
                    llm_calls=0,
                    note="LLM/RRF route disabled in default smoke to avoid unconstrained or paid generation.",
                )
            )
    meta = {
        "mapping": mapping,
        "mapping_file": str(mapping_path),
        "mapping_sha256": landscape.sha256_file(mapping_path),
        "K": landscape.count_tokens(mapping_data),
    }
    return records, meta


def summarize(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in records:
        grouped[(row["mapping"], row["route_id"], row["route_name"])].append(row)
    out = []
    for (mapping, route_id, route_name), rows in sorted(grouped.items()):
        out.append(
            {
                "mapping": mapping,
                "route_id": route_id,
                "route_name": route_name,
                "route_status": rows[0]["route_status"],
                "n": len(rows),
                "SeqAcc": mean(1.0 if row["SeqAcc"] else 0.0 for row in rows),
                "WER": mean(row["WER"] for row in rows),
                "CER": mean(row["CER"] for row in rows),
                "Oracle@30_WER": mean(row["Oracle@30_WER"] for row in rows),
                "Oracle@30_retained": mean(1.0 if row["Oracle@30_retained"] else 0.0 for row in rows),
                "Oracle@100_WER": mean(row["Oracle@100_WER"] for row in rows),
                "Oracle@100_retained": mean(1.0 if row["Oracle@100_retained"] else 0.0 for row in rows),
                "candidate_count": mean(row["candidate_count"] for row in rows),
                "latency_sec": mean(row["latency_sec"] for row in rows),
                "LLM_calls": sum(row["LLM_calls"] for row in rows),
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


def write_report(path: Path, summary: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    by_mapping: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for row in summary:
        by_mapping[row["mapping"]][row["route_id"]] = row
    lines = [
        "# Route Ablation Smoke Report",
        "",
        "This smoke compares whether collapsing compressed tokens to a 1-best phoneme path is an early bottleneck.",
        "",
    ]
    for mapping, routes in sorted(by_mapping.items()):
        r1 = routes.get("R1")
        r3 = routes.get("R3")
        if not r1 or not r3:
            continue
        delta = float(r1["WER"]) - float(r3["WER"])
        lines.append(f"## {mapping}")
        lines.append("")
        lines.append(f"- R1 WER: {float(r1['WER']):.4f}")
        lines.append(f"- R3 WER: {float(r3['WER']):.4f}")
        lines.append(f"- R1 minus R3 WER: {delta:.4f}")
        lines.append(f"- Interpretation: {'1-best phoneme collapse is worse in this smoke.' if delta > 0 else 'No R1 penalty observed in this smoke.'}")
        lines.append("")
    lines.append("LLM/RRF routes are marked `not_run_unconfigured` because default verification must avoid unconstrained or paid LLM generation.")
    path.write_text("\n".join(lines))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test-file", default="data/train.txt")
    ap.add_argument("--max-examples", type=int, default=3)
    ap.add_argument("--beam-width", type=int, default=100)
    ap.add_argument("--mapping-file", action="append", default=[])
    ap.add_argument("--out", default="experiments/route_ablation/smoke/results.json")
    ap.add_argument("--summary-csv", default="experiments/route_ablation/smoke/route_summary.csv")
    ap.add_argument("--records-csv", default="experiments/route_ablation/smoke/route_records.csv")
    ap.add_argument("--report", default="experiments/route_ablation/smoke/report.md")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    map_paths = [Path(path) for path in args.mapping_file] or [
        Path("src/mappings/identity.json"),
        Path("src/mappings/medium_compression1.json"),
    ]
    examples = landscape.load_examples(Path(args.test_file), args.max_examples)
    all_records: List[Dict[str, Any]] = []
    metas = []
    for path in map_paths:
        records, meta = evaluate_routes(path, examples, args.beam_width)
        all_records.extend(records)
        metas.append(meta)
    summary = summarize(all_records)
    result = {
        "command": " ".join(sys.argv),
        "test_file": args.test_file,
        "test_file_sha256": landscape.sha256_file(Path(args.test_file)),
        "n_examples": len(examples),
        "mappings": metas,
        "routes": [{"route_id": route_id, "route_name": route_name} for route_id, route_name in ROUTES],
        "summary": summary,
        "records": all_records,
        "notes": [
            "R1 approximates token->1-best phoneme collapse by choosing the first phoneme in each token group.",
            "R2 reports per-position lattice retention without enumerating the full Cartesian product.",
            "R4-R6 are disabled in smoke to avoid unconstrained or paid LLM generation.",
        ],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    write_csv(Path(args.summary_csv), summary)
    write_csv(Path(args.records_csv), all_records)
    write_report(Path(args.report), summary)
    print(json.dumps({"out": str(out_path), "summary_rows": len(summary), "records": len(all_records)}, indent=2))


if __name__ == "__main__":
    main()
