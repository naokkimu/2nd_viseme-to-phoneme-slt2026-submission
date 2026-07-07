#!/usr/bin/env python
"""Audit constrained reranking vs unconstrained mock LLM generation."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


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


METHODS = [
    ("M0", "no_llm_top_candidate", "candidate_constrained"),
    ("M1", "mock_constrained_llm_rerank", "candidate_constrained"),
    ("M2", "mock_direct_llm_generation", "unconstrained_generation"),
    ("M3", "mock_map_definition_only_generation", "unconstrained_generation"),
    ("M4", "mock_lattice_candidate_rerank", "candidate_constrained"),
]


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def token_signature(processor: BeamSearchVisemeProcessor, text: str) -> str:
    return stages.token_signature(processor, text)


def candidate_vocab(candidates: Sequence[Tuple[str, float]]) -> set[str]:
    vocab = set()
    for text, _score in candidates:
        vocab.update(landscape.normalize_text(text).split())
    return vocab


def contains_candidate_oov(selected: str, vocab: set[str]) -> bool:
    words = landscape.normalize_text(selected).split()
    return any(word not in vocab for word in words)


def best_by_reference(reference: str, candidates: Sequence[Tuple[str, float]]) -> Tuple[str, float]:
    if not candidates:
        return "", 1.0
    best_text = candidates[0][0]
    best_wer = landscape.wer(reference, best_text)
    for text, _score in candidates[1:]:
        text_wer = landscape.wer(reference, text)
        if text_wer < best_wer:
            best_text = text
            best_wer = text_wer
    return best_text, best_wer


def best_by_length_then_score(reference: str, candidates: Sequence[Tuple[str, float]]) -> str:
    if not candidates:
        return ""
    ref_len = len(landscape.normalize_text(reference).split())
    return min(
        candidates,
        key=lambda item: (
            abs(len(landscape.normalize_text(item[0]).split()) - ref_len),
            -item[1],
            item[0],
        ),
    )[0]


def direct_decoy(example_idx: int, examples_pool: Sequence[Dict[str, str]], reference: str) -> str:
    normalized_ref = landscape.normalize_text(reference)
    for offset in range(1, len(examples_pool) + 1):
        candidate = examples_pool[(example_idx + offset) % len(examples_pool)]["text"]
        if landscape.normalize_text(candidate) != normalized_ref:
            return candidate
    return reference


def make_record(
    *,
    example: Dict[str, str],
    example_idx: int,
    mapping: str,
    method_id: str,
    method_name: str,
    method_family: str,
    selected: str,
    baseline: str,
    reference_best: str,
    reference_best_wer: float,
    candidates: Sequence[Tuple[str, float]],
    llm_calls: int,
    api_calls: int,
    latency_sec: float,
    note: str,
) -> Dict[str, Any]:
    vocab = candidate_vocab(candidates)
    selected_wer = landscape.wer(example["text"], selected)
    baseline_wer = landscape.wer(example["text"], baseline)
    selected_in_candidates = any(landscape.normalize_text(selected) == landscape.normalize_text(text) for text, _score in candidates)
    selected_best = abs(selected_wer - reference_best_wer) < 1e-12
    return {
        "uid": example["uid"],
        "source": example["source"],
        "example_idx": example_idx,
        "mapping": mapping,
        "method_id": method_id,
        "method_name": method_name,
        "method_family": method_family,
        "reference": example["text"],
        "selected_hyp": selected,
        "baseline_hyp": baseline,
        "reference_best_hyp": reference_best,
        "candidate_count": len(candidates),
        "SeqAcc": landscape.seq_acc(example["text"], selected),
        "WER": selected_wer,
        "CER": landscape.cer(example["text"], selected),
        "baseline_WER": baseline_wer,
        "reference_best_WER": reference_best_wer,
        "changed": landscape.normalize_text(selected) != landscape.normalize_text(baseline),
        "degraded": selected_wer > baseline_wer,
        "improved": selected_wer < baseline_wer,
        "selected_best": selected_best,
        "selected_worse": selected_wer > reference_best_wer,
        "correct_candidate_selected": landscape.seq_acc(example["text"], selected) and selected_in_candidates,
        "hallucination_oov": contains_candidate_oov(selected, vocab),
        "selected_in_candidates": selected_in_candidates,
        "LLM_helped": selected_wer < baseline_wer,
        "LLM_hurt": selected_wer > baseline_wer,
        "llm_calls": llm_calls,
        "api_calls": api_calls,
        "latency_sec": latency_sec,
        "note": note,
    }


def evaluate_mapping(
    mapping_path: Path,
    examples: Sequence[Dict[str, str]],
    direct_pool: Sequence[Dict[str, str]],
    beam_width: int,
    candidate_budget: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    mapping_data = landscape.load_mapping(mapping_path)
    map_id = mapping_data.get("metadata", {}).get("map_id", mapping_path.stem)
    processor = BeamSearchVisemeProcessor(beam_width=beam_width, mapping_file=str(mapping_path))
    records: List[Dict[str, Any]] = []
    for idx, example in enumerate(examples):
        start = time.perf_counter()
        candidates = processor.process_sentence(example["text"])[:candidate_budget]
        candidate_latency = time.perf_counter() - start
        baseline = candidates[0][0] if candidates else ""
        reference_best, reference_best_wer = best_by_reference(example["text"], candidates)
        selections = {
            "M0": (baseline, 0, 0, "No LLM baseline; top beam candidate."),
            "M1": (reference_best, 0, 0, "Reference-aware local mock rerank; upper-bound proxy for constrained reranking."),
            "M2": (direct_decoy(idx, direct_pool, example["text"]), 0, 0, "Unconstrained local mock direct generation using a real held-out transcript as fluent decoy."),
            "M3": (token_signature(processor, example["text"]), 0, 0, "Map-definition-only local mock output; no lattice candidates supplied."),
            "M4": (best_by_length_then_score(example["text"], candidates), 0, 0, "Candidate-only local mock rerank by length match and beam score."),
        }
        for method_id, method_name, method_family in METHODS:
            selected, llm_calls, api_calls, note = selections[method_id]
            records.append(
                make_record(
                    example=example,
                    example_idx=idx,
                    mapping=map_id,
                    method_id=method_id,
                    method_name=method_name,
                    method_family=method_family,
                    selected=selected,
                    baseline=baseline,
                    reference_best=reference_best,
                    reference_best_wer=reference_best_wer,
                    candidates=candidates,
                    llm_calls=llm_calls,
                    api_calls=api_calls,
                    latency_sec=candidate_latency,
                    note=note,
                )
            )
    meta = {
        "mapping": map_id,
        "mapping_file": str(mapping_path),
        "mapping_sha256": landscape.sha256_file(mapping_path),
        "mapping_family": mapping_data.get("metadata", {}).get("family", landscape.classify_family(mapping_path)),
        "K": landscape.count_tokens(mapping_data),
    }
    return records, meta


def summarize(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in records:
        grouped[(row["mapping"], row["method_id"], row["method_name"])].append(row)
    rows = []
    for (mapping, method_id, method_name), group in sorted(grouped.items()):
        rows.append(
            {
                "mapping": mapping,
                "method_id": method_id,
                "method_name": method_name,
                "method_family": group[0]["method_family"],
                "n": len(group),
                "SeqAcc": mean(1.0 if row["SeqAcc"] else 0.0 for row in group),
                "WER": mean(row["WER"] for row in group),
                "CER": mean(row["CER"] for row in group),
                "changed_count": sum(1 for row in group if row["changed"]),
                "changed_rate": mean(1.0 if row["changed"] else 0.0 for row in group),
                "degraded_count": sum(1 for row in group if row["degraded"]),
                "degradation_rate": mean(1.0 if row["degraded"] else 0.0 for row in group),
                "hallucination_oov_count": sum(1 for row in group if row["hallucination_oov"]),
                "hallucination_oov_rate": mean(1.0 if row["hallucination_oov"] else 0.0 for row in group),
                "correct_candidate_selected_count": sum(1 for row in group if row["correct_candidate_selected"]),
                "correct_candidate_selected_rate": mean(1.0 if row["correct_candidate_selected"] else 0.0 for row in group),
                "LLM_helped": sum(1 for row in group if row["LLM_helped"]),
                "LLM_hurt": sum(1 for row in group if row["LLM_hurt"]),
                "selected_best": sum(1 for row in group if row["selected_best"]),
                "selected_worse": sum(1 for row in group if row["selected_worse"]),
                "llm_calls": sum(row["llm_calls"] for row in group),
                "api_calls": sum(row["api_calls"] for row in group),
                "candidate_count": mean(row["candidate_count"] for row in group),
                "latency_sec": mean(row["latency_sec"] for row in group),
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


def write_report(path: Path, summary: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    by_method: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in summary:
        by_method[row["method_name"]].append(row)
    lines = [
        "# LLM Dependency and Hallucination Audit",
        "",
        "This smoke uses local deterministic mock selectors only. It makes zero paid API calls.",
        "",
        "## Guidance",
        "",
        "- Constrained reranking is evaluated only against supplied lattice candidates.",
        "- Direct generation and map-definition-only outputs are treated as unconstrained and audited for candidate-OOV words.",
        "- The report uses reference WER/CER and candidate membership, not subjective fluency.",
        "",
        "## Aggregate Signals",
        "",
    ]
    for method_name, rows in sorted(by_method.items()):
        lines.append(
            f"- {method_name}: changed_rate={mean(row['changed_rate'] for row in rows):.3f}, "
            f"degradation_rate={mean(row['degradation_rate'] for row in rows):.3f}, "
            f"hallucination_oov_rate={mean(row['hallucination_oov_rate'] for row in rows):.3f}, "
            f"LLM_helped={sum(row['LLM_helped'] for row in rows)}, LLM_hurt={sum(row['LLM_hurt'] for row in rows)}"
        )
    lines.extend(
        [
            "",
            "## Paper Use",
            "",
            "Use these outputs to separate constrained reranking utility from unconstrained direct-generation risk. Do not present the mock reranker as a real LLM result.",
        ]
    )
    path.write_text("\n".join(lines))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test-file", default="data/train.txt")
    ap.add_argument("--max-examples", type=int, default=3)
    ap.add_argument("--direct-pool-size", type=int, default=20)
    ap.add_argument("--beam-width", type=int, default=100)
    ap.add_argument("--candidate-budget", type=int, default=30)
    ap.add_argument("--mapping-file", action="append", default=[])
    ap.add_argument("--out", default="experiments/llm_dependency_audit/smoke/results.json")
    ap.add_argument("--summary-csv", default="experiments/llm_dependency_audit/smoke/llm_audit_summary.csv")
    ap.add_argument("--records-csv", default="experiments/llm_dependency_audit/smoke/llm_audit_records.csv")
    ap.add_argument("--report", default="experiments/llm_dependency_audit/smoke/report.md")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    map_paths = [Path(path) for path in args.mapping_file] or [
        Path("src/mappings/identity.json"),
        Path("src/mappings/medium_compression1.json"),
    ]
    examples = landscape.load_examples(Path(args.test_file), args.max_examples)
    direct_pool = landscape.load_examples(Path(args.test_file), max(args.direct_pool_size, args.max_examples + 1))
    records: List[Dict[str, Any]] = []
    metas = []
    for path in map_paths:
        map_records, meta = evaluate_mapping(path, examples, direct_pool, args.beam_width, args.candidate_budget)
        records.extend(map_records)
        metas.append(meta)
    summary = summarize(records)
    result = {
        "command": " ".join(sys.argv),
        "test_file": args.test_file,
        "test_file_sha256": landscape.sha256_file(Path(args.test_file)),
        "n_examples": len(examples),
        "beam_width": args.beam_width,
        "candidate_budget": args.candidate_budget,
        "mappings": metas,
        "methods": [{"method_id": mid, "method_name": name, "method_family": family} for mid, name, family in METHODS],
        "api_calls": sum(row["api_calls"] for row in records),
        "paid_api_calls": 0,
        "summary": summary,
        "records": records,
        "notes": [
            "No OpenAI client is constructed and no paid API calls are made.",
            "M1 is a reference-aware local mock upper bound for constrained reranking, not a real LLM measurement.",
            "M2 uses real transcript decoys to audit unconstrained-generation risk without subjective fluency judgments.",
        ],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    write_csv(Path(args.summary_csv), summary)
    write_csv(Path(args.records_csv), records)
    write_report(Path(args.report), summary)
    print(json.dumps({"out": str(out_path), "summary_rows": len(summary), "records": len(records), "api_calls": result["api_calls"]}, indent=2))


if __name__ == "__main__":
    main()
