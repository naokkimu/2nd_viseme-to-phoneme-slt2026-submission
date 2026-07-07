#!/usr/bin/env python
"""Sweep candidate budgets and beam widths for recoverability/cost tradeoffs."""

from __future__ import annotations

import argparse
import csv
import json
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
import run_stage_ablation as stages  # noqa: E402


TOTAL_PHONEMES = 39


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def parse_int_list(raw: str) -> List[int]:
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def default_map_paths() -> List[Path]:
    candidates = [
        Path("src/mappings/identity.json"),
        Path("src/mappings/medium_compression1.json"),
        Path("src/mappings/optimized_weird/lexicon_optimized_weird_k8.json"),
        Path("src/mappings/random_distribution/random_balanced_k8_seed7.json"),
        Path("src/mappings/adversarial/lexical_adversarial_k8.json"),
    ]
    return [path for path in candidates if path.exists()]


def lattice_size(processor: BeamSearchVisemeProcessor, text: str) -> int:
    words = landscape.normalize_text(text).split()
    counts = [len(stages.word_candidates(processor, word)) for word in words]
    return stages.safe_product(counts)


def oracle_at_budget(reference: str, candidates: Sequence[Tuple[str, float]], budget: int) -> Dict[str, Any]:
    top = candidates[:budget]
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
    beam_width: int,
    nbest_budget: int,
    llm_rerank_budget: int,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    mapping = landscape.load_mapping(mapping_path)
    map_id = mapping.get("metadata", {}).get("map_id", mapping_path.stem)
    family = mapping.get("metadata", {}).get("family", landscape.classify_family(mapping_path))
    k = landscape.count_tokens(mapping)
    processor = BeamSearchVisemeProcessor(beam_width=beam_width, mapping_file=str(mapping_path))
    records: List[Dict[str, Any]] = []
    for example in examples:
        start = time.perf_counter()
        candidates = processor.process_sentence(example["text"])
        latency_sec = time.perf_counter() - start
        selected = candidates[0][0] if candidates else ""
        budget_candidates = candidates[:nbest_budget]
        oracle = oracle_at_budget(example["text"], candidates, nbest_budget)
        lattice = lattice_size(processor, example["text"])
        effective_llm_budget = min(llm_rerank_budget, len(budget_candidates))
        llm_calls = 0 if llm_rerank_budget == 0 else effective_llm_budget
        records.append(
            {
                "uid": example["uid"],
                "source": example["source"],
                "mapping": map_id,
                "mapping_family": family,
                "K": k,
                "compression_rate": 1.0 - (k / TOTAL_PHONEMES),
                "beam_width": beam_width,
                "nbest_budget": nbest_budget,
                "llm_rerank_budget": llm_rerank_budget,
                "llm_rerank_status": "disabled" if llm_rerank_budget == 0 else "candidate_limited_proxy",
                "reference": example["text"],
                "selected_hyp": selected,
                "SeqAcc": landscape.seq_acc(example["text"], selected),
                "WER": landscape.wer(example["text"], selected),
                "CER": landscape.cer(example["text"], selected),
                "Oracle@budget_WER": oracle["wer"],
                "Oracle@budget_retained": oracle["retained"],
                "Oracle@budget_rank": oracle["rank"],
                "candidate_count": len(candidates),
                "budgeted_candidate_count": len(budget_candidates),
                "lattice_size": lattice,
                "latency_sec": latency_sec,
                "latency_cost_proxy": latency_sec,
                "llm_calls": llm_calls,
                "cost_proxy": latency_sec + (0.001 * len(budget_candidates)) + (0.01 * llm_calls),
            }
        )
    summary = summarize_records(records)[0]
    summary.update(
        {
            "mapping_file": str(mapping_path),
            "mapping_sha256": landscape.sha256_file(mapping_path),
        }
    )
    return summary, records


def summarize_records(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, int, int, int], List[Dict[str, Any]]] = defaultdict(list)
    for row in records:
        grouped[(row["mapping"], row["beam_width"], row["nbest_budget"], row["llm_rerank_budget"])].append(row)
    out = []
    for (mapping, beam_width, nbest_budget, llm_rerank_budget), rows in sorted(grouped.items()):
        first = rows[0]
        out.append(
            {
                "mapping": mapping,
                "mapping_family": first["mapping_family"],
                "K": first["K"],
                "compression_rate": first["compression_rate"],
                "beam_width": beam_width,
                "nbest_budget": nbest_budget,
                "llm_rerank_budget": llm_rerank_budget,
                "llm_rerank_status": first["llm_rerank_status"],
                "n": len(rows),
                "SeqAcc": mean(1.0 if row["SeqAcc"] else 0.0 for row in rows),
                "WER": mean(row["WER"] for row in rows),
                "CER": mean(row["CER"] for row in rows),
                "Oracle@budget_WER": mean(row["Oracle@budget_WER"] for row in rows),
                "Oracle@budget_retained": mean(1.0 if row["Oracle@budget_retained"] else 0.0 for row in rows),
                "candidate_count": mean(row["candidate_count"] for row in rows),
                "budgeted_candidate_count": mean(row["budgeted_candidate_count"] for row in rows),
                "lattice_size": mean(row["lattice_size"] for row in rows),
                "latency_sec": mean(row["latency_sec"] for row in rows),
                "latency_cost_proxy": mean(row["latency_cost_proxy"] for row in rows),
                "llm_calls": sum(row["llm_calls"] for row in rows),
                "cost_proxy": mean(row["cost_proxy"] for row in rows),
            }
        )
    return out


def frontier_rows(summary: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in summary:
        grouped[row["mapping"]].append(row)
    for mapping, rows in sorted(grouped.items()):
        best_oracle = min(row["Oracle@budget_WER"] for row in rows)
        best_cost = min(row["cost_proxy"] for row in rows if row["Oracle@budget_WER"] == best_oracle)
        for row in sorted(rows, key=lambda r: (r["cost_proxy"], r["Oracle@budget_WER"])):
            dominated = any(
                other["cost_proxy"] <= row["cost_proxy"]
                and other["Oracle@budget_WER"] <= row["Oracle@budget_WER"]
                and (
                    other["cost_proxy"] < row["cost_proxy"]
                    or other["Oracle@budget_WER"] < row["Oracle@budget_WER"]
                )
                for other in rows
            )
            out.append(
                {
                    **row,
                    "frontier_status": "dominated" if dominated else "frontier",
                    "best_observed_oracle_WER": best_oracle,
                    "best_observed_cost_proxy": best_cost,
                    "recoverable_only_at_high_budget": row["Oracle@budget_WER"] == best_oracle and row["cost_proxy"] > best_cost * 1.5,
                }
            )
    return out


def impractical_map_notes(frontier: Sequence[Dict[str, Any]]) -> List[str]:
    notes = []
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in frontier:
        grouped[row["mapping"]].append(row)
    for mapping, rows in sorted(grouped.items()):
        best = min(rows, key=lambda r: (r["Oracle@budget_WER"], r["cost_proxy"]))
        cheapest = min(rows, key=lambda r: r["cost_proxy"])
        if best["Oracle@budget_WER"] < cheapest["Oracle@budget_WER"] and best["cost_proxy"] > cheapest["cost_proxy"] * 1.5:
            notes.append(
                f"{mapping}: oracle improves only at a higher cost proxy "
                f"({cheapest['Oracle@budget_WER']:.4f} -> {best['Oracle@budget_WER']:.4f})."
            )
        elif best["lattice_size"] >= 10**12:
            notes.append(f"{mapping}: lattice reaches the smoke cap, so theoretical recovery may be impractical.")
    return notes


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, summary: Sequence[Dict[str, Any]], frontier: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    notes = impractical_map_notes(frontier)
    lines = [
        "# Candidate Budget and Latency Smoke Report",
        "",
        "This smoke separates recoverability from practical candidate and latency budgets.",
        "",
        "## Impractical Recovery Signals",
        "",
    ]
    if notes:
        lines.extend(f"- {note}" for note in notes)
    else:
        lines.append("- No map in this smoke required a clearly higher cost proxy to reach its best observed oracle WER.")
    lines.extend(["", "## Best Observed Settings", ""])
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in summary:
        grouped[row["mapping"]].append(row)
    for mapping, rows in sorted(grouped.items()):
        best = min(rows, key=lambda r: (r["Oracle@budget_WER"], r["cost_proxy"]))
        lines.append(
            f"- {mapping}: Oracle@budget_WER={best['Oracle@budget_WER']:.4f}, "
            f"WER={best['WER']:.4f}, beam={best['beam_width']}, nbest={best['nbest_budget']}, "
            f"latency={best['latency_sec']:.4f}s, cost_proxy={best['cost_proxy']:.4f}"
        )
    lines.extend(
        [
            "",
            "LLM rerank budgets are disabled by default in verification runs; nonzero values are recorded only as constrained candidate-cost proxies.",
        ]
    )
    path.write_text("\n".join(lines))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test-file", default="data/train.txt")
    ap.add_argument("--max-examples", type=int, default=3)
    ap.add_argument("--beam-widths", default="30,100")
    ap.add_argument("--nbest-budgets", default="10,30,100,300,1000")
    ap.add_argument("--llm-rerank-budgets", default="0")
    ap.add_argument("--mapping-file", action="append", default=[])
    ap.add_argument("--out", default="experiments/budget_sweep/smoke/results.json")
    ap.add_argument("--summary-csv", default="experiments/budget_sweep/smoke/budget_summary.csv")
    ap.add_argument("--records-csv", default="experiments/budget_sweep/smoke/budget_records.csv")
    ap.add_argument("--frontier-csv", default="experiments/budget_sweep/smoke/frontier.csv")
    ap.add_argument("--report", default="experiments/budget_sweep/smoke/report.md")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    map_paths = [Path(path) for path in args.mapping_file] or default_map_paths()
    examples = landscape.load_examples(Path(args.test_file), args.max_examples)
    beam_widths = parse_int_list(args.beam_widths)
    nbest_budgets = parse_int_list(args.nbest_budgets)
    llm_budgets = parse_int_list(args.llm_rerank_budgets)
    summaries: List[Dict[str, Any]] = []
    records: List[Dict[str, Any]] = []
    for mapping_path in map_paths:
        for beam_width in beam_widths:
            for nbest_budget in nbest_budgets:
                for llm_budget in llm_budgets:
                    summary, setting_records = evaluate_setting(mapping_path, examples, beam_width, nbest_budget, llm_budget)
                    summaries.append(summary)
                    records.extend(setting_records)
    frontier = frontier_rows(summaries)
    result = {
        "command": " ".join(sys.argv),
        "test_file": args.test_file,
        "test_file_sha256": landscape.sha256_file(Path(args.test_file)),
        "n_examples": len(examples),
        "beam_widths": beam_widths,
        "nbest_budgets": nbest_budgets,
        "llm_rerank_budgets": llm_budgets,
        "mappings": [str(path) for path in map_paths],
        "summary": summaries,
        "frontier": frontier,
        "records": records,
        "notes": [
            "Default smoke runs do not call LLMs.",
            "lattice_size is capped by the stage-ablation safe product to keep smoke artifacts finite.",
            "cost_proxy combines latency, n-best size, and constrained LLM-call count when enabled.",
        ],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    write_csv(Path(args.summary_csv), summaries)
    write_csv(Path(args.records_csv), records)
    write_csv(Path(args.frontier_csv), frontier)
    write_report(Path(args.report), summaries, frontier)
    print(json.dumps({"out": str(out_path), "summary_rows": len(summaries), "records": len(records)}, indent=2))


if __name__ == "__main__":
    main()
