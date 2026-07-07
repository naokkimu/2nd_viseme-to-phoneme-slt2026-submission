#!/usr/bin/env python
"""Aggregate compression/recoverability/cost metrics into a Pareto frontier."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence


TOTAL_PHONEMES = 39


DEFAULT_ARTIFACTS = [
    "experiments/recoverability_landscape/smoke/results.json",
    "experiments/random_map_distribution/smoke/results.json",
    "experiments/optimized_weird/smoke/results.json",
    "experiments/adversarial_maps/smoke/results.json",
    "experiments/route_ablation/smoke/results.json",
    "experiments/budget_sweep/smoke/results.json",
    "experiments/phonology_stress/smoke/results.json",
    "experiments/collision_analysis/smoke/results.json",
]


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def as_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        if isinstance(value, bool):
            return 1.0 if value else 0.0
        number = float(value)
        if math.isnan(number):
            return None
        return number
    except (TypeError, ValueError):
        return None


def as_int(value: Any) -> Optional[int]:
    number = as_float(value)
    return int(number) if number is not None else None


def payload_rows(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    if isinstance(payload.get("summary"), list):
        return list(payload["summary"])
    if isinstance(payload.get("random_map_metrics"), list):
        return list(payload["random_map_metrics"])
    return []


def route_metadata(payload: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for row in payload.get("mappings", []):
        if isinstance(row, dict) and row.get("mapping"):
            out[str(row["mapping"])] = row
    return out


def source_kind(path: Path) -> str:
    parts = path.parts
    if "budget_sweep" in parts:
        return "budget_sweep"
    if "route_ablation" in parts:
        return "route_ablation"
    if "random_map_distribution" in parts:
        return "random_distribution"
    if "recoverability_landscape" in parts:
        return "landscape"
    if "optimized_weird" in parts:
        return "optimized_weird"
    if "adversarial_maps" in parts:
        return "adversarial"
    if "phonology_stress" in parts:
        return "phonology_stress"
    if "collision_analysis" in parts:
        return "collision_analysis"
    return path.parent.name


def infer_family(map_id: str, row: Dict[str, Any]) -> str:
    family = str(row.get("mapping_family", row.get("family", "")))
    if family:
        return family
    if map_id == "identity":
        return "identity"
    if map_id.startswith("random_balanced"):
        return "random_balanced"
    if map_id.startswith("random_unbalanced"):
        return "random_unbalanced"
    if map_id.startswith("lexicon_optimized_weird"):
        return "lexicon_optimized_weird"
    if map_id.startswith("lexical_adversarial"):
        return "lexical_adversarial"
    if map_id.startswith("stress_"):
        return "phonology_stress_test"
    if "compression" in map_id or map_id in {"strong_9", "medium_12", "light_15"}:
        return "designed_compressed"
    return ""


def normalize_row(path: Path, payload: Dict[str, Any], row: Dict[str, Any], idx: int) -> Dict[str, Any]:
    mapping = str(row.get("mapping", row.get("map_id", "")))
    metadata = route_metadata(payload).get(mapping, {})
    status = str(row.get("route_status", row.get("llm_rerank_status", "run")))
    not_run = status.startswith("not_run")
    k = as_int(row.get("K", metadata.get("K")))
    compression_rate = as_float(row.get("compression_rate"))
    if compression_rate is None and k is not None:
        compression_rate = 1.0 - (k / TOTAL_PHONEMES)
    wer = as_float(row.get("WER", row.get("wer")))
    seqacc = as_float(row.get("SeqAcc", row.get("seq_acc")))
    candidate_count = as_float(row.get("candidate_count"))
    lattice_size = as_float(row.get("lattice_size"))
    latency_sec = None if not_run else as_float(row.get("latency_sec"))
    llm_calls = as_int(row.get("LLM_calls", row.get("llm_calls", 0))) or 0
    cost_proxy = None if not_run else as_float(row.get("cost_proxy", row.get("latency_cost_proxy", latency_sec)))
    source = source_kind(path)
    setting_bits = []
    for key in ("route_id", "route_name", "beam_width", "nbest_budget", "llm_rerank_budget", "map_type"):
        if key in row:
            setting_bits.append(f"{key}={row[key]}")
    setting = ";".join(setting_bits) if setting_bits else "default"
    missing = [
        key
        for key, value in {
            "K": k,
            "compression_rate": compression_rate,
            "WER": wer,
            "SeqAcc": seqacc,
            "candidate_count": candidate_count,
            "lattice_size": lattice_size,
            "latency_sec": latency_sec,
            "status": None if not_run else status,
        }.items()
        if value is None
    ]
    return {
        "row_id": f"{source}:{idx:04d}",
        "source_artifact": str(path),
        "source_kind": source,
        "row_status": status,
        "setting": setting,
        "map_id": mapping,
        "mapping_file": row.get("mapping_file", metadata.get("mapping_file", "")),
        "mapping_sha256": row.get("mapping_sha256", metadata.get("mapping_sha256", "")),
        "family": infer_family(mapping, row),
        "K": k,
        "compression_rate": compression_rate,
        "WER": wer,
        "SeqAcc": seqacc,
        "CER": as_float(row.get("CER", row.get("cer"))),
        "Oracle@30_WER": as_float(row.get("Oracle@30_WER")),
        "Oracle@100_WER": as_float(row.get("Oracle@100_WER")),
        "Oracle@budget_WER": as_float(row.get("Oracle@budget_WER")),
        "candidate_count": candidate_count,
        "lattice_size": lattice_size,
        "latency_sec": latency_sec,
        "LLM_calls": llm_calls,
        "cost_proxy": cost_proxy,
        "plot_x_compression_rate": compression_rate,
        "plot_x_K": k,
        "plot_y_WER": wer,
        "plot_y_SeqAcc": seqacc,
        "plot_size_candidate_count": candidate_count,
        "plot_size_lattice_size": lattice_size,
        "plot_color_family": infer_family(mapping, row),
        "plot_shape_llm_calls": "llm" if llm_calls else "no_llm",
        "plot_cost_latency_sec": latency_sec,
        "missing_metrics": ",".join(missing),
    }


def comparable(row: Dict[str, Any]) -> bool:
    return row["compression_rate"] is not None and row["WER"] is not None and row["cost_proxy"] is not None


def dominates(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    if not comparable(a) or not comparable(b):
        return False
    better_or_equal = (
        float(a["compression_rate"]) >= float(b["compression_rate"])
        and float(a["WER"]) <= float(b["WER"])
        and float(a["cost_proxy"]) <= float(b["cost_proxy"])
    )
    strictly_better = (
        float(a["compression_rate"]) > float(b["compression_rate"])
        or float(a["WER"]) < float(b["WER"])
        or float(a["cost_proxy"]) < float(b["cost_proxy"])
    )
    return better_or_equal and strictly_better


def mark_frontier(rows: List[Dict[str, Any]]) -> None:
    for row in rows:
        dominators = [other["row_id"] for other in rows if other is not row and dominates(other, row)]
        row["dominance_scope"] = "compression_WER_cost"
        row["frontier_status"] = "not_comparable_missing_metrics" if not comparable(row) else ("dominated" if dominators else "non_dominated")
        row["dominated_by_count"] = len(dominators)
        row["dominated_by"] = " ".join(dominators[:10])


def best_by_map(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["map_id"], []).append(row)
    out = []
    for map_id, group in sorted(grouped.items()):
        comparable_rows = [row for row in group if comparable(row)]
        if not comparable_rows:
            continue
        best = min(comparable_rows, key=lambda row: (float(row["WER"]), float(row["cost_proxy"]), -float(row["compression_rate"])))
        out.append(
            {
                "map_id": map_id,
                "family": best["family"],
                "K": best["K"],
                "compression_rate": best["compression_rate"],
                "best_WER": best["WER"],
                "best_SeqAcc": best["SeqAcc"],
                "best_candidate_count": best["candidate_count"],
                "best_lattice_size": best["lattice_size"],
                "best_latency_sec": best["latency_sec"],
                "best_cost_proxy": best["cost_proxy"],
                "best_source_kind": best["source_kind"],
                "best_setting": best["setting"],
                "best_frontier_status": best["frontier_status"],
            }
        )
    return out


def summarize(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["family"]), []).append(row)
    out = []
    for family, group in sorted(grouped.items()):
        comparable_rows = [row for row in group if comparable(row)]
        out.append(
            {
                "family": family,
                "rows": len(group),
                "comparable_rows": len(comparable_rows),
                "non_dominated_rows": sum(1 for row in group if row.get("frontier_status") == "non_dominated"),
                "mean_WER": mean(float(row["WER"]) for row in comparable_rows) if comparable_rows else None,
                "mean_compression_rate": mean(float(row["compression_rate"]) for row in comparable_rows) if comparable_rows else None,
                "mean_cost_proxy": mean(float(row["cost_proxy"]) for row in comparable_rows) if comparable_rows else None,
            }
        )
    return out


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, rows: Sequence[Dict[str, Any]], best_rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    non_dominated = [row for row in rows if row.get("frontier_status") == "non_dominated"]
    lines = [
        "# Compression / Recoverability / Cost Pareto Frontier",
        "",
        "This report summarizes compression, recoverability, and practical cost together. It does not select the maximum-accuracy map without cost context.",
        "",
        "## Non-Dominated Rows",
        "",
    ]
    for row in sorted(non_dominated, key=lambda r: (-(r["compression_rate"] or 0), r["WER"] or 999, r["cost_proxy"] or 999))[:15]:
        lines.append(
            f"- {row['map_id']} [{row['source_kind']} {row['setting']}]: "
            f"K={row['K']}, compression={row['compression_rate']:.4f}, "
            f"WER={row['WER']:.4f}, SeqAcc={row['SeqAcc']}, cost={row['cost_proxy']:.4f}, "
            f"candidate_count={row['candidate_count']}, lattice_size={row['lattice_size']}"
        )
    lines.extend(["", "## Best Row Per Map", ""])
    for row in sorted(best_rows, key=lambda r: (r["best_WER"], r["best_cost_proxy"]))[:15]:
        lines.append(
            f"- {row['map_id']} ({row['family']}): WER={row['best_WER']:.4f}, "
            f"compression={row['compression_rate']:.4f}, cost={row['best_cost_proxy']:.4f}, "
            f"status={row['best_frontier_status']}"
        )
    lines.extend(
        [
            "",
            "Missing metrics are preserved in `missing_metrics`; no values are invented.",
        ]
    )
    path.write_text("\n".join(lines))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifact", action="append", default=[])
    ap.add_argument("--out", default="experiments/pareto_frontier/smoke/results.json")
    ap.add_argument("--frontier-csv", default="experiments/pareto_frontier/smoke/frontier.csv")
    ap.add_argument("--best-csv", default="experiments/pareto_frontier/smoke/best_by_map.csv")
    ap.add_argument("--summary-csv", default="experiments/pareto_frontier/smoke/family_summary.csv")
    ap.add_argument("--report", default="experiments/pareto_frontier/smoke/report.md")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    artifacts = [Path(path) for path in (args.artifact or DEFAULT_ARTIFACTS)]
    rows: List[Dict[str, Any]] = []
    loaded = []
    missing_artifacts = []
    for path in artifacts:
        if not path.exists():
            missing_artifacts.append(str(path))
            continue
        payload = json.loads(path.read_text())
        loaded.append(str(path))
        for idx, row in enumerate(payload_rows(payload), 1):
            rows.append(normalize_row(path, payload, row, idx))
    mark_frontier(rows)
    best_rows = best_by_map(rows)
    family_summary = summarize(rows)
    payload = {
        "command": " ".join(sys.argv),
        "loaded_artifacts": loaded,
        "missing_artifacts": missing_artifacts,
        "dominance_objectives": {
            "maximize": ["compression_rate"],
            "minimize": ["WER", "cost_proxy"],
        },
        "frontier_rows": rows,
        "best_by_map": best_rows,
        "family_summary": family_summary,
        "notes": [
            "Rows are artifact-setting level, not necessarily independent experiments.",
            "Missing metrics are marked explicitly; no aggregation invents missing values.",
            "Dominance is evaluated only when compression_rate, WER, and cost_proxy are present.",
        ],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    write_csv(Path(args.frontier_csv), rows)
    write_csv(Path(args.best_csv), best_rows)
    write_csv(Path(args.summary_csv), family_summary)
    write_report(Path(args.report), rows, best_rows)
    print(json.dumps({"out": str(out_path), "rows": len(rows), "best_by_map": len(best_rows), "missing_artifacts": missing_artifacts}, indent=2))


if __name__ == "__main__":
    main()
