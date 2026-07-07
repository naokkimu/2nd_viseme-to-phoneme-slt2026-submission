#!/usr/bin/env python
"""Audit smoke, expanded, and full evidence coverage for paper-facing claims."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence


PLANNED_RANDOM_K = [4, 6, 8, 10, 12, 15, 20]
PLANNED_NOISE_RATES = [0, 5, 10, 20, 30]
PLANNED_BUDGET_BEAMS = [30, 100]
PLANNED_NBEST_BUDGETS = [10, 30, 100, 300, 1000]


def read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def run_scale(path: Path) -> str:
    parts = set(path.parts)
    if "full" in parts:
        return "full"
    if "expanded" in parts:
        return "expanded"
    return "smoke"


def coverage_status(observed: Sequence[Any], planned: Sequence[Any]) -> str:
    missing = sorted(set(planned) - set(observed))
    if not observed:
        return "blocked"
    if missing:
        return "partial"
    return "complete"


def random_coverage(root: Path) -> List[Dict[str, Any]]:
    rows = []
    for k in PLANNED_RANDOM_K:
        path = root / f"k{k}" / "results.json"
        payload = read_json(path)
        observed_seeds = payload.get("seeds", [])
        random_rows = payload.get("random_map_metrics", [])
        rows.append(
            {
                "area": "random_map_distribution",
                "run_scale": run_scale(path),
                "source_artifact": str(path),
                "planned_field": "K",
                "planned_value": k,
                "observed": bool(payload),
                "observed_seed_count": len(observed_seeds),
                "observed_map_count": len(random_rows),
                "status": "complete" if payload and len(observed_seeds) >= 3 else "partial" if payload else "blocked",
                "blocker": "" if payload and len(observed_seeds) >= 3 else "expanded random run missing or has fewer than 3 seeds",
            }
        )
    return rows


def budget_coverage(path: Path) -> List[Dict[str, Any]]:
    payload = read_json(path)
    observed_beams = payload.get("beam_widths", [])
    observed_budgets = payload.get("nbest_budgets", [])
    missing_beams = sorted(set(PLANNED_BUDGET_BEAMS) - set(observed_beams))
    missing_budgets = sorted(set(PLANNED_NBEST_BUDGETS) - set(observed_budgets))
    return [
        {
            "area": "budget_sweep",
            "run_scale": run_scale(path),
            "source_artifact": str(path),
            "planned_field": "beam_widths",
            "planned_value": ",".join(map(str, PLANNED_BUDGET_BEAMS)),
            "observed": bool(payload),
            "observed_values": ",".join(map(str, observed_beams)),
            "status": coverage_status(observed_beams, PLANNED_BUDGET_BEAMS),
            "blocker": f"missing beam widths {missing_beams}" if missing_beams else "",
        },
        {
            "area": "budget_sweep",
            "run_scale": run_scale(path),
            "source_artifact": str(path),
            "planned_field": "nbest_budgets",
            "planned_value": ",".join(map(str, PLANNED_NBEST_BUDGETS)),
            "observed": bool(payload),
            "observed_values": ",".join(map(str, observed_budgets)),
            "status": coverage_status(observed_budgets, PLANNED_NBEST_BUDGETS),
            "blocker": f"missing n-best budgets {missing_budgets}" if missing_budgets else "",
        },
    ]


def noise_coverage(path: Path) -> List[Dict[str, Any]]:
    payload = read_json(path)
    observed_rates = payload.get("rates", [])
    missing_rates = sorted(set(PLANNED_NOISE_RATES) - set(observed_rates))
    noise_types = payload.get("noise_types", [])
    return [
        {
            "area": "noise_robustness",
            "run_scale": run_scale(path),
            "source_artifact": str(path),
            "planned_field": "noise_rates",
            "planned_value": ",".join(map(str, PLANNED_NOISE_RATES)),
            "observed": bool(payload),
            "observed_values": ",".join(map(str, observed_rates)),
            "observed_noise_types": ",".join(map(str, noise_types)),
            "status": coverage_status(observed_rates, PLANNED_NOISE_RATES),
            "blocker": f"missing rates {missing_rates}" if missing_rates else "",
        }
    ]


def paper_facing_artifacts(paths: Sequence[Path]) -> List[Dict[str, Any]]:
    rows = []
    for path in paths:
        payload = read_json(path)
        rows.append(
            {
                "source_artifact": str(path),
                "run_scale": run_scale(path),
                "exists": path.exists(),
                "row_count": len(payload.get("summary", payload.get("random_map_metrics", []))) if payload else 0,
                "paper_use_status": "eligible_for_smoke_claims_only" if run_scale(path) == "smoke" else "expanded_evidence",
                "guardrail": "Do not promote smoke-only rows as final paper quantitative evidence.",
            }
        )
    return rows


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, coverage: Sequence[Dict[str, Any]], paper_rows: Sequence[Dict[str, Any]]) -> None:
    lines = [
        "# Smoke-to-Paper Evidence Completion Audit",
        "",
        "This audit distinguishes smoke artifacts from expanded evidence and records blockers for missing planned settings.",
        "",
        "## Coverage",
        "",
    ]
    for row in coverage:
        lines.append(
            f"- {row['area']} {row['planned_field']}={row['planned_value']}: "
            f"status={row['status']}, run_scale={row['run_scale']}, blocker={row.get('blocker', '')}"
        )
    lines.extend(["", "## Paper-Facing Guardrails", ""])
    for row in paper_rows:
        lines.append(f"- {row['source_artifact']}: {row['paper_use_status']}")
    lines.extend(["", "No paid LLM calls, long neural training, or private data were used."])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="experiments/smoke_to_paper_audit/expanded/results.json")
    ap.add_argument("--coverage-csv", default="experiments/smoke_to_paper_audit/expanded/coverage_matrix.csv")
    ap.add_argument("--paper-csv", default="experiments/smoke_to_paper_audit/expanded/paper_facing_artifacts.csv")
    ap.add_argument("--report", default="experiments/smoke_to_paper_audit/expanded/report.md")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    random_root = Path("experiments/random_map_distribution/expanded")
    budget_path = Path("experiments/budget_sweep/expanded/results.json")
    noise_path = Path("experiments/noise_robustness/expanded/results.json")
    coverage = random_coverage(random_root) + budget_coverage(budget_path) + noise_coverage(noise_path)
    paper_rows = paper_facing_artifacts(
        [
            Path("experiments/recoverability_landscape/smoke/results.json"),
            Path("experiments/random_map_distribution/smoke/results.json"),
            Path("experiments/random_map_distribution/expanded/k8/results.json"),
            budget_path,
            noise_path,
            Path("experiments/pareto_frontier/smoke/results.json"),
        ]
    )
    payload = {
        "command": " ".join(sys.argv),
        "run_scale": "expanded",
        "planned_random_K": PLANNED_RANDOM_K,
        "planned_noise_rates": PLANNED_NOISE_RATES,
        "planned_budget_beams": PLANNED_BUDGET_BEAMS,
        "planned_nbest_budgets": PLANNED_NBEST_BUDGETS,
        "coverage_matrix": coverage,
        "paper_facing_artifacts": paper_rows,
        "notes": [
            "Smoke artifacts are preserved and not overwritten.",
            "Expanded artifacts are separate from full evidence.",
            "Missing settings are represented as blockers rather than invented metrics.",
        ],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    write_csv(Path(args.coverage_csv), coverage)
    write_csv(Path(args.paper_csv), paper_rows)
    write_report(Path(args.report), coverage, paper_rows)
    print(json.dumps({"out": str(out_path), "coverage_rows": len(coverage), "paper_rows": len(paper_rows)}, indent=2))


if __name__ == "__main__":
    main()
