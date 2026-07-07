#!/usr/bin/env python
"""Map generalization evidence (plan B) across anchor + medium_12/light_15/strong_9."""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVIDENCE_ROOT = Path(os.environ.get(
    "VISME_EVIDENCE_ROOT",
    "/Users/naokkimu/viseme_deployment_evidence",
))

MAP_CONFIG: List[Tuple[str, str, str]] = [
    ("medium_compression1", "src/mappings/medium_compression1.json", "experiments/nbest_pub/merged_mc1_pub500.json"),
    ("medium_12", "src/mappings/medium_12.json", "experiments/nbest_pub/ablation/merged_m12.json"),
    ("light_15", "src/mappings/light_15.json", "experiments/nbest_pub/ablation/merged_l15.json"),
    ("strong_9", "src/mappings/strong_9.json", "experiments/nbest_pub/ablation/merged_s9.json"),
]


def run_cmd(cmd: List[str], log_path: Path) -> None:
    print("[cmd]", " ".join(cmd), flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as log:
        subprocess.run(cmd, cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT)


def metrics_row(name: str, baseline_path: Path, system_path: Path) -> Dict[str, Any]:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from tools.make_tables import load_system, compute_metrics

    _, base_items, _ = load_system(str(baseline_path), None)
    _, sys_items, meta = load_system(str(system_path), None)
    m = compute_metrics(base_items, sys_items, n_boot=1000)
    return {
        "map": name,
        "system": meta.get("mode", system_path.stem),
        "seqacc_pct": round(m["seqacc"], 2),
        "delta_pt": round(m["delta"], 2),
        "degrade_pct": round(m["degrade"], 2),
        "changed_pct": round(m["changed"], 2),
        "n": m["n"],
        "llm_calls": meta.get("llm_apply_n", 0),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run map generalization table")
    ap.add_argument("--test", default="data/public_lrs3_500.json")
    ap.add_argument("--kenlm", default="models/phoneme-5gram.klm")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--supplement_dir", default="PAPER/submission/slt2026_latex/supplement/evidence")
    args = ap.parse_args()

    out_root = Path(args.out_dir) if args.out_dir else DEFAULT_EVIDENCE_ROOT
    out_dir = out_root / "maps"
    out_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    modes = [
        ("beam", "beam", []),
        ("llm_only", "llm_only", []),
        ("score_fusion", "score_fusion", []),
        ("rrf_kenlm", "rrf_kenlm", ["--gate_max_len", "12", "--kenlm_lambda", "1.0"]),
    ]

    table_rows: List[Dict[str, Any]] = []

    for map_name, mapping, nbest in MAP_CONFIG:
        map_dir = out_dir / map_name
        map_dir.mkdir(parents=True, exist_ok=True)
        runs: Dict[str, Path] = {}
        for mode_key, mode, extra in modes:
            out_json = map_dir / f"{mode_key}.json"
            cmd = [
                py,
                "src/test_improved_reranking.py",
                "--mapping_file",
                mapping,
                "--test_sentences_file",
                args.test,
                "--nbest_file",
                nbest,
                "--mode",
                mode,
                "--topk",
                "30",
                "--rrf_k",
                "60",
                "--kenlm_model",
                args.kenlm,
                "--num_sentences",
                "0",
                "--skip_legacy_results",
                "--out",
                str(out_json),
                *extra,
            ]
            run_cmd(cmd, map_dir / f"log_{mode_key}.txt")
            runs[mode_key] = out_json

        compare_csv = map_dir / "compare.csv"
        compare_tex = map_dir / "compare.tex"
        manifest = {
            "systems": [
                {"path": str(runs["beam"]), "name": "Beam"},
                {"path": str(runs["llm_only"]), "name": "LLM-only"},
                {"path": str(runs["score_fusion"]), "name": "Score-fusion"},
                {"path": str(runs["rrf_kenlm"]), "name": "RRF+KenLM"},
            ]
        }
        manifest_path = map_dir / "manifest.json"
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)
        run_cmd(
            [
                py,
                "tools/make_tables.py",
                "--manifest",
                str(manifest_path),
                "--out_csv",
                str(compare_csv),
                "--out_tex",
                str(compare_tex),
                "--include_llm_calls",
            ],
            map_dir / "log_make_tables.txt",
        )

        for sys_name, path in [
            ("Beam", runs["beam"]),
            ("LLM-only", runs["llm_only"]),
            ("Score-fusion", runs["score_fusion"]),
            ("RRF+KenLM", runs["rrf_kenlm"]),
        ]:
            row = metrics_row(map_name, runs["beam"], path)
            row["system"] = sys_name
            table_rows.append(row)

    gen_csv = out_root / "map_generalization.csv"
    gen_json = out_root / "map_generalization.json"
    with open(gen_csv, "w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["map", "system", "n", "seqacc_pct", "delta_pt", "degrade_pct", "changed_pct", "llm_calls"],
        )
        w.writeheader()
        for row in table_rows:
            w.writerow(row)
    with open(gen_json, "w") as f:
        json.dump({"rows": table_rows, "maps": [m[0] for m in MAP_CONFIG]}, f, indent=2)

    supplement = ROOT / args.supplement_dir
    supplement.mkdir(parents=True, exist_ok=True)
    shutil.copy2(gen_csv, supplement / "map_generalization.csv")
    shutil.copy2(gen_json, supplement / "map_generalization.json")
    print(f"Wrote {gen_csv} ({len(table_rows)} rows)")


if __name__ == "__main__":
    main()
