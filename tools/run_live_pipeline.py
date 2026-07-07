#!/usr/bin/env python
"""Live pipeline evidence (plan C): beam -> LLM/KenLM -> fusion on pub500."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVIDENCE_ROOT = Path(os.environ.get(
    "VISME_EVIDENCE_ROOT",
    "/Users/naokkimu/viseme_deployment_evidence",
))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(cmd: List[str], log_path: Path) -> None:
    print("[cmd]", " ".join(cmd), flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as log:
        subprocess.run(cmd, cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT)


def load_json(path: Path) -> Any:
    with open(path) as f:
        return json.load(f)


def metrics_from_systems(path: Path, baseline_path: Path) -> Dict[str, Any]:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from tools.make_tables import load_system, compute_metrics

    _, base_items, _ = load_system(str(baseline_path), None)
    _, sys_items, meta = load_system(str(path), None)
    m = compute_metrics(base_items, sys_items, n_boot=1000)
    return {
        "seqacc_pct": m["seqacc"],
        "delta_pt": m["delta"],
        "degrade_pct": m["degrade"],
        "changed_pct": m["changed"],
        "n": m["n"],
        "llm_apply_n": meta.get("llm_apply_n", 0),
        "gate_open_n": meta.get("gate_open_n", 0),
        "timing_summary": meta.get("timing_summary"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run live end-to-end pipeline evidence")
    ap.add_argument("--test", default="data/public_lrs3_500.json")
    ap.add_argument("--mapping", default="src/mappings/medium_compression1.json")
    ap.add_argument("--kenlm", default="models/phoneme-5gram.klm")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--supplement_dir", default="PAPER/submission/slt2026_latex/supplement/evidence")
    ap.add_argument("--num_sentences", type=int, default=0, help="0 = full test set")
    ap.add_argument("--skip_uncached", action="store_true")
    ap.add_argument("--uncached_n", type=int, default=40)
    args = ap.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else (DEFAULT_EVIDENCE_ROOT / "deployment")
    out_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    ns = ["--num_sentences", str(args.num_sentences)] if args.num_sentences > 0 else ["--num_sentences", "0"]
    legacy = ["--skip_legacy_results"]

    live_beam_out = out_dir / "live_beam_run.json"
    live_beam_profile = out_dir / "live_beam_profile.json"
    run_cmd(
        [
            py,
            "src/test_improved_reranking.py",
            "--mapping_file",
            args.mapping,
            "--test_sentences_file",
            args.test,
            *ns,
            *legacy,
            "--mode",
            "beam",
            "--topk",
            "30",
            "--out",
            str(live_beam_out),
            "--system_name",
            "Beam-live",
            "--profile_out",
            str(live_beam_profile),
        ],
        log_path=out_dir / "log_live_beam.txt",
    )

    live_rrf_out = out_dir / "live_rrf_kenlm_run.json"
    live_rrf_profile = out_dir / "live_rrf_kenlm_profile.json"
    run_cmd(
        [
            py,
            "src/test_improved_reranking.py",
            "--mapping_file",
            args.mapping,
            "--test_sentences_file",
            args.test,
            *ns,
            *legacy,
            "--mode",
            "rrf_kenlm",
            "--topk",
            "30",
            "--gate_max_len",
            "12",
            "--rrf_k",
            "60",
            "--kenlm_lambda",
            "1.0",
            "--kenlm_model",
            args.kenlm,
            "--out",
            str(live_rrf_out),
            "--system_name",
            "RRF+KenLM-live",
            "--profile_out",
            str(live_rrf_profile),
        ],
        log_path=out_dir / "log_live_rrf_kenlm.txt",
    )

    uncached_profile: Optional[Path] = out_dir / "live_uncached_profile.json"
    if args.skip_uncached:
        uncached_profile = None
    else:
        run_cmd(
            [
                py,
                "src/test_improved_reranking.py",
                "--mapping_file",
                args.mapping,
                "--test_sentences_file",
                args.test,
                "--mode",
                "rrf_kenlm",
                "--topk",
                "30",
                "--gate_max_len",
                "12",
                "--rrf_k",
                "60",
                "--kenlm_lambda",
                "1.0",
                "--kenlm_model",
                args.kenlm,
                "--no_cache",
                "--num_sentences",
                str(args.uncached_n),
                "--profile_out",
                str(uncached_profile),
            ],
            log_path=out_dir / "log_live_uncached.txt",
        )

    beam_metrics = metrics_from_systems(live_beam_out, live_beam_out)
    rrf_metrics = metrics_from_systems(live_rrf_out, live_beam_out)
    beam_prof = load_json(live_beam_profile)
    rrf_prof = load_json(live_rrf_profile)

    summary: Dict[str, Any] = {
        "run_id": "live-pub500-mc1",
        "mapping": args.mapping,
        "test": args.test,
        "live_beam": True,
        "settings": {"topk": 30, "gate_max_len": 12, "rrf_k": 60, "kenlm_lambda": 1.0},
        "metrics": {
            "beam_live": beam_metrics,
            "rrf_kenlm_live": rrf_metrics,
        },
        "timing": {
            "beam_live": beam_prof.get("summary"),
            "rrf_kenlm_live": rrf_prof.get("summary"),
            "uncached_subset": load_json(uncached_profile).get("summary") if uncached_profile and uncached_profile.exists() else None,
        },
        "artifacts": {
            "live_beam_run": str(live_beam_out),
            "live_rrf_kenlm_run": str(live_rrf_out),
            "live_beam_profile": str(live_beam_profile),
            "live_rrf_kenlm_profile": str(live_rrf_profile),
        },
    }
    summary["hashes"] = {
        "live_rrf_kenlm_run": f"sha256:{sha256_file(live_rrf_out)}",
        "live_rrf_kenlm_profile": f"sha256:{sha256_file(live_rrf_profile)}",
    }

    summary_path = out_dir / "live_pipeline_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    csv_path = out_dir / "live_pipeline_summary.csv"
    b_t = summary["timing"]["beam_live"] or {}
    r_t = summary["timing"]["rrf_kenlm_live"] or {}
    with open(csv_path, "w") as f:
        f.write("system,seqacc_pct,delta_pt,degrade_pct,changed_pct,n,beam_p50_ms,beam_p95_ms,rank_p50_ms,rank_p95_ms,total_p50_ms,total_p95_ms\n")
        f.write(
            f"Beam-live,{beam_metrics['seqacc_pct']:.2f},0.00,{beam_metrics['degrade_pct']:.2f},{beam_metrics['changed_pct']:.2f},{beam_metrics['n']},"
            f"{b_t.get('ms_beam', {}).get('p50', '')},{b_t.get('ms_beam', {}).get('p95', '')},,,"
            f"{b_t.get('ms_total', {}).get('p50', '')},{b_t.get('ms_total', {}).get('p95', '')}\n"
        )
        f.write(
            f"RRF+KenLM-live,{rrf_metrics['seqacc_pct']:.2f},{rrf_metrics['delta_pt']:.2f},{rrf_metrics['degrade_pct']:.2f},{rrf_metrics['changed_pct']:.2f},{rrf_metrics['n']},"
            f"{r_t.get('ms_beam', {}).get('p50', '')},{r_t.get('ms_beam', {}).get('p95', '')},"
            f"{r_t.get('ms_rank', {}).get('p50', '')},{r_t.get('ms_rank', {}).get('p95', '')},"
            f"{r_t.get('ms_total', {}).get('p50', '')},{r_t.get('ms_total', {}).get('p95', '')}\n"
        )

    supplement = ROOT / args.supplement_dir
    supplement.mkdir(parents=True, exist_ok=True)
    for name in ["live_pipeline_summary.json", "live_pipeline_summary.csv", "live_rrf_kenlm_profile.json", "live_beam_profile.json"]:
        src = out_dir / name
        if src.exists():
            shutil.copy2(src, supplement / name)

    # Ledger entry
    try:
        subprocess.run(ledger_cmd, cwd=ROOT, check=False)
    except Exception:
        pass

    print(f"Wrote {summary_path} and {csv_path}")


if __name__ == "__main__":
    main()
