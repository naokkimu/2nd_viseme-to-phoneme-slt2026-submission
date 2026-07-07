#!/usr/bin/env python
"""Minimal deployment evidence (plan A): offline + cached + controlled uncached timing."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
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


def run_cmd(cmd: List[str], log_path: Optional[Path] = None) -> None:
    print("[cmd]", " ".join(cmd), flush=True)
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w") as log:
            subprocess.run(cmd, cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT)
    else:
        subprocess.run(cmd, cwd=ROOT, check=True)


def load_json(path: Path) -> Any:
    with open(path) as f:
        return json.load(f)


def summarize_profile(path: Path) -> Dict[str, Any]:
    data = load_json(path)
    return data.get("summary") or {}


def build_deployment_summary(
    offline_latency: Path,
    cached_profile: Path,
    uncached_profile: Optional[Path],
    merge_ms: float,
) -> Dict[str, Any]:
    offline = load_json(offline_latency)
    cached = summarize_profile(cached_profile)
    uncached = summarize_profile(uncached_profile) if uncached_profile and uncached_profile.exists() else None
    out: Dict[str, Any] = {
        "run_id": "deployment-pub500-mc1",
        "mapping": "src/mappings/medium_compression1.json",
        "test": "data/public_lrs3_500.json",
        "nbest": "experiments/nbest_pub/merged_mc1_pub500.json",
        "settings": {
            "topk": 30,
            "gate_max_len": 12,
            "rrf_k": 60,
            "kenlm_lambda": 1.0,
            "mode": "rrf_kenlm",
        },
        "artifacts": {
            "offline_latency_json": str(offline_latency),
            "cached_profile_json": str(cached_profile),
            "uncached_profile_json": str(uncached_profile) if uncached_profile else None,
        },
        "merge_load_ms": merge_ms,
        "stored_pool_rerank_only_ms": offline.get("per_utt_ms", {}),
        "stored_pool_breakdown_ms": offline.get("breakdown_ms", {}),
        "cached_llm_path": cached,
        "uncached_llm_path": uncached,
        "notes": [
            "offline_latency: KenLM+RRF on stored n-best (beam=0 in profiler)",
            "cached_llm_path: full pub500 RRF+KenLM with persistent LLM cache",
            "uncached_llm_path: gated subset with empty LLM cache (API wall time)",
        ],
    }
    return out


def copy_paper_evidence(out_dir: Path, supplement_dir: Path) -> None:
    supplement_dir.mkdir(parents=True, exist_ok=True)
    for name in [
        "deployment_summary.json",
        "deployment_summary.csv",
        "offline_latency.json",
        "cached_rrf_kenlm_profile.json",
        "uncached_rrf_kenlm_profile.json",
    ]:
        src = out_dir / name
        if src.exists():
            shutil.copy2(src, supplement_dir / name)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run deployment evidence profile (plan A)")
    ap.add_argument("--test", default="data/public_lrs3_500.json")
    ap.add_argument("--nbest", default="experiments/nbest_pub/merged_mc1_pub500.json")
    ap.add_argument("--mapping", default="src/mappings/medium_compression1.json")
    ap.add_argument("--kenlm", default="models/phoneme-5gram.klm")
    ap.add_argument("--out_dir", default=None, help="Artifact directory (default: VISME_EVIDENCE_ROOT/deployment)")
    ap.add_argument("--supplement_dir", default="PAPER/submission/slt2026_latex/supplement/evidence")
    ap.add_argument("--uncached_n", type=int, default=40, help="Utterances for uncached LLM API timing")
    ap.add_argument("--skip_uncached", action="store_true", help="Skip uncached LLM API calls")
    args = ap.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else (DEFAULT_EVIDENCE_ROOT / "deployment")
    out_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    # Merge/load overhead (read merged n-best once)
    t0 = time.perf_counter()
    _ = load_json(ROOT / args.nbest)
    merge_ms = (time.perf_counter() - t0) * 1000.0

    offline_out = out_dir / "offline_latency.json"
    run_cmd(
        [py, "tools/profile.py", "--test", args.test, "--nbest", args.nbest, "--kenlm", args.kenlm, "--out", str(offline_out)],
        log_path=out_dir / "log_offline_profile.txt",
    )

    cached_profile = out_dir / "cached_rrf_kenlm_profile.json"
    cached_run = out_dir / "cached_rrf_kenlm_run.json"
    run_cmd(
        [
            py,
            "src/test_improved_reranking.py",
            "--mapping_file",
            args.mapping,
            "--test_sentences_file",
            args.test,
            "--nbest_file",
            args.nbest,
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
            "--num_sentences",
            "0",
            "--skip_legacy_results",
            "--out",
            str(cached_run),
            "--system_name",
            "RRF+KenLM",
            "--profile_out",
            str(cached_profile),
        ],
        log_path=out_dir / "log_cached_rrf_kenlm.txt",
    )

    uncached_profile: Optional[Path] = out_dir / "uncached_rrf_kenlm_profile.json"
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
                "--nbest_file",
                args.nbest,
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
                "--skip_legacy_results",
                "--profile_out",
                str(uncached_profile),
            ],
            log_path=out_dir / "log_uncached_rrf_kenlm.txt",
        )

    summary = build_deployment_summary(offline_out, cached_profile, uncached_profile, merge_ms)
    summary["hashes"] = {
        "offline_latency": f"sha256:{sha256_file(offline_out)}",
        "cached_profile": f"sha256:{sha256_file(cached_profile)}",
    }
    if uncached_profile and uncached_profile.exists():
        summary["hashes"]["uncached_profile"] = f"sha256:{sha256_file(uncached_profile)}"

    summary_path = out_dir / "deployment_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    # Flat CSV for paper tables
    csv_path = out_dir / "deployment_summary.csv"
    cached_s = summary.get("cached_llm_path") or {}
    uncached_s = summary.get("uncached_llm_path") or {}
    offline_b = summary.get("stored_pool_breakdown_ms") or {}
    rows = [
        ["stage", "metric", "p50_ms", "p95_ms", "notes"],
        ["merge_load", "wall", f"{merge_ms:.3f}", "", "load merged n-best JSON"],
        ["stored_rerank", "total", summary["stored_pool_rerank_only_ms"].get("p50", ""), summary["stored_pool_rerank_only_ms"].get("p95", ""), "KenLM+RRF offline"],
        ["stored_rerank", "kenlm", offline_b.get("kenlm", {}).get("p50", ""), offline_b.get("kenlm", {}).get("p95", ""), ""],
        ["stored_rerank", "rrf", offline_b.get("rrf", {}).get("p50", ""), offline_b.get("rrf", {}).get("p95", ""), ""],
        ["cached_llm", "rank_total", cached_s.get("ms_rank", {}).get("p50", ""), cached_s.get("ms_rank", {}).get("p95", ""), "RRF+KenLM+LLM cache hits"],
        ["cached_llm", "llm_api", cached_s.get("llm_api_ms", {}).get("p50", ""), cached_s.get("llm_api_ms", {}).get("p95", ""), f"n={cached_s.get('llm_api_ms', {}).get('n', 0)}"],
        ["uncached_llm", "llm_api", uncached_s.get("llm_api_ms", {}).get("p50", ""), uncached_s.get("llm_api_ms", {}).get("p95", ""), f"subset n={uncached_s.get('n', args.uncached_n)}"],
    ]
    with open(csv_path, "w") as f:
        for row in rows:
            f.write(",".join(str(x) for x in row) + "\n")

    copy_paper_evidence(out_dir, ROOT / args.supplement_dir)
    print(f"Wrote {summary_path}")
    print(f"Copied evidence to {args.supplement_dir}")


if __name__ == "__main__":
    main()
