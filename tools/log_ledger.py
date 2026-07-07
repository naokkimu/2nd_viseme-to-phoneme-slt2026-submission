#!/usr/bin/env python
import argparse
import json
import os
from datetime import datetime
import subprocess
from typing import Optional, List


def git_sha() -> Optional[str]:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description="Append a JSONL record to experiments/ledger.jsonl")
    ap.add_argument("--ledger", type=str, default="experiments/ledger.jsonl", help="Path to ledger JSONL")
    ap.add_argument("--id", type=str, required=True, help="Unique experiment id")
    ap.add_argument("--run_id", type=str, default=None, help="Logical run id to group related records")
    ap.add_argument("--stage", type=str, default=None, help="Pipeline stage (e.g., nbest_dump/merge_nbest/run_system/make_tables)")
    ap.add_argument("--tag", type=str, required=True, help="Short tag/category")
    ap.add_argument("--cmd", type=str, required=True, help="Executed command")
    ap.add_argument("--data_manifest_sha256", type=str, default=None)
    ap.add_argument("--mapping_path", type=str, default=None)
    ap.add_argument("--nbest_paths", type=str, default=None, help="Comma-separated n-best paths")
    ap.add_argument("--merged_nbest_path", type=str, default=None)
    ap.add_argument("--mode", type=str, default=None)
    ap.add_argument("--topk", type=int, default=None)
    ap.add_argument("--rrf_k", type=int, default=None)
    ap.add_argument("--kenlm_lambda", type=float, default=None)
    ap.add_argument("--kenlm_model", type=str, default=None)
    ap.add_argument("--gate_max_len", type=int, default=None)
    ap.add_argument("--disable_gate", action="store_true")
    ap.add_argument("--beta", type=float, default=None)
    ap.add_argument("--gamma", type=float, default=None)
    ap.add_argument("--outputs", type=str, default=None, help="Comma-separated output file paths")
    ap.add_argument("--n_items_in", type=int, default=None)
    ap.add_argument("--n_items_out", type=int, default=None)
    ap.add_argument("--n_uid_skipped", type=int, default=None)
    ap.add_argument("--uid_filled", action="store_true")
    ap.add_argument("--summary", type=str, default=None, help="JSON string with summary metrics")
    args = ap.parse_args()

    nbest_list: Optional[List[str]] = None
    if args.nbest_paths:
        nbest_list = [p.strip() for p in args.nbest_paths.split(",") if p.strip()]
    outputs_list: Optional[List[str]] = None
    if args.outputs:
        outputs_list = [p.strip() for p in args.outputs.split(",") if p.strip()]
    summary_obj = None
    if args.summary:
        try:
            summary_obj = json.loads(args.summary)
        except Exception as e:
            raise SystemExit(f"Failed to parse summary JSON: {e}")

    rec = {
        "id": args.id,
        "run_id": args.run_id,
        "date": datetime.utcnow().strftime("%Y-%m-%d"),
        "stage": args.stage,
        "tag": args.tag,
        "sha": git_sha(),
        "cmd": args.cmd,
        "data_manifest_sha256": args.data_manifest_sha256,
        "mapping_path": args.mapping_path,
        "nbest_paths": nbest_list,
        "merged_nbest_path": args.merged_nbest_path,
        "mode": args.mode,
        "topk": args.topk,
        "rrf_k": args.rrf_k,
        "kenlm_lambda": args.kenlm_lambda,
        "kenlm_model": args.kenlm_model,
        "gate_max_len": args.gate_max_len,
        "disable_gate": args.disable_gate,
        "beta": args.beta,
        "gamma": args.gamma,
        "outputs": outputs_list,
        "n_items_in": args.n_items_in,
        "n_items_out": args.n_items_out,
        "n_uid_skipped": args.n_uid_skipped,
        "uid_filled": bool(args.uid_filled),
        "summary": summary_obj,
    }

    os.makedirs(os.path.dirname(args.ledger), exist_ok=True)
    with open(args.ledger, "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Appended record to {args.ledger}")


if __name__ == "__main__":
    main()

