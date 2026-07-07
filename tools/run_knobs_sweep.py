#!/usr/bin/env python
"""
Run a Top-K × gating sweep on a fixed merged n-best pool and write:
- systems JSONs under runs_pub/knobs/
- a manifest JSON for tools/make_tables.py --manifest
- ledger JSONL records via tools/log_ledger.py (one per run)

This script executes runs sequentially and stops on the first failure.
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple


def _split_ints(s: str) -> List[int]:
    out: List[int] = []
    for p in s.split(","):
        p = p.strip()
        if not p:
            continue
        out.append(int(p))
    return out


def _fmt_lambda(x: float) -> str:
    # stable filename token
    if abs(x - int(x)) < 1e-9:
        return str(int(x))
    return str(x).replace(".", "p")


def _run(cmd: List[str], env: Optional[Dict[str, str]] = None) -> None:
    r = subprocess.run(cmd, env=env)
    if r.returncode != 0:
        raise SystemExit(r.returncode)


def _load_meta(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        j = json.load(f)
    meta = j.get("meta", {})
    return meta if isinstance(meta, dict) else {}

def _load_hyps_by_uid(path: str) -> Dict[str, str]:
    with open(path, "r") as f:
        j = json.load(f)
    systems = j.get("systems", {})
    if not isinstance(systems, dict) or not systems:
        return {}
    sys_key = next(iter(systems.keys()))
    items = systems.get(sys_key, [])
    out: Dict[str, str] = {}
    for it in items:
        uid = str(it.get("uid"))
        hyp = it.get("hyp")
        if uid and isinstance(hyp, str):
            out[uid] = hyp
    return out


def _ledger_append(
    *,
    run_id: str,
    exp_id: str,
    cmd_str: str,
    mapping_path: str,
    merged_nbest_path: str,
    mode: str,
    topk: int,
    rrf_k: int,
    kenlm_model: Optional[str],
    kenlm_lambda: Optional[float],
    gate_max_len: Optional[int],
    disable_gate: bool,
    out_path: str,
    summary: Dict[str, Any],
) -> None:
    ledger_cmd = [
        sys.executable,
        "tools/log_ledger.py",
        "--id",
        exp_id,
        "--run_id",
        run_id,
        "--stage",
        "run_system",
        "--tag",
        "knobs",
        "--cmd",
        cmd_str,
        "--mapping_path",
        mapping_path,
        "--merged_nbest_path",
        merged_nbest_path,
        "--mode",
        mode,
        "--topk",
        str(topk),
        "--rrf_k",
        str(rrf_k),
        "--outputs",
        out_path,
        "--summary",
        json.dumps(summary, ensure_ascii=False),
    ]
    if kenlm_model:
        ledger_cmd += ["--kenlm_model", kenlm_model]
    if kenlm_lambda is not None:
        ledger_cmd += ["--kenlm_lambda", str(kenlm_lambda)]
    if gate_max_len is not None:
        ledger_cmd += ["--gate_max_len", str(gate_max_len)]
    if disable_gate:
        ledger_cmd.append("--disable_gate")

    _run(ledger_cmd)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run K×gate knobs sweep on a fixed merged n-best pool (sequential).")
    ap.add_argument("--run_id", type=str, required=True)
    ap.add_argument("--mapping_path", type=str, default="src/mappings/medium_compression1.json")
    ap.add_argument("--test_file", type=str, default="data/public_lrs3_500.json")
    ap.add_argument("--merged_nbest_path", type=str, required=True)
    ap.add_argument("--len_pen_sweep", type=str, default="-0.2,0.0,0.3")
    ap.add_argument("--beam_json", type=str, default="runs_pub/mc1_beam.json", help="Beam baseline systems JSON")

    ap.add_argument("--topk_list", type=str, default="10,20,30")
    ap.add_argument("--gate_list", type=str, default="8,10,12")
    ap.add_argument("--include_gate_off", action="store_true", help="Also run --disable_gate condition")

    ap.add_argument("--rrf_k", type=int, default=60)
    ap.add_argument("--kenlm_model", type=str, default="models/phoneme-5gram.klm")
    ap.add_argument("--kenlm_lambda", type=float, default=1.0, help="Used only for rrf_kenlm in Table Z sweep")

    ap.add_argument("--out_dir", type=str, default="runs_pub/knobs")
    ap.add_argument("--manifest_out", type=str, default="reports_pub/knobs/tableZ_knobs_mc1_manifest.json")
    ap.add_argument("--openai_timeout", type=str, default=None, help="If set, passed as OPENAI_TIMEOUT env var")
    ap.add_argument("--bootstrap", type=int, default=1000, help="Suggested bootstrap for later table generation")
    args = ap.parse_args()

    topks = _split_ints(args.topk_list)
    gates = _split_ints(args.gate_list)
    if not topks:
        raise SystemExit("ERROR: topk_list is empty")
    if not gates:
        raise SystemExit("ERROR: gate_list is empty")

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.manifest_out), exist_ok=True)

    env = os.environ.copy()
    if args.openai_timeout:
        env["OPENAI_TIMEOUT"] = str(args.openai_timeout)

    modes = ["llm_only", "rrf", "rrf_kenlm"]
    runs: List[Tuple[str, int, Optional[int], bool]] = []
    for mode in modes:
        for k in topks:
            for g in gates:
                runs.append((mode, k, g, False))
            if args.include_gate_off:
                runs.append((mode, k, None, True))

    manifest_systems: List[Dict[str, Any]] = []
    # baseline first
    manifest_systems.append({"path": args.beam_json, "name": "Beam"})

    started = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"[knobs] run_id={args.run_id} started={started} n_runs={len(runs)} out_dir={args.out_dir}")

    # For the optional integrity warning:
    # if an rrf_kenlm output is identical to the corresponding llm_only output for the same K/gate, warn.
    llm_only_outputs: Dict[Tuple[int, str], str] = {}

    for idx, (mode, topk, gate_max_len, disable_gate) in enumerate(runs, start=1):
        gate_tag = "goff" if disable_gate else f"g{gate_max_len}"
        out_name = f"mc1_{mode}_k{topk}_{gate_tag}.json"
        if mode == "rrf_kenlm":
            out_name = f"mc1_{mode}_l{_fmt_lambda(args.kenlm_lambda)}_k{topk}_{gate_tag}.json"
        out_path = os.path.join(args.out_dir, out_name)

        sys_label_gate = "gate=off" if disable_gate else f"g<={gate_max_len}"
        display_name = (
            f"{'LLM-only' if mode=='llm_only' else ('RRF' if mode=='rrf' else 'RRF+KenLM')} (K={topk}, {sys_label_gate})"
        )
        if mode == "rrf_kenlm":
            display_name = display_name.replace("RRF+KenLM", f"RRF+KenLM (λ={args.kenlm_lambda})")

        cmd: List[str] = [
            sys.executable,
            "src/test_improved_reranking.py",
            "--num_sentences",
            "0",
            "--mapping_file",
            args.mapping_path,
            "--test_sentences_file",
            args.test_file,
            "--nbest_file",
            args.merged_nbest_path,
            "--mode",
            mode,
            "--topk",
            str(topk),
            "--rrf_k",
            str(args.rrf_k),
            "--out",
            out_path,
            "--system_name",
            display_name,
            # NOTE: value starts with '-', so we must use '=' form to keep argparse happy.
            f"--len_pen_sweep={args.len_pen_sweep}",
        ]
        if disable_gate:
            cmd.append("--disable_gate")
        else:
            cmd += ["--gate_max_len", str(gate_max_len)]

        if mode == "rrf_kenlm":
            cmd += ["--kenlm_model", args.kenlm_model, "--kenlm_lambda", str(args.kenlm_lambda)]

        cmd_str = " ".join(cmd)
        print(f"[knobs] {idx:02d}/{len(runs)} running: {out_name}")
        _run(cmd, env=env)

        meta = _load_meta(out_path)
        # Fail-fast safety: KenLM must not silently drop in rrf_kenlm
        if mode == "rrf_kenlm":
            if int(meta.get("kenlm_drop_n", 0) or 0) > 0:
                raise SystemExit(f"ERROR: kenlm_drop_n>0 for {out_path} (kenlm_drop_n={meta.get('kenlm_drop_n')})")

        summary = {
            "n": meta.get("gate_open_n", 0) + meta.get("gate_closed_n", 0) if meta.get("gate_open_n") is not None else None,
            "gate_open_n": meta.get("gate_open_n"),
            "gate_closed_n": meta.get("gate_closed_n"),
            "llm_apply_n": meta.get("llm_apply_n"),
            "kenlm_apply_n": meta.get("kenlm_apply_n"),
            "kenlm_drop_n": meta.get("kenlm_drop_n"),
        }

        # Record llm_only outputs for later integrity warning.
        key = (topk, gate_tag)
        if mode == "llm_only":
            llm_only_outputs[key] = out_path

        # Integrity warning: if rrf_kenlm == llm_only (same K/gate) for all uids, KenLM may be ineffective.
        if mode == "rrf_kenlm" and key in llm_only_outputs:
            llm_path = llm_only_outputs[key]
            a = _load_hyps_by_uid(llm_path)
            b = _load_hyps_by_uid(out_path)
            common = set(a.keys()) & set(b.keys())
            if common and all(a[u] == b[u] for u in common) and len(common) == len(b):
                msg = f"WARNING: rrf_kenlm output identical to llm_only for K={topk} gate={gate_tag} (uids={len(common)})"
                print("[knobs]", msg)
                summary["warn_identical_to_llm_only"] = True

        exp_id = f"EXP-20251222-knobs-{mode}-k{topk}-{gate_tag}"
        _ledger_append(
            run_id=args.run_id,
            exp_id=exp_id,
            cmd_str=cmd_str,
            mapping_path=args.mapping_path,
            merged_nbest_path=args.merged_nbest_path,
            mode=mode,
            topk=topk,
            rrf_k=args.rrf_k,
            kenlm_model=(args.kenlm_model if mode == "rrf_kenlm" else None),
            kenlm_lambda=(args.kenlm_lambda if mode == "rrf_kenlm" else None),
            gate_max_len=(None if disable_gate else gate_max_len),
            disable_gate=disable_gate,
            out_path=out_path,
            summary=summary,
        )

        manifest_systems.append({"path": out_path, "name": display_name})

    manifest = {
        "run_id": args.run_id,
        "mapping_path": args.mapping_path,
        "test_file": args.test_file,
        "merged_nbest_path": args.merged_nbest_path,
        "len_pen_sweep": args.len_pen_sweep,
        "grid": {
            "modes": modes,
            "topk_list": topks,
            "gate_list": gates,
            "include_gate_off": bool(args.include_gate_off),
            "rrf_k": args.rrf_k,
            "kenlm_lambda": args.kenlm_lambda,
        },
        "table_suggest": {
            "out_csv": "reports_pub/knobs/tableZ_knobs_mc1.csv",
            "out_tex": "reports_pub/knobs/tableZ_knobs_mc1.tex",
            "bootstrap": args.bootstrap,
            "include_llm_calls": True,
        },
        "systems": manifest_systems,
    }
    with open(args.manifest_out, "w") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"[knobs] wrote manifest: {args.manifest_out} (systems={len(manifest_systems)})")


if __name__ == "__main__":
    main()


