#!/usr/bin/env python
import argparse
import csv
import io
import json
import os
from typing import Dict, List, Any, Optional, Tuple
import random


def load_system(path: str, key: Optional[str]) -> Tuple[str, List[Dict[str, str]], Dict[str, Any]]:
    with open(path, "r") as f:
        data = json.load(f)
    meta = data.get("meta", {})
    systems = data.get("systems")
    if not isinstance(systems, dict) or not systems:
        raise SystemExit(f"ERROR: {path} does not contain systems dict")
    sys_key = key or next(iter(systems.keys()))
    if sys_key not in systems:
        raise SystemExit(f"ERROR: system key {sys_key} not found in {path}")
    items = systems[sys_key]
    for it in items:
        if not all(k in it for k in ("original", "hyp")):
            raise SystemExit(f"ERROR: system {sys_key} in {path} missing original/hyp")
    name = sys_key
    return name, items, meta


def seqacc(ref: str, hyp: str) -> float:
    rw = ref.split()
    hw = hyp.split()
    if not rw and not hw:
        return 1.0
    import editdistance  # type: ignore
    d = editdistance.eval(rw, hw)
    n = max(len(rw), len(hw)) or 1
    return 1.0 - d / n


def paired_bootstrap_delta(base_scores: List[float], alt_scores: List[float], n: int = 1000, seed: int = 42) -> Tuple[float, float]:
    rng = random.Random(seed)
    deltas = []
    L = len(base_scores)
    for _ in range(n):
        idx = [rng.randrange(0, L) for __ in range(L)]
        b = sum(base_scores[i] for i in idx) / L
        a = sum(alt_scores[i] for i in idx) / L
        deltas.append(a - b)
    deltas.sort()
    lo = deltas[int(0.025 * len(deltas))]
    hi = deltas[int(0.975 * len(deltas))]
    return lo, hi


def compute_metrics(baseline: List[Dict[str, str]], system: List[Dict[str, str]], n_boot: int = 1000) -> Dict[str, float]:
    refs = [it["original"] for it in baseline]
    hyp_base = [it["hyp"] for it in baseline]
    hyp_sys = [it["hyp"] for it in system]
    n = min(len(refs), len(hyp_base), len(hyp_sys))
    refs, hyp_base, hyp_sys = refs[:n], hyp_base[:n], hyp_sys[:n]
    base_scores = [seqacc(r, h) for r, h in zip(refs, hyp_base)]
    sys_scores = [seqacc(r, h) for r, h in zip(refs, hyp_sys)]
    mean_base = sum(base_scores) / n if n else 0.0
    mean_sys = sum(sys_scores) / n if n else 0.0
    delta = mean_sys - mean_base
    ci_lo, ci_hi = paired_bootstrap_delta(base_scores, sys_scores, n=n_boot)
    changed = sum(1 for hb, hs in zip(hyp_base, hyp_sys) if hb != hs) / n * 100 if n else 0.0
    degrade = sum(1 for b, s in zip(base_scores, sys_scores) if s < b) / n * 100 if n else 0.0
    return {
        "seqacc": mean_sys * 100,
        "delta": delta * 100,
        "ci": (ci_lo * 100, ci_hi * 100),
        "changed": changed,
        "degrade": degrade,
        "n": n,
    }


def render_csv(rows: List[Dict[str, Any]], include_llm_calls: bool = False) -> str:
    """
    Emit a *valid* CSV.
    Note: the CI cell contains a comma, so we must use a CSV writer to ensure quoting.
    """
    header = ["System", "SeqAcc [%]", "ΔSeqAcc vs Beam [pt]", "95% CI (pt)", "Degrade [%]", "Changed [%]"]
    if include_llm_calls:
        header.append("LLM calls [n]")
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(header)
    for r in rows:
        ci = f"[{r['ci_lo']:.2f},{r['ci_hi']:.2f}]"
        row = [
            r["name"],
            f"{r['seqacc']:.2f}",
            f"{r['delta']:.2f}",
            ci,
            f"{r['degrade']:.2f}",
            f"{r['changed']:.2f}",
        ]
        if include_llm_calls:
            # Number of utterances where an LLM-dependent step was attempted.
            # Convention: emitted by src/test_improved_reranking.py as meta.llm_apply_n.
            row.append(str(int(r.get("llm_calls", 0) or 0)))
        w.writerow(row)
    return buf.getvalue()


def render_tex(rows: List[Dict[str, Any]], include_llm_calls: bool = False) -> str:
    lines = []
    lines.append("\\begin{tabular}{lcccccc}" if include_llm_calls else "\\begin{tabular}{lccccc}")
    lines.append("\\toprule")
    if include_llm_calls:
        lines.append("System & SeqAcc (\\%) & $\\Delta$ (pt) & 95\\% CI & Degrade (\\%) & Changed (\\%) & LLM calls \\\\")
    else:
        lines.append("System & SeqAcc (\\%) & $\\Delta$ (pt) & 95\\% CI & Degrade (\\%) & Changed (\\%) \\\\")
    lines.append("\\midrule")
    for r in rows:
        ci = f"[{r['ci_lo']:.2f}, {r['ci_hi']:.2f}]"
        if include_llm_calls:
            llm_calls = int(r.get("llm_calls", 0) or 0)
            lines.append(
                f"{r['name']} & {r['seqacc']:.2f} & {r['delta']:.2f} & {ci} & {r['degrade']:.2f} & {r['changed']:.2f} & {llm_calls} \\\\"
            )
        else:
            lines.append(
                f"{r['name']} & {r['seqacc']:.2f} & {r['delta']:.2f} & {ci} & {r['degrade']:.2f} & {r['changed']:.2f} \\\\"
            )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Generate comparison/ablation tables from systems JSON")
    ap.add_argument("--systems", nargs="+", default=None, help="Paths to systems JSON (first is Beam baseline)")
    ap.add_argument("--system_keys", type=str, default=None, help="Comma-separated system keys aligned to --systems")
    ap.add_argument("--names", type=str, default=None, help="Comma-separated display names aligned to --systems")
    ap.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Optional JSON manifest: {systems:[{path,name?,system_key?},...]} (first is baseline)",
    )
    ap.add_argument("--out_csv", type=str, required=True, help="Output CSV path")
    ap.add_argument("--out_tex", type=str, required=True, help="Output LaTeX path")
    ap.add_argument("--bootstrap", type=int, default=1000, help="Bootstrap samples for CI")
    ap.add_argument("--include_llm_calls", action="store_true", help="Include LLM calls column (meta.llm_apply_n)")
    args = ap.parse_args()

    systems = args.systems or []
    keys: List[Optional[str]] = []
    names: List[str] = []
    if args.manifest:
        with open(args.manifest, "r") as f:
            man = json.load(f)
        if not isinstance(man, dict) or "systems" not in man or not isinstance(man["systems"], list):
            raise SystemExit("ERROR: manifest must be a JSON object with a 'systems' list")
        for it in man["systems"]:
            if not isinstance(it, dict) or "path" not in it:
                raise SystemExit("ERROR: each manifest.systems item must be {path, name?, system_key?}")
            systems.append(str(it["path"]))
            keys.append(it.get("system_key"))
            names.append(str(it.get("name")) if it.get("name") is not None else "")
    else:
        if not systems:
            raise SystemExit("ERROR: --systems is required unless --manifest is provided")
        keys = [k.strip() for k in args.system_keys.split(",")] if args.system_keys else [None] * len(systems)
        names = [n.strip() for n in args.names.split(",")] if args.names else []
        if len(keys) != len(systems):
            raise SystemExit("system_keys count must match systems count")

    loaded = []
    metas = []
    sys_names = []
    for idx, (p, k) in enumerate(zip(systems, keys)):
        name, items, meta = load_system(p, k)
        loaded.append(items)
        metas.append(meta)
        # names: if manifest provided, we stored "" when not present
        disp = None
        if idx < len(names) and names[idx]:
            disp = names[idx]
        sys_names.append(disp if disp else name)

    if not loaded:
        raise SystemExit("No systems loaded")

    baseline = loaded[0]
    rows = []
    for name, items, meta in zip(sys_names, loaded, metas):
        m = compute_metrics(baseline, items, n_boot=args.bootstrap)
        rows.append({
            "name": name,
            "seqacc": m["seqacc"],
            "delta": m["delta"],
            "ci_lo": m["ci"][0],
            "ci_hi": m["ci"][1],
            "degrade": m["degrade"],
            "changed": m["changed"],
            "n": m["n"],
            "llm_calls": meta.get("llm_apply_n", 0) if isinstance(meta, dict) else 0,
        })

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    with open(args.out_csv, "w") as f:
        f.write(render_csv(rows, include_llm_calls=args.include_llm_calls))
    with open(args.out_tex, "w") as f:
        f.write(render_tex(rows, include_llm_calls=args.include_llm_calls))
    print(f"Wrote {args.out_csv} and {args.out_tex} (n={rows[0]['n'] if rows else 0})")


if __name__ == "__main__":
    main()

