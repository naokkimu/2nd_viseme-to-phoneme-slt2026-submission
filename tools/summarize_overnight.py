#!/usr/bin/env python3

import argparse
import glob
import json
import os
import statistics as st

def load(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)

def _pick(row, keys, default=None):
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    return default

def stats_one(json_path):
    d = load(json_path)
    # Accept multiple schemas
    rows = d.get("rows") or d.get("results") or d.get("data") or d.get("items")
    if not isinstance(rows, list):
        # Fallback: treat full file as a single aggregate with 'avg_improvement'
        avg = d.get("avg_improvement") or d.get("average_improvement")
        if avg is not None:
            return {
                "count": 1,
                "mean": float(avg),
                "median": float(avg),
                "p75": float(avg),
                "improved": int(avg > 0),
                "degraded": int(avg < 0),
                "changed": int(abs(avg) > 1e-9),
                "change_rate": 100.0 if abs(avg) > 1e-9 else 0.0,
                "degrade_rate": 100.0 if avg < 0 else 0.0,
            }
        return {
            "count": 0,
            "mean": 0.0,
            "median": 0.0,
            "p75": 0.0,
            "improved": 0,
            "degraded": 0,
            "changed": 0,
            "change_rate": 0.0,
            "degrade_rate": 0.0,
        }

    impr = []
    chg = imp = deg = 0
    for r in rows:
        # Preferred: direct improvement field (percentage points)
        if isinstance(r, dict) and "improvement" in r:
            try:
                delta = float(r["improvement"])  # already in percentage points
            except Exception:
                delta = None
            if delta is not None:
                impr.append(delta)
                if abs(delta) > 1e-6:
                    chg += 1
                    if delta > 0:
                        imp += 1
                    else:
                        deg += 1
                continue
        # Support either direct acc fields or nested structures
        b = _pick(
            r,
            ["baseline_accuracy", "beam_acc", "beam_accuracy", "match_ratio_beam"],             
        )
        n = _pick(
            r,
            ["new_accuracy", "rerank_acc", "rerank_accuracy", "match_ratio_llm"],               
        )
        if b is None or n is None:
            # try percentage strings and nested schemas {beam_search:{match_ratio}, llm_reranking:{match_ratio}}
            b = _pick(r, ["beam_match_ratio"]) or b                                             
            n = _pick(r, ["llm_match_ratio"]) or n                                              
            if b is None and isinstance(r.get("beam_search"), dict):
                b = r["beam_search"].get("match_ratio")
            if n is None and isinstance(r.get("llm_reranking"), dict):
                n = r["llm_reranking"].get("match_ratio")
        if b is None or n is None:
            continue
        try:
            delta = float(n) - float(b)
            # If these are proportions in [0,1], convert to pt
            if 0.0 <= float(b) <= 1.0 and 0.0 <= float(n) <= 1.0:
                delta *= 100.0
        except Exception:
            continue
        impr.append(delta)
        if abs(delta) > 1e-6:
            chg += 1
            if delta > 0:
                imp += 1
            else:
                deg += 1
    if not impr:
        return {
            "count": 0,
            "mean": 0.0,
            "median": 0.0,
            "p75": 0.0,
            "improved": 0,
            "degraded": 0,
            "changed": 0,
            "change_rate": 0.0,
            "degrade_rate": 0.0,
        }
    return {
        "count": len(impr),
        "mean": st.mean(impr),
        "median": st.median(impr),
        "p75": st.quantiles(impr, n=4)[2] if len(impr) >= 4 else st.mean(impr),
        "improved": imp,
        "degraded": deg,
        "changed": chg,
        "degrade_rate": (deg / max(1, len(impr))) * 100.0,
        "change_rate": (chg / max(1, len(impr))) * 100.0,
    }

def parse_tag(name):
    base = os.path.basename(name)
    tag = base.replace("rerank_", "").replace(".json", "")
    parts = tag.split("_")
    meta = {}
    for p in parts:
        if p.startswith("top"):
            meta["topk"] = int(p[3:])
        elif p.startswith("lam"):
            meta["lambda"] = float(p[3:])
        elif p.startswith("lenle"):
            meta["max_len"] = int(p[5:])
        elif p.startswith("rrfk"):
            meta["rrf_k"] = int(p[4:])
        elif p in ("phn5", "phn6p", "adaptiveLM"):
            meta["lm"] = p
    return meta, tag

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_dir", required=True)
    ap.add_argument("--baseline_json", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--out_best", required=True)
    ap.add_argument("--out_plots", required=True)
    args = ap.parse_args()

    # baseline is optional context; not strictly used
    try:
        _ = load(args.baseline_json)
    except Exception:
        pass

    lines = [
        (
            "tag,topk,lambda,max_len,rrf_k,lm,count,mean_pt,median_pt,p75_pt,"
            "improved,degraded,changed,change_rate,degrade_rate"
        )
    ]
    best = None
    best_key = (-1e9, 0)
    for js in sorted(glob.glob(os.path.join(args.exp_dir, "rerank_*.json"))):
        meta, tag = parse_tag(js)
        s = stats_one(js)
        cols = [
            tag,
            str(meta.get("topk", "")),
            str(meta.get("lambda", "")),
            str(meta.get("max_len", "")),
            str(meta.get("rrf_k", "")),
            str(meta.get("lm", "")),
            str(s["count"]),
            f"{s['mean']:.2f}",
            f"{s['median']:.2f}",
            f"{s['p75']:.2f}",
            str(s["improved"]),
            str(s["degraded"]),
            str(s["changed"]),
            f"{s['change_rate']:.2f}",
            f"{s['degrade_rate']:.2f}",
        ]
        lines.append(",".join(cols))
        key = (s['mean'], s['improved'] - s['degraded'])
        if key > best_key:
            best_key = key
            best = {"tag": tag, "meta": meta, "stats": s, "json": js}

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    with open(args.out_csv, "w") as f:
        f.write("\n".join(lines))
    with open(args.out_best, "w") as f:
        json.dump(best or {}, f, indent=2)

    print(f"Wrote {args.out_csv} and {args.out_best}")

if __name__ == "__main__":
    main()


