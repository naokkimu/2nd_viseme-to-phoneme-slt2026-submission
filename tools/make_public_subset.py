#!/usr/bin/env python
import argparse
import json
import os
import random
import hashlib
from typing import List, Dict, Any, Optional


def load_corpus_index(index_path: str) -> List[Dict[str, Any]]:
    """
    Load an LRS3/LRS2 index.
    Expected format: list of dicts with at least {'uid': str, 'text': str, 'duration': float}
    Optional: 'start_sec', 'end_sec', 'split'
    """
    if not os.path.exists(index_path):
        raise SystemExit(
            f"ERROR: index not found: {index_path}\n"
            "Provide an LRS3 index JSON (list of {uid,text,duration[,start_sec,end_sec,split]})."
        )
    with open(index_path, "r") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise SystemExit("ERROR: index must be a list of dicts with uid/text/duration.")

    norm: List[Dict[str, Any]] = []
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            raise SystemExit(f"ERROR: index item {i} is not an object.")
        uid = item.get("uid")
        text = item.get("text")
        duration = item.get("duration")
        start = item.get("start_sec")
        end = item.get("end_sec")
        if uid is None or text is None:
            raise SystemExit(f"ERROR: index item {i} missing uid/text.")
        if duration is None:
            if start is not None and end is not None:
                duration = float(end) - float(start)
            else:
                raise SystemExit(f"ERROR: index item {i} missing duration (or start/end).")
        try:
            duration = float(duration)
        except Exception:
            raise SystemExit(f"ERROR: index item {i} has non-numeric duration.")

        norm.append(
            {
                "uid": str(uid),
                "text": str(text),
                "duration": duration,
                "start_sec": float(start) if start is not None else None,
                "end_sec": float(end) if end is not None else None,
                "split": item.get("split"),
            }
        )
    return norm


def filter_and_sample(items: List[Dict[str, Any]], max_dur: float, n: int, seed: int) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    filtered = [it for it in items if it["duration"] <= max_dur]
    if len(filtered) < n:
        raise SystemExit(f"ERROR: only {len(filtered)} items <= {max_dur}s; need {n}.")
    return rng.sample(filtered, n)


def sha256_uids(examples: List[Dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for uid in sorted(ex["uid"] for ex in examples):
        h.update(uid.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def write_subset(examples: List[Dict[str, Any]], out_path: str, max_dur: float, seed: int, index_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    payload = []
    for ex in examples:
        entry = {
            "uid": ex["uid"],
            "source": "LRS3",
            "text": ex["text"],
        }
        if ex.get("split") is not None:
            entry["split"] = ex["split"]
        if ex.get("start_sec") is not None:
            entry["start_sec"] = ex["start_sec"]
        if ex.get("end_sec") is not None:
            entry["end_sec"] = ex["end_sec"]
        entry["duration_sec"] = ex["duration"]
        payload.append(entry)

    with open(out_path, "w") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    manifest = {
        "source": "LRS3",
        "index": os.path.abspath(index_path),
        "n": len(payload),
        "seed": seed,
        "max_dur": max_dur,
        "uid_sha256": sha256_uids(examples),
    }
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser(description="Deterministic public subset extractor (LRS3/LRS2)")
    ap.add_argument("--corpus", type=str, required=True, choices=["LRS3", "LRS2"])
    ap.add_argument("--index", type=str, default=None, help="Path to corpus index JSON (list of {uid,text,duration,...})")
    ap.add_argument("--max_dur", type=float, required=True, help="Max utterance duration in seconds")
    ap.add_argument("--n", type=int, required=True, help="Number of utterances")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    default_index = f"data/{args.corpus.lower()}_index.json"
    index_path = args.index or default_index
    items = load_corpus_index(index_path)

    subset = filter_and_sample(items, args.max_dur, args.n, args.seed)
    write_subset(subset, args.out, args.max_dur, args.seed, index_path)
    print(f"Wrote {len(subset)} items to {args.out} (uid/source/text enforced)")


if __name__ == '__main__':
    main()


