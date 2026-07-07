#!/usr/bin/env python
import argparse
import json
import os
import random
from typing import List, Dict, Any


def load_system(path: str) -> List[Dict[str, str]]:
    with open(path, 'r') as f:
        data = json.load(f)
    # Expect either {'systems':{name:[{original,hyp},...]}} or flat list
    if isinstance(data, dict) and 'systems' in data:
        # use the first system arbitrarily
        name = next(iter(data['systems']))
        return data['systems'][name]
    if isinstance(data, list):
        return data
    raise ValueError('Unsupported JSON format')


def seqacc(ref: str, hyp: str) -> float:
    rw = ref.split(); hw = hyp.split()
    if not rw and not hw:
        return 1.0
    # normalized edit accuracy
    import editdistance  # type: ignore
    d = editdistance.eval(rw, hw)
    n = max(len(rw), len(hw)) or 1
    return 1.0 - d / n


def main():
    ap = argparse.ArgumentParser(description='Paired bootstrap CI (SeqAcc)')
    ap.add_argument('--json', type=str, required=True, help='system JSON with [{original,hyp},...] or systems dict')
    ap.add_argument('--metric', type=str, default='seqacc')
    ap.add_argument('--n', type=int, default=1000)
    ap.add_argument('--out', type=str, required=True)
    args = ap.parse_args()

    items = load_system(args.json)
    refs = [it['original'] for it in items]
    hyps = [it['hyp'] for it in items]
    base_scores = [seqacc(r, h) for r, h in zip(refs, hyps)]
    mean = sum(base_scores) / len(base_scores) if base_scores else 0.0

    rng = random.Random(42)
    boots = []
    for _ in range(args.n):
        idx = [rng.randrange(0, len(base_scores)) for __ in range(len(base_scores))]
        val = sum(base_scores[i] for i in idx) / len(idx)
        boots.append(val)
    boots.sort()
    lo = boots[int(0.025 * len(boots))]
    hi = boots[int(0.975 * len(boots))]

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump({'metric': args.metric, 'mean': mean, 'ci95': [lo, hi], 'n': len(base_scores)}, f, indent=2)
    print(f'Wrote CI to {args.out}')


if __name__ == '__main__':
    main()


