#!/usr/bin/env python
import argparse
import json
import os
from typing import List, Dict, Any, Tuple


def load_pairs(path: str) -> List[Tuple[str, str]]:
    with open(path, 'r') as f:
        data = json.load(f)
    if isinstance(data, dict) and 'systems' in data:
        # pick the first system
        name = next(iter(data['systems']))
        items = data['systems'][name]
    else:
        items = data
    return [(it['original'], it['hyp']) for it in items]


def exact_acc(ref: str, hyp: str) -> int:
    return int(ref.strip() == hyp.strip())


def mcnemar_from_two(sysA: List[Tuple[str, str]], sysB: List[Tuple[str, str]]):
    # Build 2x2 table on exact match flips
    b01 = b10 = 0
    for (ra, ha), (rb, hb) in zip(sysA, sysB):
        assert ra == rb
        a = exact_acc(ra, ha)
        b = exact_acc(rb, hb)
        if a == 0 and b == 1:
            b01 += 1
        elif a == 1 and b == 0:
            b10 += 1
    # exact binomial test p=0.5 over min(b01,b10)
    from math import comb
    n = b01 + b10
    p = 0.0
    k = min(b01, b10)
    for i in range(0, k + 1):
        p += comb(n, i) * (0.5 ** n)
    return {'b01': b01, 'b10': b10, 'n': n, 'p_exact': p}


def main():
    ap = argparse.ArgumentParser(description='McNemar exact test on ExactAcc flips')
    ap.add_argument('--jsonA', type=str, required=False)
    ap.add_argument('--jsonB', type=str, required=False)
    ap.add_argument('--json', type=str, required=False, help='single file with systems dict; use first two systems')
    ap.add_argument('--out', type=str, required=True)
    args = ap.parse_args()

    if args.json:
        with open(args.json, 'r') as f:
            data = json.load(f)
        names = list(data['systems'].keys())
        assert len(names) >= 2
        sysA = [(it['original'], it['hyp']) for it in data['systems'][names[0]]]
        sysB = [(it['original'], it['hyp']) for it in data['systems'][names[1]]]
    else:
        sysA = load_pairs(args.jsonA)
        sysB = load_pairs(args.jsonB)

    res = mcnemar_from_two(sysA, sysB)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(res, f, indent=2)
    print(f'Wrote McNemar to {args.out}')


if __name__ == '__main__':
    main()


