#!/usr/bin/env python
import argparse
import json
import os
from typing import List, Dict, Any


def load_list_or_cases(path: str) -> List[str]:
    with open(path, 'r') as f:
        data = json.load(f)
    if isinstance(data, list):
        if data and isinstance(data[0], dict) and 'text' in data[0]:
            return [d['text'] for d in data]
        if data and isinstance(data[0], str):
            return data
    if isinstance(data, dict) and 'test_cases' in data:
        return [x.get('target_sentence','') for x in data['test_cases']]
    raise ValueError('Unsupported refs format')


def extract_system(path: str) -> List[str]:
    with open(path, 'r') as f:
        data = json.load(f)
    if isinstance(data, dict) and 'systems' in data:
        # pick first system
        name = next(iter(data['systems']))
        return [it['hyp'] for it in data['systems'][name]]
    if isinstance(data, list):
        return [it['hyp'] for it in data]
    raise ValueError('Unsupported sys format')


def wer(ref: str, hyp: str) -> float:
    rw = ref.split(); hw = hyp.split()
    import editdistance  # type: ignore
    if not rw:
        return 1.0
    d = editdistance.eval(rw, hw)
    return d / len(rw)


def main():
    ap = argparse.ArgumentParser(description='Paired WER stats (MAPSSWE approx summary)')
    ap.add_argument('--refs', type=str, required=True)
    ap.add_argument('--sysA', type=str, required=True)
    ap.add_argument('--sysB', type=str, required=True)
    ap.add_argument('--out', type=str, required=True)
    args = ap.parse_args()

    refs = load_list_or_cases(args.refs)
    A = extract_system(args.sysA)
    B = extract_system(args.sysB)
    n = min(len(refs), len(A), len(B))
    refs, A, B = refs[:n], A[:n], B[:n]

    import numpy as np  # type: ignore
    wA = np.array([wer(r, a) for r, a in zip(refs, A)], dtype=float)
    wB = np.array([wer(r, b) for r, b in zip(refs, B)], dtype=float)
    d = wB - wA
    res = {
        'n': int(n),
        'mean_delta': float(np.mean(d)),
        'median_delta': float(np.median(d)),
        'iqr': [float(np.percentile(d, 25)), float(np.percentile(d, 75))],
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(res, f, indent=2)
    print(f'Wrote paired WER stats to {args.out}')


if __name__ == '__main__':
    main()


