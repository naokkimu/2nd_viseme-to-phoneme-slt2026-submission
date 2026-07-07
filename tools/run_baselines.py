#!/usr/bin/env python
import argparse
import json
import os
from typing import List, Dict, Any, Tuple

try:
    import editdistance  # type: ignore
except Exception:
    editdistance = None


def load_nbest(path: str) -> List[Dict[str, Any]]:
    with open(path, 'r') as f:
        return json.load(f)


def rank_weighted_sum(cands: List[Dict[str, Any]], beta: float) -> str:
    # Simple length-normalized scoring: score' = score + beta * (-(len(text.split())))
    # Higher is better
    def s(c):
        return float(c.get('score', 0.0)) - beta * float(len(str(c.get('text','')).split()))
    best = max(cands, key=s)
    return best['text']


def rank_borda(cands: List[Dict[str, Any]]) -> str:
    # Single list → identical to original order; return first text
    return cands[0]['text'] if cands else ''


def rank_mbr(cands: List[Dict[str, Any]]) -> str:
    if not cands:
        return ''
    if editdistance is None:
        return cands[0]['text']
    texts = [c['text'] for c in cands]
    N = len(texts)
    # Use word-level ED by splitting; approximate
    def dist(a: str, b: str) -> int:
        return editdistance.eval(a.split(), b.split())
    best_idx = 0
    best_risk = 1e18
    for i, t in enumerate(texts):
        risk = 0
        for j, u in enumerate(texts):
            if i == j:
                continue
            risk += dist(t, u)
        if risk < best_risk:
            best_risk = risk
            best_idx = i
    return texts[best_idx]


def rank_rover(cands: List[Dict[str, Any]]) -> str:
    # Simple token-level majority vote among top-K (K=10)
    if not cands:
        return ''
    K = min(10, len(cands))
    seqs = [cands[i]['text'].split() for i in range(K)]
    max_len = max(len(s) for s in seqs)
    out: List[str] = []
    for pos in range(max_len):
        counts: Dict[str, int] = {}
        for s in seqs:
            tok = s[pos] if pos < len(s) else ''
            counts[tok] = counts.get(tok, 0) + 1
        best_tok = max(counts.items(), key=lambda x: x[1])[0]
        if best_tok:
            out.append(best_tok)
    return ' '.join(out)


def main():
    ap = argparse.ArgumentParser(description='Run simple baselines over merged n-best')
    ap.add_argument('--nbest', type=str, required=True)
    ap.add_argument('--weighted_sum', action='store_true')
    ap.add_argument('--beta', type=str, default='0.5')
    ap.add_argument('--borda', action='store_true')
    ap.add_argument('--mbr', action='store_true')
    ap.add_argument('--rover', action='store_true')
    ap.add_argument('--out', type=str, required=True)
    args = ap.parse_args()

    data = load_nbest(args.nbest)
    betas = [float(x.strip()) for x in args.beta.split(',') if x.strip()]

    systems: Dict[str, List[Dict[str, str]]] = {}

    # Prepare candidate lists per original
    for rec in data:
        original = rec['original']
        cands = rec.get('candidates', [])
        if not cands:
            continue
        # Ensure descending by score
        cands = sorted(cands, key=lambda c: float(c.get('score', 0.0)), reverse=True)

        if args.weighted_sum:
            for b in betas:
                name = f'weighted_sum_beta{b}'
                pred = rank_weighted_sum(cands, b)
                systems.setdefault(name, []).append({'original': original, 'hyp': pred})

        if args.borda:
            name = 'borda'
            pred = rank_borda(cands)
            systems.setdefault(name, []).append({'original': original, 'hyp': pred})

        if args.mbr:
            name = 'mbr'
            pred = rank_mbr(cands)
            systems.setdefault(name, []).append({'original': original, 'hyp': pred})

        if args.rover:
            name = 'rover'
            pred = rank_rover(cands)
            systems.setdefault(name, []).append({'original': original, 'hyp': pred})

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump({'systems': systems}, f, ensure_ascii=False, indent=2)
    print(f'Wrote baselines to {args.out} (systems={list(systems.keys())})')


if __name__ == '__main__':
    main()


