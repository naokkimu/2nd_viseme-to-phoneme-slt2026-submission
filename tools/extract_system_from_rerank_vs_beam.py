#!/usr/bin/env python
import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser(description='Build two-systems JSON: {beam, rrf} from reranking_test_*.json')
    ap.add_argument('--rrf_json', type=str, required=True)
    ap.add_argument('--out', type=str, required=True)
    args = ap.parse_args()

    with open(args.rrf_json, 'r') as f:
        data = json.load(f)
    results = data.get('results', [])
    beam = []
    rrf = []
    for r in results:
        original = r.get('original')
        beam_best = (r.get('beam_search') or {}).get('best_match', '')
        rrf_best = (r.get('llm_reranking') or {}).get('best_match', beam_best)
        beam.append({'original': original, 'hyp': beam_best})
        rrf.append({'original': original, 'hyp': rrf_best})
    payload = {'systems': {'beam': beam, 'rrf_kenlm': rrf}}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f'Wrote systems to {args.out} (beam vs rrf_kenlm, n={len(results)})')


if __name__ == '__main__':
    main()


