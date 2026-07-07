#!/usr/bin/env python
import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser(description='Extract systems-format from reranking_test_*.json')
    ap.add_argument('--rrf_json', type=str, required=True)
    ap.add_argument('--name', type=str, default='rrf_kenlm')
    ap.add_argument('--out', type=str, required=True)
    args = ap.parse_args()

    with open(args.rrf_json, 'r') as f:
        data = json.load(f)
    results = data.get('results', [])
    items = []
    for r in results:
        original = r.get('original')
        hyp = (r.get('llm_reranking') or {}).get('best_match')
        if hyp is None:
            hyp = (r.get('beam_search') or {}).get('best_match', '')
        items.append({'original': original, 'hyp': hyp})
    payload = {'systems': {args.name: items}}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f'Wrote systems to {args.out} (name={args.name}, n={len(items)})')


if __name__ == '__main__':
    main()


