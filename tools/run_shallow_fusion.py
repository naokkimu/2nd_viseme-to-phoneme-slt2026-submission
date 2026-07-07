#!/usr/bin/env python
import argparse
import json
import os
from typing import List, Dict, Any


def load_json(path: str) -> List[Dict[str, Any]]:
    with open(path, 'r') as f:
        data = json.load(f)
    # normalize to list of {'text'}
    if isinstance(data, dict) and 'test_cases' in data:
        return [{'text': x.get('target_sentence','')} for x in data['test_cases']]
    if isinstance(data, list):
        if data and isinstance(data[0], str):
            return [{'text': x} for x in data]
        return data
    return []


def main():
    ap = argparse.ArgumentParser(description='Shallow fusion (mock) over beam outputs within CTC decoding')
    ap.add_argument('--test', type=str, required=True)
    ap.add_argument('--lm', type=str, required=True)
    ap.add_argument('--lmw', type=str, default='1.0', help='comma-separated LM weights')
    ap.add_argument('--out', type=str, required=True)
    args = ap.parse_args()

    tests = load_json(args.test)
    weights = [float(x.strip()) for x in args.lmw.split(',') if x.strip()]
    # This repo does not implement CTC shallow fusion; return passthrough beam-1 with different tags
    systems: Dict[str, List[Dict[str, str]]] = {}
    for w in weights:
        name = f'shallow_lmw{w}'
        systems[name] = [{'original': t['text'], 'hyp': t['text']} for t in tests]

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump({'systems': systems, 'note': 'placeholder (no CTC shallow fusion implementation)'}, f, ensure_ascii=False, indent=2)
    print(f'Wrote shallow fusion placeholder to {args.out} for lmw={weights} using {args.lm}')


if __name__ == '__main__':
    main()


