#!/usr/bin/env python
import argparse
import glob
import json
import os
import re
from typing import Dict, Any, List


TOKEN_PATTERNS = [
    re.compile(r"prompt_tokens\s*[:=]\s*(\d+)", re.I),
    re.compile(r"input_tokens\s*[:=]\s*(\d+)", re.I),
]
COMPL_PATTERNS = [
    re.compile(r"completion_tokens\s*[:=]\s*(\d+)", re.I),
    re.compile(r"output_tokens\s*[:=]\s*(\d+)", re.I),
]
TOTAL_PATTERNS = [
    re.compile(r"total_tokens\s*[:=]\s*(\d+)", re.I),
]
COST_PATTERNS = [
    re.compile(r"cost\s*[:=]\s*\$?([0-9]+(?:\.[0-9]+)?)", re.I),
    re.compile(r"price\s*[:=]\s*\$?([0-9]+(?:\.[0-9]+)?)", re.I),
]


def parse_file(path: str) -> Dict[str, Any]:
    with open(path, 'r', errors='ignore') as f:
        content = f.read()
    prompt = sum(int(m.group(1)) for m in TOKEN_PATTERNS[0].finditer(content))
    if prompt == 0:
        for pat in TOKEN_PATTERNS[1:]:
            prompt += sum(int(m.group(1)) for m in pat.finditer(content))

    completion = sum(int(m.group(1)) for m in COMPL_PATTERNS[0].finditer(content))
    if completion == 0:
        for pat in COMPL_PATTERNS[1:]:
            completion += sum(int(m.group(1)) for m in pat.finditer(content))

    total = sum(int(m.group(1)) for m in TOTAL_PATTERNS[0].finditer(content))
    # best-effort if total not explicitly present
    if total == 0 and (prompt or completion):
        total = prompt + completion

    cost = 0.0
    for pat in COST_PATTERNS:
        for m in pat.finditer(content):
            try:
                cost += float(m.group(1))
            except Exception:
                pass

    return {
        'file': os.path.basename(path),
        'prompt_tokens': prompt,
        'completion_tokens': completion,
        'total_tokens': total,
        'cost_usd': round(cost, 6),
    }


def main():
    ap = argparse.ArgumentParser(description='Aggregate token/cost usage from logs')
    ap.add_argument('--logs', type=str, default='logs/*.log')
    ap.add_argument('--out', type=str, required=True)
    args = ap.parse_args()

    files = sorted(glob.glob(args.logs))
    per_file: List[Dict[str, Any]] = [parse_file(p) for p in files]

    total_prompt = sum(x['prompt_tokens'] for x in per_file)
    total_completion = sum(x['completion_tokens'] for x in per_file)
    total_tokens = sum(x['total_tokens'] for x in per_file)
    total_cost = round(sum(x['cost_usd'] for x in per_file), 6)

    out = {
        'files': per_file,
        'totals': {
            'prompt_tokens': total_prompt,
            'completion_tokens': total_completion,
            'total_tokens': total_tokens,
            'cost_usd': total_cost,
        }
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"Wrote cost report to {args.out}")


if __name__ == '__main__':
    main()


