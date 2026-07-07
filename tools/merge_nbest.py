#!/usr/bin/env python
import json
import argparse
import os

def load_file(path):
    with open(path, 'r') as f:
        return json.load(f)

def main():
    parser = argparse.ArgumentParser(description='Merge multiple n-best JSON files into one')
    parser.add_argument('inputs', nargs='+', help='Input n-best JSON files')
    parser.add_argument('-o', '--output', required=True, help='Output merged JSON path')
    args = parser.parse_args()

    merged = []
    by_uid = {}

    for p in args.inputs:
        data = load_file(p)
        for rec in data:
            uid = rec.get('uid')
            src = rec.get('source')
            orig = rec.get('original')
            if uid is None or src is None or orig is None:
                raise SystemExit(f"ERROR: record in {p} missing uid/source/original")
            if uid not in by_uid:
                by_uid[uid] = {'source': src, 'original': orig, 'candidates': []}
            by_uid[uid]['candidates'].extend(rec.get('candidates', []))

    for uid, rec in by_uid.items():
        cands = rec['candidates']
        # 重複テキストはベストスコアを保持
        best_by_text = {}
        for c in cands:
            t = c['text']
            s = float(c.get('score', 0.0))
            if (t not in best_by_text) or (s > best_by_text[t]):
                best_by_text[t] = s
        merged.append({
            'uid': uid,
            'source': rec['source'],
            'original': rec['original'],
            'candidates': [ {'text': t, 'score': s} for t, s in best_by_text.items() ]
        })

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)

    print(f'Merged {len(args.inputs)} files → {args.output} ({len(merged)} items)')

if __name__ == '__main__':
    main()


