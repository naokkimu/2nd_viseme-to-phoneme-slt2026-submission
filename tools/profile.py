#!/usr/bin/env python
import argparse
import json
import os
import time
import statistics as stats
from typing import List, Dict, Any


def load_json(path: str):
    with open(path, 'r') as f:
        return json.load(f)


def p50(values: List[float]) -> float:
    return stats.median(values) if values else 0.0


def p95(values: List[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = int(0.95 * (len(s) - 1))
    return s[idx]


def main():
    ap = argparse.ArgumentParser(description='Simple latency profiler over merged n-best')
    ap.add_argument('--test', type=str, required=True, help='refs json (must include duration)')
    ap.add_argument('--nbest', type=str, required=True, help='merged n-best json')
    ap.add_argument('--kenlm', type=str, default='models/phoneme-5gram.klm')
    ap.add_argument('--out', type=str, required=True)
    args = ap.parse_args()

    refs = load_json(args.test)
    nb = load_json(args.nbest)

    # Build maps by original text and take intersection only
    def ref_key(r: Dict[str, Any]) -> str:
        return str(r.get('original') or r.get('text') or r)

    def nb_key(n: Dict[str, Any]) -> str:
        # n-best records may store the reference under 'original'/'ref'/'text'
        return str(n.get('original') or n.get('ref') or n.get('text') or n)

    ref_map: Dict[str, Dict[str, Any]] = {ref_key(r): r for r in refs}
    nb_map: Dict[str, Dict[str, Any]] = {nb_key(n): n for n in nb}
    common_keys = [k for k in ref_map.keys() if k in nb_map]
    if not common_keys:
        raise ValueError('No common items between refs and n-best by original text')

    # Optional KenLM
    kenlm = None
    try:
        import kenlm  # type: ignore
        if os.path.exists(args.kenlm):
            kenlm = kenlm.LanguageModel(args.kenlm)
    except Exception:
        kenlm = None

    per_utt_ms: List[float] = []
    per_utt_ms_beam: List[float] = []
    per_utt_ms_lm: List[float] = []
    per_utt_ms_rrf: List[float] = []
    total_audio_sec = 0.0

    for k in common_keys:
        ref = ref_map[k]
        rec = nb_map[k]
        dur = float(ref.get('duration', 0.0) or 0.0)
        total_audio_sec += max(0.0, dur)
        candidates = rec.get('candidates', [])
        # We do not regenerate beam here; count beam as 0 in this offline profiler
        t0 = time.perf_counter()
        # LM scoring (optional)
        t_lm0 = time.perf_counter()
        lm_scores = None
        if kenlm is not None and candidates:
            texts = [c.get('text', '') for c in candidates]
            # crude tokenization as proxy for phonemes
            lm_scores = []
            for txt in texts:
                toks = txt.split()
                T = max(1, len(toks))
                lp = kenlm.score(' '.join(toks), bos=True, eos=True)
                lm_scores.append(lp / T)
        t_lm1 = time.perf_counter()

        # RRF combine (beam+llm+lm → here beam=rank by given score, llm unavailable so weight=beam+lm)
        t_rrf0 = time.perf_counter()
        if candidates:
            # rank by existing score (higher better assumed)
            scores = [float(c.get('score', 0.0)) for c in candidates]
            order = sorted(range(len(candidates)), key=lambda i: -scores[i])
            # simple RRF with k=60
            k = 60
            fused = []
            for rank, i in enumerate(order):
                s = 1.0 / (k + rank)
                if lm_scores is not None:
                    # add LM rank contribution
                    lm_order = sorted(range(len(candidates)), key=lambda j: -lm_scores[j])
                    lm_rank = lm_order.index(i)
                    s += 1.0 / (k + lm_rank)
                fused.append((i, s))
            fused.sort(key=lambda x: -x[1])
            _ = fused[0]
        t_rrf1 = time.perf_counter()

        t1 = time.perf_counter()
        ms_total = (t1 - t0) * 1000.0
        ms_lm = (t_lm1 - t_lm0) * 1000.0
        ms_rrf = (t_rrf1 - t_rrf0) * 1000.0
        per_utt_ms.append(ms_total)
        per_utt_ms_beam.append(0.0)
        per_utt_ms_lm.append(ms_lm)
        per_utt_ms_rrf.append(ms_rrf)

    rtf = (sum(per_utt_ms) / 1000.0) / max(1e-6, total_audio_sec)
    out = {
        'count': len(per_utt_ms),
        'joined_on': 'original',
        'notes': 'Latency computed on intersection of refs and n-best by original text',
        'audio_sec_total': total_audio_sec,
        'rtf': rtf,
        'per_utt_ms': {
            'p50': p50(per_utt_ms),
            'p95': p95(per_utt_ms)
        },
        'breakdown_ms': {
            'beam': {
                'p50': p50(per_utt_ms_beam), 'p95': p95(per_utt_ms_beam)
            },
            'kenlm': {
                'p50': p50(per_utt_ms_lm), 'p95': p95(per_utt_ms_lm)
            },
            'rrf': {
                'p50': p50(per_utt_ms_rrf), 'p95': p95(per_utt_ms_rrf)
            }
        }
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"Wrote latency to {args.out}")


if __name__ == '__main__':
    main()


