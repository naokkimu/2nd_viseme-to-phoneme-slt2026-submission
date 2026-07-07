#!/usr/bin/env python
"""Run a no-compression identity-map recoverability smoke benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from nltk import distance


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from beam_search_viseme import BeamSearchVisemeProcessor  # noqa: E402


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s']", "", text)
    return " ".join(text.split())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_examples(path: Path, max_examples: int) -> List[Dict[str, str]]:
    if not path.exists():
        raise SystemExit(f"ERROR: input not found: {path}")

    if path.suffix == ".json":
        with path.open("r") as f:
            payload = json.load(f)
        if isinstance(payload, dict) and "test_cases" in payload:
            payload = payload["test_cases"]
        if not isinstance(payload, list):
            raise SystemExit("ERROR: JSON input must be a list or contain test_cases list.")
        examples = []
        for i, item in enumerate(payload[:max_examples]):
            if not isinstance(item, dict) or "text" not in item:
                raise SystemExit(f"ERROR: JSON item {i} must contain text.")
            examples.append(
                {
                    "uid": str(item.get("uid", f"json_{i:04d}")),
                    "source": str(item.get("source", path.stem)),
                    "text": str(item["text"]),
                }
            )
        return examples

    examples = []
    with path.open("r") as f:
        for i, line in enumerate(f):
            text = line.strip()
            if not text:
                continue
            examples.append({"uid": f"line_{i:04d}", "source": path.stem, "text": text})
            if len(examples) >= max_examples:
                break
    return examples


def first_pronunciation_tokens(processor: BeamSearchVisemeProcessor, text: str) -> List[str]:
    out: List[str] = []
    for word in normalize_text(text).split():
        pronunciations = processor.word_to_phonemes(word)
        if pronunciations:
            out.extend(p.strip("0123456789") for p in pronunciations[0])
    return out


def per(processor: BeamSearchVisemeProcessor, reference: str, hypothesis: str) -> float:
    ref = first_pronunciation_tokens(processor, reference)
    hyp = first_pronunciation_tokens(processor, hypothesis)
    if not ref:
        return 1.0
    return distance.edit_distance(ref, hyp) / len(ref)


def wer(reference: str, hypothesis: str) -> float:
    ref = normalize_text(reference).split()
    hyp = normalize_text(hypothesis).split()
    if not ref:
        return 1.0
    return distance.edit_distance(ref, hyp) / len(ref)


def cer(reference: str, hypothesis: str) -> float:
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    if not ref:
        return 1.0
    return distance.edit_distance(ref, hyp) / len(ref)


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def best_oracle_metrics(
    processor: BeamSearchVisemeProcessor,
    reference: str,
    candidates: Sequence[Tuple[str, float]],
    k: int,
) -> Dict[str, Any]:
    top = candidates[:k]
    wers = [wer(reference, text) for text, _ in top]
    cers = [cer(reference, text) for text, _ in top]
    pers = [per(processor, reference, text) for text, _ in top]
    normalized_ref = normalize_text(reference)
    rank = None
    for i, (text, _score) in enumerate(top, 1):
        if normalize_text(text) == normalized_ref:
            rank = i
            break
    return {
        "wer": min(wers) if wers else 1.0,
        "cer": min(cers) if cers else 1.0,
        "per": min(pers) if pers else 1.0,
        "retained": rank is not None,
        "rank": rank,
    }


def run(args: argparse.Namespace) -> Dict[str, Any]:
    mapping_path = Path(args.mapping_file)
    test_path = Path(args.test_file)
    examples = load_examples(test_path, args.max_examples)
    if not examples:
        raise SystemExit("ERROR: no examples loaded.")

    processor = BeamSearchVisemeProcessor(
        beam_width=args.beam_width,
        mapping_file=str(mapping_path),
        decode_mode=args.decoder,
        exact_topk_K_eval=args.beam_width,
        exact_topk_K_cap=args.exact_topk_K_cap,
        exact_topk_max_candidates_per_word=args.exact_topk_max_candidates_per_word,
    )

    case_results: List[Dict[str, Any]] = []
    start_all = time.perf_counter()
    for example in examples:
        start = time.perf_counter()
        candidates = processor.process_sentence(example["text"])
        latency_sec = time.perf_counter() - start
        best_text = candidates[0][0] if candidates else ""
        oracle_30 = best_oracle_metrics(processor, example["text"], candidates, 30)
        oracle_100 = best_oracle_metrics(processor, example["text"], candidates, 100)
        case_results.append(
            {
                "uid": example["uid"],
                "source": example["source"],
                "reference": example["text"],
                "selected_hyp": best_text,
                "seq_acc": normalize_text(best_text) == normalize_text(example["text"]),
                "wer": wer(example["text"], best_text),
                "cer": cer(example["text"], best_text),
                "per": per(processor, example["text"], best_text),
                "token_error_proxy": per(processor, example["text"], best_text),
                "candidate_count": len(candidates),
                "oracle_at_30": oracle_30,
                "oracle_at_100": oracle_100,
                "latency_sec": latency_sec,
                "top_candidates": [
                    {"text": text, "score": float(score)} for text, score in candidates[: min(10, len(candidates))]
                ],
            }
        )

    elapsed_sec = time.perf_counter() - start_all
    token_set = sorted(set(processor.viseme_map.values()))
    result = {
        "run_id": args.run_id,
        "command": " ".join(sys.argv),
        "mapping": "identity",
        "mapping_file": str(mapping_path),
        "mapping_sha256": sha256_file(mapping_path),
        "n_tokens": len(token_set),
        "tokens": token_set,
        "decoder": args.decoder,
        "beam_width": args.beam_width,
        "test_file": str(test_path),
        "test_file_sha256": sha256_file(test_path),
        "n_examples": len(case_results),
        "llm_calls": 0,
        "paid_llm_calls": False,
        "elapsed_sec": elapsed_sec,
        "average_metrics": {
            "seq_acc": mean(1.0 if c["seq_acc"] else 0.0 for c in case_results),
            "wer": mean(c["wer"] for c in case_results),
            "cer": mean(c["cer"] for c in case_results),
            "per": mean(c["per"] for c in case_results),
            "token_error_proxy": mean(c["token_error_proxy"] for c in case_results),
            "candidate_count": mean(c["candidate_count"] for c in case_results),
            "latency_sec": mean(c["latency_sec"] for c in case_results),
            "oracle_at_30_wer": mean(c["oracle_at_30"]["wer"] for c in case_results),
            "oracle_at_30_retained": mean(1.0 if c["oracle_at_30"]["retained"] else 0.0 for c in case_results),
            "oracle_at_100_wer": mean(c["oracle_at_100"]["wer"] for c in case_results),
            "oracle_at_100_retained": mean(1.0 if c["oracle_at_100"]["retained"] else 0.0 for c in case_results),
        },
        "test_cases": case_results,
    }
    return result


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mapping-file", default="src/mappings/identity.json")
    ap.add_argument("--test-file", default="data/train.txt")
    ap.add_argument("--max-examples", type=int, default=5)
    ap.add_argument("--beam-width", type=int, default=100)
    ap.add_argument("--decoder", choices=["beam", "exact_topk"], default="beam")
    ap.add_argument("--exact_topk_K_cap", type=int, default=20000)
    ap.add_argument("--exact_topk_max_candidates_per_word", type=int, default=200)
    ap.add_argument("--run-id", default="smoke")
    ap.add_argument("--out", default="experiments/identity_upper_bound/smoke/results.json")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    result = run(args)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({"out": str(out_path), "average_metrics": result["average_metrics"]}, indent=2))


if __name__ == "__main__":
    main()
