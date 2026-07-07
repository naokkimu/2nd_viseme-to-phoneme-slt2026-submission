#!/usr/bin/env python
"""Ingest public TeamCyber SpeechBCI sample outputs into reproducible artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


DEFAULT_REPO = "CIBR-Okubo-Lab/speechBCI_2024"
DEFAULT_REF = "main"
SAMPLE_DIR = "notebooks/samples"
TEST_FILES = {
    "reference": "target_test.txt",
    "model1": "model1_test.txt",
    "model2": "model2_test.txt",
}
COMPETITION_FILES = {
    "model1": "model1_competition.txt",
    "model2": "model2_competition.txt",
    "llama2chat_ensemble": "Llama2chat_ensemble.txt",
}


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s']", "", text)
    return " ".join(text.split())


def edit_distance(a: List[str], b: List[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, atok in enumerate(a, 1):
        curr = [i]
        for j, btok in enumerate(b, 1):
            cost = 0 if atok == btok else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def wer(reference: str, hypothesis: str) -> float:
    ref = normalize_text(reference).split()
    hyp = normalize_text(hypothesis).split()
    if not ref:
        return 1.0
    return edit_distance(ref, hyp) / len(ref)


def raw_url(repo: str, ref: str, path: str) -> str:
    return f"https://raw.githubusercontent.com/{repo}/{ref}/{path}"


def fetch_text(url: str) -> str:
    with urllib.request.urlopen(url, timeout=30) as response:
        return response.read().decode("utf-8")


def load_lines(repo: str, ref: str, filename: str) -> Dict[str, Any]:
    path = f"{SAMPLE_DIR}/{filename}"
    url = raw_url(repo, ref, path)
    text = fetch_text(url)
    lines = [line.strip() for line in text.splitlines()]
    return {
        "path": path,
        "url": url,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "lines": lines,
    }


def require_equal_lengths(named_lines: Dict[str, List[str]], context: str) -> int:
    lengths = {name: len(lines) for name, lines in named_lines.items()}
    if len(set(lengths.values())) != 1:
        raise SystemExit(f"ERROR: {context} line counts differ: {lengths}")
    return next(iter(lengths.values()))


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def build_test_examples(loaded: Dict[str, Dict[str, Any]], max_examples: int) -> List[Dict[str, Any]]:
    lines = {name: loaded[name]["lines"] for name in TEST_FILES}
    n_total = require_equal_lengths(lines, "test samples")
    examples = []
    for idx in range(min(max_examples, n_total)):
        reference = lines["reference"][idx]
        candidates = {
            "model1": lines["model1"][idx],
            "model2": lines["model2"][idx],
        }
        scored = {
            name: {
                "text": text,
                "wer": wer(reference, text),
                "source_path": loaded[name]["path"],
            }
            for name, text in candidates.items()
        }
        best_name = min(scored, key=lambda name: (scored[name]["wer"], name))
        examples.append(
            {
                "example_id": f"teamcyber_test_{idx:04d}",
                "split": "test_sample",
                "reference": reference,
                "candidate_outputs": scored,
                "selected_output": {
                    "method": "oracle_best_of_public_model1_model2",
                    "model": best_name,
                    "text": scored[best_name]["text"],
                    "wer": scored[best_name]["wer"],
                },
                "stage_frame": [
                    {
                        "stage": "neural_model_candidate",
                        "description": "Public TeamCyber neural decoder output before external selection.",
                        "outputs": ["model1", "model2"],
                    },
                    {
                        "stage": "candidate_selection_upper_bound",
                        "description": "Reference-aware best-of-two diagnostic; not a deployable LLM result.",
                        "outputs": [best_name],
                    },
                ],
            }
        )
    return examples


def build_competition_examples(loaded: Dict[str, Dict[str, Any]], max_examples: int) -> List[Dict[str, Any]]:
    lines = {name: loaded[name]["lines"] for name in COMPETITION_FILES}
    n_total = require_equal_lengths(lines, "competition samples")
    examples = []
    for idx in range(min(max_examples, n_total)):
        examples.append(
            {
                "example_id": f"teamcyber_competition_{idx:04d}",
                "split": "competition_sample",
                "reference": None,
                "candidate_outputs": {
                    name: {
                        "text": lines[name][idx],
                        "source_path": loaded[name]["path"],
                    }
                    for name in ("model1", "model2")
                },
                "selected_output": {
                    "method": "llama2chat_ensemble_public_sample",
                    "text": lines["llama2chat_ensemble"][idx],
                    "source_path": loaded["llama2chat_ensemble"]["path"],
                },
                "stage_frame": [
                    {
                        "stage": "neural_model_candidates",
                        "description": "Two public TeamCyber model outputs.",
                        "outputs": ["model1", "model2"],
                    },
                    {
                        "stage": "llm_ensemble_selection",
                        "description": "Public Llama2-chat ensemble output supplied by TeamCyber.",
                        "outputs": ["llama2chat_ensemble"],
                    },
                ],
            }
        )
    return examples


def summarize(test_examples: List[Dict[str, Any]], competition_examples: List[Dict[str, Any]]) -> Dict[str, Any]:
    model1_wers = [ex["candidate_outputs"]["model1"]["wer"] for ex in test_examples]
    model2_wers = [ex["candidate_outputs"]["model2"]["wer"] for ex in test_examples]
    selected_wers = [ex["selected_output"]["wer"] for ex in test_examples]
    return {
        "test_examples": len(test_examples),
        "competition_examples": len(competition_examples),
        "model1_test_wer": mean(model1_wers),
        "model2_test_wer": mean(model2_wers),
        "oracle_best_of_two_test_wer": mean(selected_wers),
        "llm_ensemble_reference_available": False,
        "claim_scope": "Public TeamCyber participant evidence only; not this repository's neural result and not evidence for custom token maps.",
    }


def write_report(path: Path, artifact_path: Path, summary: Dict[str, Any], sources: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    source_lines = "\n".join(f"- `{src['path']}`: {src['url']}" for src in sources)
    text = f"""# TeamCyber Public Sample Ingestion

This report summarizes public sample outputs from TeamCyber's SpeechBCI 2024 repository. These are public participant outputs, not neural results produced by this repository.

## Artifact

- Machine-readable artifact: `{artifact_path}`
- Test examples with references: {summary['test_examples']}
- Competition examples with public Llama2-chat ensemble output and no reference: {summary['competition_examples']}

## Smoke Metrics

- Model 1 test WER: {summary['model1_test_wer']:.4f}
- Model 2 test WER: {summary['model2_test_wer']:.4f}
- Reference-aware best-of-two test WER: {summary['oracle_best_of_two_test_wer']:.4f}

The best-of-two value is a diagnostic upper bound over public model outputs, not an LLM deployment result. The public Llama2-chat ensemble samples are preserved for stage-framing examples, but no reference text is available for those competition examples.

## Stage-Framing Use

The artifact separates neural model candidates from candidate selection. It can support a paper table that distinguishes model output generation, ensemble/reranking, and final selected text without claiming that TeamCyber validates this project's custom token mappings.

## Sources

{source_lines}
"""
    path.write_text(text)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--ref", default=DEFAULT_REF)
    ap.add_argument("--max-examples", type=int, default=5)
    ap.add_argument("--out", default="experiments/teamcyber_public_samples/smoke/artifact.json")
    ap.add_argument("--report", default="reports/teamcyber_public_samples/smoke_summary.md")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    loaded_test = {
        name: load_lines(args.repo, args.ref, filename)
        for name, filename in TEST_FILES.items()
    }
    loaded_competition = {
        name: load_lines(args.repo, args.ref, filename)
        for name, filename in COMPETITION_FILES.items()
    }

    test_examples = build_test_examples(loaded_test, args.max_examples)
    competition_examples = build_competition_examples(loaded_competition, args.max_examples)
    summary = summarize(test_examples, competition_examples)
    loaded_sources = {
        **{f"test_{k}": v for k, v in loaded_test.items()},
        **{f"competition_{k}": v for k, v in loaded_competition.items()},
    }
    sources = [
        {
            "role": name,
            "path": value["path"],
            "url": value["url"],
            "sha256": value["sha256"],
            "line_count": len(value["lines"]),
        }
        for name, value in sorted(loaded_sources.items())
    ]
    artifact = {
        "source_repo": args.repo,
        "source_ref": args.ref,
        "source_url": f"https://github.com/{args.repo}",
        "source_description": "Second-place Brain-to-Text Benchmark 2024 solution submitted by TeamCyber.",
        "command": " ".join(sys.argv),
        "summary": summary,
        "sources": sources,
        "examples": test_examples + competition_examples,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifact, indent=2))
    report_path = Path(args.report)
    write_report(report_path, out_path, summary, sources)
    print(json.dumps({"out": str(out_path), "report": str(report_path), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
