#!/usr/bin/env python
"""Create custom-token neural-decoder smoke artifacts without modifying source data."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from nltk import distance


TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import run_recoverability_landscape as landscape  # noqa: E402


MAP_DEFAULTS = [
    "src/mappings/identity.json",
    "src/mappings/medium_compression1.json",
    "src/mappings/optimized_weird_split/lexicon_optimized_weird_k8.json",
    "src/mappings/adversarial/lexical_adversarial_k8.json",
    "src/mappings/modality_inspired/modality_bci_motor_articulator.json",
]


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def mapping_lookup(mapping: Dict[str, Any]) -> Dict[str, str]:
    lookup: Dict[str, str] = {}
    for section in ("consonants", "vowels"):
        for token, phonemes in mapping.get(section, {}).items():
            for phoneme in phonemes:
                lookup[phoneme] = token
    return lookup


def token_vocab(mapping: Dict[str, Any]) -> List[str]:
    return sorted(list(mapping.get("consonants", {}).keys()) + list(mapping.get("vowels", {}).keys()))


def first_phonemes(processor: landscape.BeamSearchVisemeProcessor, text: str) -> List[str]:
    phonemes: List[str] = []
    for word in landscape.normalize_text(text).split():
        pronunciations = processor.word_to_phonemes(word)
        if pronunciations:
            phonemes.extend(p.strip("0123456789") for p in pronunciations[0])
    return phonemes


def phoneme_error_rate(processor: landscape.BeamSearchVisemeProcessor, reference: str, hypothesis: str) -> float:
    ref = first_phonemes(processor, reference)
    hyp = first_phonemes(processor, hypothesis)
    if not ref:
        return 1.0
    return distance.edit_distance(ref, hyp) / len(ref)


def token_error_rate(reference: Sequence[str], predicted: Sequence[str]) -> float:
    if not reference:
        return 1.0
    return distance.edit_distance(list(reference), list(predicted)) / len(reference)


def load_external_blockers(expected_repo: Path, speechbci_repo: Path) -> Dict[str, Any]:
    speech_config = speechbci_repo / "NeuralDecoder/neuralDecoder/configs/dataset/speech_release_baseline.yaml"
    private_tf_record_dir = Path("/oak/stanford/groups/henderj/fwillett/speechPaperRelease_08_20/derived/tfRecords")
    return {
        "expected_repo": str(expected_repo),
        "expected_repo_exists": expected_repo.exists(),
        "expected_repo_check_command": f"test -d {expected_repo}",
        "expected_repo_error_if_missing": "path not found" if not expected_repo.exists() else "",
        "speechbci_candidate_repo": str(speechbci_repo),
        "speechbci_candidate_exists": speechbci_repo.exists(),
        "speechbci_dataset_config": str(speech_config),
        "speechbci_dataset_config_exists": speech_config.exists(),
        "speechbci_config_data_dir": str(private_tf_record_dir),
        "speechbci_config_data_dir_exists": private_tf_record_dir.exists(),
        "training_status": "not_run_private_tfrecords_missing" if not private_tf_record_dir.exists() else "not_run_by_default",
        "training_guardrail": "Issue #20 permits only tiny smoke by default; no long training or destructive external repo edits were performed.",
    }


def transform_records(
    mapping_path: Path,
    examples: Sequence[Dict[str, str]],
    beam_width: int,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    mapping = landscape.load_mapping(mapping_path)
    map_id = mapping.get("metadata", {}).get("map_id", mapping_path.stem)
    family = mapping.get("metadata", {}).get("family", landscape.classify_family(mapping_path))
    lookup = mapping_lookup(mapping)
    vocab = token_vocab(mapping)
    token_to_id = {token: idx + 1 for idx, token in enumerate(vocab)}
    processor = landscape.BeamSearchVisemeProcessor(beam_width=beam_width, mapping_file=str(mapping_path))
    dataset_rows: List[Dict[str, Any]] = []
    metric_rows: List[Dict[str, Any]] = []
    for example in examples:
        phonemes = first_phonemes(processor, example["text"])
        tokens = [lookup.get(phoneme, "UNK") for phoneme in phonemes]
        token_ids = [token_to_id.get(token, 0) for token in tokens]
        candidates = processor.process_sentence(example["text"])
        selected = candidates[0][0] if candidates else ""
        # Label roundtrip uses reference token labels as the prediction. This is
        # deliberately not a neural model output; it isolates downstream recovery.
        predicted_tokens = list(tokens)
        dataset_rows.append(
            {
                "uid": example["uid"],
                "source": example["source"],
                "map_id": map_id,
                "mapping_file": str(mapping_path),
                "nClasses": len(vocab) + 1,
                "blank_or_pad_id": 0,
                "text": example["text"],
                "phonemes": phonemes,
                "seqClassIDs_custom_tokens": token_ids,
                "custom_token_labels": tokens,
                "destructive_source_data_change": False,
            }
        )
        metric_rows.append(
            {
                "uid": example["uid"],
                "source": example["source"],
                "map_id": map_id,
                "mapping_family": family,
                "K": len(vocab),
                "nClasses": len(vocab) + 1,
                "recognizer_source": "label_roundtrip_no_neural_model",
                "token_error_rate": token_error_rate(tokens, predicted_tokens),
                "PER_like": phoneme_error_rate(processor, example["text"], selected),
                "recoverability_WER": landscape.wer(example["text"], selected),
                "recoverability_CER": landscape.cer(example["text"], selected),
                "final_WER_connected": None,
                "final_WER_status": "not_connected_to_neural_decoder",
                "reference": example["text"],
                "selected_hyp": selected,
                "candidate_count": len(candidates),
            }
        )
    summary = {
        "map_id": map_id,
        "mapping_file": str(mapping_path),
        "mapping_sha256": landscape.sha256_file(mapping_path),
        "mapping_family": family,
        "K": len(vocab),
        "nClasses": len(vocab) + 1,
        "n_examples": len(examples),
        "recognizer_source": "label_roundtrip_no_neural_model",
        "token_error_rate": mean(row["token_error_rate"] for row in metric_rows),
        "PER_like": mean(row["PER_like"] for row in metric_rows),
        "recoverability_WER": mean(row["recoverability_WER"] for row in metric_rows),
        "recoverability_CER": mean(row["recoverability_CER"] for row in metric_rows),
        "final_WER_connected": None,
        "final_WER_status": "not_connected_to_neural_decoder",
    }
    return summary, dataset_rows, metric_rows


def write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, summaries: Sequence[Dict[str, Any]], blockers: Dict[str, Any]) -> None:
    lines = [
        "# Custom-Token Neural Recognizability Smoke",
        "",
        "This smoke creates non-destructive custom-token label artifacts and separates token-label recognizability from downstream text recoverability.",
        "",
        "## External Decoder Status",
        "",
        f"- Expected repo check: `{blockers['expected_repo_check_command']}` -> {blockers['expected_repo_error_if_missing'] or 'ok'}",
        f"- SpeechBCI candidate repo: `{blockers['speechbci_candidate_repo']}` exists={blockers['speechbci_candidate_exists']}",
        f"- SpeechBCI private TFRecord dir: `{blockers['speechbci_config_data_dir']}` exists={blockers['speechbci_config_data_dir_exists']}",
        f"- Training status: {blockers['training_status']}",
        "",
        "## Metrics",
        "",
    ]
    for row in summaries:
        lines.append(
            f"- {row['map_id']}: K={row['K']}, nClasses={row['nClasses']}, "
            f"token_error_rate={row['token_error_rate']:.4f}, PER_like={row['PER_like']:.4f}, "
            f"recoverability_WER={row['recoverability_WER']:.4f}, final_WER_status={row['final_WER_status']}"
        )
    lines.extend(
        [
            "",
            "Guardrail: token_error_rate here is a label-roundtrip smoke metric, not neural decoder performance. Neural training remains blocked by missing local TFRecords and is not launched by default.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test-file", default="data/train.txt")
    ap.add_argument("--max-examples", type=int, default=2)
    ap.add_argument("--beam-width", type=int, default=30)
    ap.add_argument("--mapping-file", action="append", default=[])
    ap.add_argument("--expected-external-repo", default="/Volumes/ly_backup/lyworks/cpu-local-streaming-neural-to-phoneme-decoding")
    ap.add_argument("--speechbci-repo", default="/Volumes/ly_backup/lyworks/speechBCI")
    ap.add_argument("--out", default="experiments/custom_token_neural/smoke/results.json")
    ap.add_argument("--dataset-jsonl", default="experiments/custom_token_neural/smoke/custom_token_dataset.jsonl")
    ap.add_argument("--summary-csv", default="experiments/custom_token_neural/smoke/neural_token_summary.csv")
    ap.add_argument("--records-csv", default="experiments/custom_token_neural/smoke/neural_token_records.csv")
    ap.add_argument("--report", default="experiments/custom_token_neural/smoke/report.md")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    examples = landscape.load_examples(Path(args.test_file), args.max_examples)
    map_paths = [Path(path) for path in (args.mapping_file or MAP_DEFAULTS) if Path(path).exists()]
    blockers = load_external_blockers(Path(args.expected_external_repo), Path(args.speechbci_repo))
    summaries: List[Dict[str, Any]] = []
    dataset_rows: List[Dict[str, Any]] = []
    metric_rows: List[Dict[str, Any]] = []
    for path in map_paths:
        summary, rows, metrics = transform_records(path, examples, args.beam_width)
        summaries.append(summary)
        dataset_rows.extend(rows)
        metric_rows.extend(metrics)
    payload = {
        "command": " ".join(sys.argv),
        "test_file": args.test_file,
        "test_file_sha256": landscape.sha256_file(Path(args.test_file)),
        "n_examples": len(examples),
        "beam_width": args.beam_width,
        "external_decoder": blockers,
        "map_paths": [str(path) for path in map_paths],
        "summary": summaries,
        "records": metric_rows,
        "dataset_jsonl": args.dataset_jsonl,
        "notes": [
            "Custom-token labels are written to a new artifact only; source data and external repos are not modified.",
            "Label-roundtrip token_error_rate is not neural decoder performance.",
            "Downstream recoverability_WER is computed from the transcript-side decoder for each map.",
        ],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    write_jsonl(Path(args.dataset_jsonl), dataset_rows)
    write_csv(Path(args.summary_csv), summaries)
    write_csv(Path(args.records_csv), metric_rows)
    write_report(Path(args.report), summaries, blockers)
    print(json.dumps({"out": str(out_path), "maps": len(summaries), "dataset_rows": len(dataset_rows)}, indent=2))


if __name__ == "__main__":
    main()
