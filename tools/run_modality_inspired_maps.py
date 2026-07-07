#!/usr/bin/env python
"""Create and evaluate modality-inspired token maps."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence


TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import run_recoverability_landscape as landscape  # noqa: E402


VOWELS = landscape.VOWELS
CONSONANTS = [p for p in landscape.PHONEMES if p not in VOWELS]


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def identity_groups(items: Sequence[str]) -> Dict[str, List[str]]:
    return {p: [p] for p in sorted(items)}


def split_sections(groups: Dict[str, Sequence[str]]) -> tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    consonants: Dict[str, List[str]] = {}
    vowels: Dict[str, List[str]] = {}
    assigned = set()
    for key, phonemes in groups.items():
        members = sorted(set(phonemes))
        assigned.update(members)
        if all(p in VOWELS for p in members):
            vowels[key] = members
        else:
            consonants[key] = members
    for phoneme in landscape.PHONEMES:
        if phoneme not in assigned:
            (vowels if phoneme in VOWELS else consonants)[phoneme] = [phoneme]
    return consonants, vowels


def payload(map_id: str, modality: str, assumptions: List[str], groups: Dict[str, Sequence[str]]) -> Dict[str, Any]:
    consonants, vowels = split_sections(groups)
    return {
        "metadata": {
            "map_id": map_id,
            "family": "modality_inspired",
            "modality": modality,
            "assumptions": assumptions,
            "n_tokens": len(consonants) + len(vowels),
            "generation": "deterministic hypothesis map; transcript-only recoverability profile, not neural separability evidence",
            "claim_guardrail": "Do not claim modality-optimal tokenization without empirical recognizer evidence.",
        },
        "consonants": consonants,
        "vowels": vowels,
    }


def modality_maps() -> List[Dict[str, Any]]:
    return [
        payload(
            "modality_lip_viseme",
            "lip_reading_viseme",
            [
                "Groups emphasize broad visible lip/face articulation.",
                "Voicing and many internal tongue distinctions are not assumed visible.",
            ],
            {
                "lip_stop": ["P", "B", "M"],
                "labiodental": ["F", "V"],
                "rounded_glide": ["W"],
                "dental_visible": ["TH", "DH"],
                "alveolar": ["T", "D", "S", "Z", "N", "L", "R"],
                "postalveolar": ["SH", "ZH", "CH", "JH"],
                "velar_glottal": ["K", "G", "NG", "HH"],
                "palatal": ["Y"],
                "vowel_open": ["AA", "AE", "AO"],
                "vowel_mid": ["AH", "ER", "EH", "EY", "OW"],
                "vowel_high": ["IH", "IY", "UH", "UW"],
                "vowel_diphthong": ["AW", "AY", "OY"],
            },
        ),
        payload(
            "modality_emg_muscle",
            "emg_articulatory_muscle",
            [
                "Groups approximate muscle-region activation: lips, jaw/vowel opening, tongue tip, tongue body, velum, laryngeal.",
                "This is not an EMG classifier result; it is a recoverability stress profile.",
            ],
            {
                "lips": ["P", "B", "M", "F", "V", "W"],
                "tongue_tip": ["T", "D", "S", "Z", "TH", "DH", "N", "L", "R"],
                "tongue_body": ["K", "G", "NG", "SH", "ZH", "CH", "JH", "Y"],
                "laryngeal": ["HH"],
                "jaw_open_vowels": ["AA", "AE", "AO", "AW", "AY"],
                "mid_vowels": ["AH", "ER", "EH", "EY", "OW", "OY"],
                "high_vowels": ["IH", "IY", "UH", "UW"],
            },
        ),
        payload(
            "modality_ultrasound_tongue",
            "ultrasound_tongue_shape",
            [
                "Groups emphasize tongue body/tip shape and backness.",
                "Lip-only and laryngeal distinctions are intentionally coarse.",
            ],
            {
                "tongue_tip_coronal": ["T", "D", "S", "Z", "TH", "DH", "N", "L", "R"],
                "tongue_blade_postalveolar": ["SH", "ZH", "CH", "JH", "Y"],
                "tongue_dorsal": ["K", "G", "NG"],
                "non_tongue_labial_glottal": ["P", "B", "M", "F", "V", "W", "HH"],
                "front_vowels": ["AE", "EH", "EY", "IH", "IY"],
                "central_vowels": ["AH", "ER"],
                "back_vowels": ["AA", "AO", "OW", "UH", "UW"],
                "diphthongs": ["AW", "AY", "OY"],
            },
        ),
        payload(
            "modality_bci_motor_articulator",
            "bci_motor_articulator",
            [
                "Groups approximate high-level articulator motor commands.",
                "No private patient or neural data is used.",
            ],
            {
                "lip_motor": ["P", "B", "M", "F", "V", "W"],
                "tongue_tip_motor": ["T", "D", "S", "Z", "TH", "DH", "N", "L", "R"],
                "tongue_body_motor": ["K", "G", "NG", "SH", "ZH", "CH", "JH", "Y"],
                "larynx_motor": ["HH"],
                "vowel_open_motor": ["AA", "AE", "AO", "AW"],
                "vowel_front_motor": ["EH", "EY", "IH", "IY", "AY", "OY"],
                "vowel_back_round_motor": ["OW", "UH", "UW"],
                "vowel_central_motor": ["AH", "ER"],
            },
        ),
        payload(
            "modality_generic_articulatory",
            "generic_articulatory",
            [
                "Groups preserve broad place/manner-like articulatory categories.",
                "This is a generic articulatory baseline, not tied to one sensor.",
            ],
            {
                "stops": ["P", "B", "T", "D", "K", "G"],
                "fricatives": ["F", "V", "TH", "DH", "S", "Z", "SH", "ZH", "HH"],
                "affricates": ["CH", "JH"],
                "nasals": ["M", "N", "NG"],
                "liquids_glides": ["L", "R", "W", "Y"],
                "front_vowels": ["AE", "EH", "EY", "IH", "IY"],
                "central_vowels": ["AH", "ER"],
                "back_vowels": ["AA", "AO", "OW", "UH", "UW"],
                "diphthongs": ["AW", "AY", "OY"],
            },
        ),
    ]


def ensure_maps(out_dir: Path) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for item in modality_maps():
        path = out_dir / f"{item['metadata']['map_id']}.json"
        path.write_text(json.dumps(item, indent=2))
        paths.append(path)
    return paths


def annotate(summary: Dict[str, Any], records: List[Dict[str, Any]], mapping: Dict[str, Any]) -> None:
    meta = mapping.get("metadata", {})
    summary["modality"] = meta.get("modality", "")
    summary["assumptions"] = " | ".join(meta.get("assumptions", []))
    summary["claim_guardrail"] = meta.get("claim_guardrail", "")
    for row in records:
        row["modality"] = summary["modality"]


def add_control_labels(summaries: List[Dict[str, Any]]) -> None:
    for row in summaries:
        family = row.get("mapping_family", "")
        if family == "modality_inspired":
            row["comparison_role"] = "modality_inspired"
        elif family in {"random_balanced", "random_unbalanced"}:
            row["comparison_role"] = "random_matched_or_near_k"
        elif family == "lexicon_optimized_weird":
            row["comparison_role"] = "optimized_control"
        elif family == "lexical_adversarial":
            row["comparison_role"] = "adversarial_control"
        elif family == "identity":
            row["comparison_role"] = "identity_control"
        else:
            row["comparison_role"] = "designed_control"


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, summaries: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Modality-Inspired Map Comparison",
        "",
        "These are transcript-only recoverability profiles for hypothesis maps. They do not establish modality-optimal or neural separability claims.",
        "",
        "## Recoverability Profiles",
        "",
    ]
    for row in sorted(summaries, key=lambda r: (r["comparison_role"], r["WER"], -r["compression_rate"])):
        lines.append(
            f"- {row['mapping']} ({row['comparison_role']}): K={row['K']}, "
            f"compression={row['compression_rate']:.4f}, WER={row['WER']:.4f}, "
            f"Oracle@100={row.get('Oracle@100_WER')}, candidate_count={row['candidate_count']:.1f}"
        )
    lines.extend(["", "## Assumptions", ""])
    for row in summaries:
        if row.get("comparison_role") == "modality_inspired":
            lines.append(f"- {row['mapping']}: {row.get('assumptions', '')}")
    lines.extend(["", "Paper wording: describe these as modality-inspired recoverability profiles only."])
    path.write_text("\n".join(lines))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test-file", default="data/train.txt")
    ap.add_argument("--max-examples", type=int, default=3)
    ap.add_argument("--beam-width", type=int, default=30)
    ap.add_argument("--map-dir", default="src/mappings/modality_inspired")
    ap.add_argument("--out", default="experiments/modality_inspired/smoke/results.json")
    ap.add_argument("--summary-csv", default="experiments/modality_inspired/smoke/modality_summary.csv")
    ap.add_argument("--records-csv", default="experiments/modality_inspired/smoke/modality_records.csv")
    ap.add_argument("--report", default="experiments/modality_inspired/smoke/report.md")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    modality_paths = ensure_maps(Path(args.map_dir))
    control_paths = [
        Path("src/mappings/identity.json"),
        Path("src/mappings/random_distribution/random_balanced_k8_seed7.json"),
        Path("src/mappings/optimized_weird/lexicon_optimized_weird_k8.json"),
        Path("src/mappings/adversarial/lexical_adversarial_k8.json"),
    ]
    paths = modality_paths + [path for path in control_paths if path.exists()]
    examples = landscape.load_examples(Path(args.test_file), args.max_examples)
    summaries: List[Dict[str, Any]] = []
    records: List[Dict[str, Any]] = []
    for path in paths:
        mapping = landscape.load_mapping(path)
        summary, map_records = landscape.evaluate_mapping(path, examples, args.beam_width)
        annotate(summary, map_records, mapping)
        summaries.append(summary)
        records.extend(map_records)
    add_control_labels(summaries)
    payload = {
        "command": " ".join(sys.argv),
        "test_file": args.test_file,
        "test_file_sha256": landscape.sha256_file(Path(args.test_file)),
        "n_examples": len(examples),
        "beam_width": args.beam_width,
        "map_paths": [str(path) for path in paths],
        "summary": summaries,
        "records": records,
        "notes": [
            "Modality-inspired maps are explicit hypotheses, not empirical sensor or neural optimality results.",
            "No private patient data, neural training, or LLM calls are used.",
            "Random/optimized/adversarial controls are included for recoverability context.",
        ],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    write_csv(Path(args.summary_csv), summaries)
    write_csv(Path(args.records_csv), records)
    write_report(Path(args.report), summaries)
    print(json.dumps({"out": str(out_path), "summary_rows": len(summaries), "records": len(records)}, indent=2))


if __name__ == "__main__":
    main()
