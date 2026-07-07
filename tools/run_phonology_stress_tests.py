#!/usr/bin/env python
"""Generate phonological stress-test maps and evaluate recoverability."""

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


PHONEMES = landscape.PHONEMES
VOWELS = landscape.VOWELS
CONSONANTS = [p for p in PHONEMES if p not in VOWELS]

PLACE_GROUPS = {
    "bilabial": ["B", "M", "P", "W"],
    "labiodental": ["F", "V"],
    "dental": ["DH", "TH"],
    "alveolar": ["D", "L", "N", "R", "S", "T", "Z"],
    "postalveolar": ["CH", "JH", "SH", "ZH"],
    "palatal": ["Y"],
    "velar": ["G", "K", "NG"],
    "glottal": ["HH"],
}

MANNER_GROUPS = {
    "stop": ["B", "D", "G", "K", "P", "T"],
    "affricate": ["CH", "JH"],
    "fricative": ["DH", "F", "HH", "S", "SH", "TH", "V", "Z", "ZH"],
    "nasal": ["M", "N", "NG"],
    "liquid": ["L", "R"],
    "glide": ["W", "Y"],
}

VOICING_PAIRS = [
    ["B", "P"],
    ["D", "T"],
    ["G", "K"],
    ["DH", "TH"],
    ["V", "F"],
    ["Z", "S"],
    ["ZH", "SH"],
    ["JH", "CH"],
]


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def identity_groups(items: Sequence[str]) -> Dict[str, List[str]]:
    return {phoneme: [phoneme] for phoneme in items}


def mapping_payload(map_id: str, map_type: str, description: str, consonants: Dict[str, List[str]], vowels: Dict[str, List[str]]) -> Dict[str, Any]:
    return {
        "metadata": {
            "map_id": map_id,
            "family": "phonology_stress_test",
            "map_type": map_type,
            "description": description,
            "n_tokens": len(consonants) + len(vowels),
            "generation": "deterministic phonological stress-test map",
        },
        "consonants": consonants,
        "vowels": vowels,
    }


def grouped_consonants(prefix: str, groups: Dict[str, List[str]]) -> Dict[str, List[str]]:
    seen = {phoneme for members in groups.values() for phoneme in members}
    out = {f"{prefix}_{name}": sorted(members) for name, members in groups.items()}
    for phoneme in CONSONANTS:
        if phoneme not in seen:
            out[phoneme] = [phoneme]
    return out


def voicing_collapsed_consonants() -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    seen = set()
    for pair in VOICING_PAIRS:
        key = "voicing_" + "_".join(pair)
        out[key] = sorted(pair)
        seen.update(pair)
    for phoneme in CONSONANTS:
        if phoneme not in seen:
            out[phoneme] = [phoneme]
    return out


def stress_maps() -> List[Dict[str, Any]]:
    return [
        mapping_payload(
            "stress_vowels_collapsed_consonants_preserved",
            "vowel_collapse",
            "All vowels collapse to one token while consonants remain distinct.",
            identity_groups(CONSONANTS),
            {"V_COLLAPSED": sorted(VOWELS)},
        ),
        mapping_payload(
            "stress_consonants_collapsed_vowels_preserved",
            "consonant_collapse",
            "All consonants collapse to one token while vowels remain distinct.",
            {"C_COLLAPSED": sorted(CONSONANTS)},
            identity_groups(sorted(VOWELS)),
        ),
        mapping_payload(
            "stress_place_preserved_manner_collapsed",
            "place_preserved",
            "Consonants collapse by broad place of articulation; vowels remain distinct.",
            grouped_consonants("place", PLACE_GROUPS),
            identity_groups(sorted(VOWELS)),
        ),
        mapping_payload(
            "stress_manner_preserved_place_collapsed",
            "manner_preserved",
            "Consonants collapse by broad manner of articulation; vowels remain distinct.",
            grouped_consonants("manner", MANNER_GROUPS),
            identity_groups(sorted(VOWELS)),
        ),
        mapping_payload(
            "stress_voicing_collapsed",
            "voicing_collapse",
            "Common voiced/unvoiced consonant pairs collapse; vowels and unpaired consonants remain distinct.",
            voicing_collapsed_consonants(),
            identity_groups(sorted(VOWELS)),
        ),
        mapping_payload(
            "stress_nasality_collapsed",
            "nasality_collapse",
            "Nasal consonants collapse; vowels and non-nasal consonants remain distinct.",
            {**{p: [p] for p in CONSONANTS if p not in {"M", "N", "NG"}}, "NASAL_COLLAPSED": ["M", "N", "NG"]},
            identity_groups(sorted(VOWELS)),
        ),
    ]


def ensure_maps(out_dir: Path) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for payload in stress_maps():
        path = out_dir / f"{payload['metadata']['map_id']}.json"
        path.write_text(json.dumps(payload, indent=2))
        paths.append(path)
    return paths


def annotate_map_type(summary: Dict[str, Any], records: List[Dict[str, Any]], mapping: Dict[str, Any]) -> None:
    meta = mapping.get("metadata", {})
    summary["map_type"] = meta.get("map_type", summary.get("mapping_family", "unknown"))
    summary["description"] = meta.get("description", "")
    for row in records:
        row["map_type"] = summary["map_type"]
        row["description"] = summary["description"]


def add_identity_deltas(summaries: List[Dict[str, Any]]) -> None:
    identity = next((row for row in summaries if row["mapping"] == "identity"), None)
    if not identity:
        for row in summaries:
            row["delta_WER_vs_identity"] = None
            row["delta_Oracle@100_WER_vs_identity"] = None
        return
    for row in summaries:
        row["delta_WER_vs_identity"] = row["WER"] - identity["WER"]
        row["delta_Oracle@100_WER_vs_identity"] = row["Oracle@100_WER"] - identity["Oracle@100_WER"]


def failure_examples(records: Sequence[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    rows = []
    for row in records:
        if float(row["WER"]) <= 0:
            continue
        rows.append(
            {
                "mapping": row["mapping"],
                "map_type": row.get("map_type"),
                "uid": row["uid"],
                "reference": row["reference"],
                "selected_hyp": row["selected_hyp"],
                "WER": row["WER"],
                "CER": row["CER"],
                "Oracle@30_retained": row["Oracle@30_retained"],
                "Oracle@100_retained": row["Oracle@100_retained"],
                "Oracle@100_rank": row["Oracle@100_rank"],
                "candidate_count": row["candidate_count"],
                "minimal_pair_note": "Automatic example; inspect differing words/phonemes before paper use.",
            }
        )
    rows.sort(key=lambda item: (-float(item["WER"]), str(item["mapping"]), str(item["uid"])))
    return rows[:limit]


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
    rows = sorted(summaries, key=lambda row: (-float(row.get("delta_WER_vs_identity") or 0.0), row["mapping"]))
    lines = [
        "# Phonological Stress-Test Smoke Report",
        "",
        "This smoke compares English text recoverability losses from targeted phonological collapses.",
        "",
        "Do not overclaim universal phonology from these English transcript-only results.",
        "",
        "## Recoverability Loss Ranking",
        "",
    ]
    for row in rows:
        lines.append(
            f"- {row['mapping']} ({row.get('map_type')}): WER={row['WER']:.4f}, "
            f"Oracle@100_WER={row['Oracle@100_WER']:.4f}, "
            f"delta_WER_vs_identity={row.get('delta_WER_vs_identity'):.4f}, "
            f"candidate_count={row['candidate_count']:.1f}"
        )
    path.write_text("\n".join(lines))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test-file", default="data/train.txt")
    ap.add_argument("--max-examples", type=int, default=3)
    ap.add_argument("--beam-width", type=int, default=100)
    ap.add_argument("--map-dir", default="src/mappings/phonology_stress")
    ap.add_argument("--include-identity", action="store_true")
    ap.add_argument("--failure-limit", type=int, default=30)
    ap.add_argument("--out", default="experiments/phonology_stress/smoke/results.json")
    ap.add_argument("--summary-csv", default="experiments/phonology_stress/smoke/stress_summary.csv")
    ap.add_argument("--records-csv", default="experiments/phonology_stress/smoke/stress_records.csv")
    ap.add_argument("--failure-csv", default="experiments/phonology_stress/smoke/failure_examples.csv")
    ap.add_argument("--report", default="experiments/phonology_stress/smoke/report.md")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    map_paths = ensure_maps(Path(args.map_dir))
    if args.include_identity:
        map_paths = [Path("src/mappings/identity.json")] + map_paths
    examples = landscape.load_examples(Path(args.test_file), args.max_examples)
    summaries: List[Dict[str, Any]] = []
    records: List[Dict[str, Any]] = []
    for path in map_paths:
        mapping = landscape.load_mapping(path)
        summary, map_records = landscape.evaluate_mapping(path, examples, args.beam_width)
        annotate_map_type(summary, map_records, mapping)
        summaries.append(summary)
        records.extend(map_records)
    add_identity_deltas(summaries)
    failures = failure_examples(records, args.failure_limit)
    result = {
        "command": " ".join(sys.argv),
        "test_file": args.test_file,
        "test_file_sha256": landscape.sha256_file(Path(args.test_file)),
        "n_examples": len(examples),
        "beam_width": args.beam_width,
        "map_dir": args.map_dir,
        "map_paths": [str(path) for path in map_paths],
        "summary": summaries,
        "records": records,
        "failure_examples": failures,
        "notes": [
            "Stress maps are deterministic and English-focused.",
            "Failure examples are automatic candidates for minimal-pair review, not manual annotations.",
            "No neural training or LLM calls are used.",
        ],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    write_csv(Path(args.summary_csv), summaries)
    write_csv(Path(args.records_csv), records)
    write_csv(Path(args.failure_csv), failures)
    write_report(Path(args.report), summaries)
    print(json.dumps({"out": str(out_path), "summary_rows": len(summaries), "records": len(records), "failures": len(failures)}, indent=2))


if __name__ == "__main__":
    main()
