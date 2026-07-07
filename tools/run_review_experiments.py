#!/usr/bin/env python
"""Review-loop experiments (iter_012+): CV, external baselines, prompt/model ablations, cold cache."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = Path(os.environ.get("VISME_REVIEW_EVIDENCE_ROOT", "/Users/naokkimu/viseme_review_experiments"))
SUPPLEMENT = ROOT / "PAPER/submission/slt2026_latex/supplement/evidence"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return f"sha256:{h.hexdigest()}"


def load_nbest(path: Path) -> List[Dict[str, Any]]:
    with path.open() as f:
        return json.load(f)


def seqacc(ref: str, hyp: str) -> float:
    rw, hw = ref.split(), hyp.split()
    if not rw and not hw:
        return 1.0
    import editdistance  # type: ignore

    d = editdistance.eval(rw, hw)
    n = max(len(rw), len(hw)) or 1
    return 1.0 - d / n


def metrics_for_items(
    items: List[Dict[str, str]], baseline: Optional[Dict[str, str]] = None
) -> Dict[str, Any]:
    if not items:
        return {"n": 0, "seqacc_pct": 0.0, "delta_pt": 0.0, "degrade_pct": 0.0, "changed_pct": 0.0}
    refs = [it["original"] for it in items]
    hyps = [it["hyp"] for it in items]
    base_hyps = [baseline[it["uid"]] if baseline else hyps[i] for i, it in enumerate(items)]
    scores = [seqacc(r, h) for r, h in zip(refs, hyps)]
    base_scores = [seqacc(r, h) for r, h in zip(refs, base_hyps)]
    n = len(items)
    mean = sum(scores) / n * 100
    base_mean = sum(base_scores) / n * 100
    return {
        "n": n,
        "seqacc_pct": mean,
        "delta_pt": mean - base_mean,
        "degrade_pct": sum(1 for b, s in zip(base_scores, scores) if s < b) / n * 100,
        "changed_pct": sum(1 for b, h in zip(base_hyps, hyps) if b != h) / n * 100,
    }


def fold_id(uid: str, k: int = 5) -> int:
    return int(hashlib.sha256(uid.encode()).hexdigest(), 16) % k


def beam_items_from_nbest(nbest: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for rec in nbest:
        cands = sorted(rec.get("candidates", []), key=lambda c: float(c.get("score", 0.0)), reverse=True)
        hyp = cands[0]["text"] if cands else rec["original"]
        out.append({"uid": rec["uid"], "original": rec["original"], "hyp": hyp})
    return out


def systems_items(path: Path) -> List[Dict[str, str]]:
    data = json.loads(path.read_text())
    systems = data.get("systems", {})
    key = next(iter(systems))
    return systems[key]


def run_cmd(cmd: List[str], log_path: Path, env: Dict[str, str]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        log.write(" ".join(cmd) + "\n")
        r = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"Command failed ({r.returncode}): see {log_path}")


def run_baselines(nbest_path: Path, out_path: Path) -> None:
    run_cmd(
        [
            sys.executable,
            "tools/run_baselines.py",
            "--nbest",
            str(nbest_path),
            "--weighted_sum",
            "--beta",
            "0.5",
            "--mbr",
            "--rover",
            "--out",
            str(out_path),
        ],
        out_path.parent / "log_baselines.txt",
        os.environ.copy(),
    )


def baselines_to_items(path: Path, nbest: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, str]]]:
    data = json.loads(path.read_text())
    out: Dict[str, List[Dict[str, str]]] = {}
    for name, rows in data.get("systems", {}).items():
        items: List[Dict[str, str]] = []
        for rec, row in zip(nbest, rows):
            items.append({"uid": rec["uid"], "original": rec["original"], "hyp": row["hyp"]})
        out[name] = items
    return out


def run_rerank_mode(
    *,
    py: str,
    env: Dict[str, str],
    out_path: Path,
    log_path: Path,
    mode: str,
    system_name: str,
    test: Path,
    nbest: Path,
    mapping: Path,
    kenlm: Path,
    num_sentences: int,
    use_cache: bool,
    llm_model: str,
    prompt_mode: str,
    subset_file: Optional[Path] = None,
    cache_file: Optional[Path] = None,
) -> None:
    cmd = [
        py,
        "src/test_improved_reranking.py",
        "--test_sentences_file",
        str(subset_file or test),
        "--mapping_file",
        str(mapping),
        "--nbest_file",
        str(nbest),
        "--kenlm_model",
        str(kenlm),
        "--mode",
        mode,
        "--topk",
        "30",
        "--gate_max_len",
        "12",
        "--rrf_k",
        "60",
        "--kenlm_lambda",
        "1.0" if mode == "rrf_kenlm" else "0.0",
        "--system_name",
        system_name,
        "--out",
        str(out_path),
        "--num_sentences",
        str(num_sentences),
        "--skip_legacy_results",
        "--llm_model",
        llm_model,
        "--prompt_mode",
        prompt_mode,
    ]
    if cache_file is not None:
        cmd.extend(["--cache_file", str(cache_file)])
    if not use_cache:
        cmd.append("--no_cache")
    run_cmd(cmd, log_path, env)


def cv_table(
    beam_by_uid: Dict[str, str],
    system_items: Dict[str, List[Dict[str, str]]],
    n_folds: int = 5,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    uid_to_orig = {it["uid"]: it["original"] for it in system_items[next(iter(system_items))]}
    for sys_name, items in system_items.items():
        by_fold: Dict[int, List[Dict[str, str]]] = {i: [] for i in range(n_folds)}
        for it in items:
            f = fold_id(it["uid"], n_folds)
            by_fold[f].append(it)
        fold_metrics = []
        for f in range(n_folds):
            base = {it["uid"]: beam_by_uid[it["uid"]] for it in by_fold[f]}
            m = metrics_for_items(by_fold[f], baseline=base)
            fold_metrics.append(m)
            rows.append(
                {
                    "system": sys_name,
                    "fold": f,
                    "n": m["n"],
                    "seqacc_pct": round(m["seqacc_pct"], 2),
                    "delta_pt": round(m["delta_pt"], 2),
                    "degrade_pct": round(m["degrade_pct"], 2),
                }
            )
        if fold_metrics:
            rows.append(
                {
                    "system": sys_name,
                    "fold": "mean",
                    "n": sum(x["n"] for x in fold_metrics),
                    "seqacc_pct": round(sum(x["seqacc_pct"] for x in fold_metrics) / len(fold_metrics), 2),
                    "delta_pt": round(sum(x["delta_pt"] for x in fold_metrics) / len(fold_metrics), 2),
                    "degrade_pct": round(sum(x["degrade_pct"] for x in fold_metrics) / len(fold_metrics), 2),
                }
            )
    return rows


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run review-loop supplemental experiments")
    ap.add_argument("--out_dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--supplement_dir", type=Path, default=SUPPLEMENT)
    ap.add_argument("--test", type=Path, default=ROOT / "data/public_lrs3_500.json")
    ap.add_argument("--nbest", type=Path, default=ROOT / "experiments/nbest_pub/merged_mc1_pub500.json")
    ap.add_argument("--mapping", type=Path, default=ROOT / "src/mappings/medium_compression1.json")
    ap.add_argument("--kenlm", type=Path, default=ROOT / "models/phoneme-5gram.klm")
    ap.add_argument("--ablation_n", type=int, default=80, help="Utterances for prompt/model/cold-cache subsets")
    ap.add_argument("--skip_full_reruns", action="store_true", help="Skip full-pool LLM reruns if outputs exist")
    ap.add_argument("--skip_api", action="store_true", help="Skip all API-calling ablations")
    args = ap.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    env = os.environ.copy()
    # Load repo .env for API key
    try:
        from dotenv import load_dotenv

        load_dotenv(str(ROOT / ".env"), override=True)
        if os.getenv("OPENAI_API_KEY"):
            env["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY", "")
    except Exception:
        pass

    # Keep LLM cache off full disk volume
    home_cache = out_dir / "llm_cache.json"
    repo_cache = ROOT / "llm_cache.json"
    if not home_cache.exists() and repo_cache.exists():
        shutil.copy(repo_cache, home_cache)
    cache_file = home_cache if home_cache.exists() else None

    nbest = load_nbest(args.nbest)
    beam_items = beam_items_from_nbest(nbest)
    beam_by_uid = {it["uid"]: it["hyp"] for it in beam_items}

    # --- External baselines (MBR / ROVER / weighted_sum) ---
    baselines_path = out_dir / "external_baselines.json"
    if not baselines_path.exists():
        run_baselines(args.nbest, baselines_path)
    baseline_items = baselines_to_items(baselines_path, nbest)

    # --- Full-pool reranking modes (cached) ---
    mode_specs = [
        ("llm_only", "LLM-only", "llm_only_full.json"),
        ("rrf_kenlm", "RRF+KenLM", "rrf_kenlm_full.json"),
        ("score_fusion", "Score-fusion", "score_fusion_full.json"),
    ]
    system_items: Dict[str, List[Dict[str, str]]] = {"Beam": beam_items}
    system_items.update(baseline_items)

    for mode, label, fname in mode_specs:
        out_path = out_dir / fname
        if args.skip_full_reruns and out_path.exists():
            system_items[label] = systems_items(out_path)
            continue
        if mode.startswith("llm") or mode in ("rrf_kenlm", "score_fusion"):
            run_rerank_mode(
                py=py,
                env=env,
                out_path=out_path,
                log_path=out_dir / f"log_{mode}.txt",
                mode=mode,
                system_name=label,
                test=args.test,
                nbest=args.nbest,
                mapping=args.mapping,
                kenlm=args.kenlm,
                num_sentences=0,
                use_cache=True,
                llm_model=os.getenv("OPENAI_MODEL", "gpt-4o"),
                prompt_mode="full",
                cache_file=cache_file,
            )
            system_items[label] = systems_items(out_path)

    # Aggregate metrics vs beam
    summary_rows: List[Dict[str, Any]] = []
    for name, items in system_items.items():
        m = metrics_for_items(items, baseline=beam_by_uid)
        summary_rows.append({"system": name, **{k: round(v, 2) if isinstance(v, float) else v for k, v in m.items()}})

    # --- 5-fold CV (post-hoc, fixed hyperparams) ---
    cv_rows = cv_table(beam_by_uid, {k: v for k, v in system_items.items() if k != "Beam"}, n_folds=5)

    # --- Subset for API ablations (first N pool uids) ---
    subset_uids = [it["uid"] for it in beam_items[: args.ablation_n]]
    subset_path = out_dir / f"subset_{args.ablation_n}.json"
    subset_records = [r for r in nbest if r["uid"] in set(subset_uids)]
    subset_path.write_text(json.dumps([{"uid": r["uid"], "source": r.get("source", "UNKNOWN"), "text": r["original"]} for r in subset_records], indent=2))
    subset_nbest = out_dir / f"subset_{args.ablation_n}_nbest.json"
    subset_nbest.write_text(json.dumps(subset_records, indent=2))

    ablation_rows: List[Dict[str, Any]] = []
    if not args.skip_api and env.get("OPENAI_API_KEY"):
        ablation_specs = [
            ("full_gpt4o", "llm_only", "gpt-4o", "full", "llm_only_fullprompt_subset.json"),
            ("phonotactic_gpt4o", "llm_only", "gpt-4o", "phonotactic", "llm_only_phonotactic_subset.json"),
            ("full_gpt4o_mini", "llm_only", "gpt-4o-mini", "full", "llm_only_mini_subset.json"),
        ]
        for label, mode, model, prompt, fname in ablation_specs:
            out_path = out_dir / fname
            run_rerank_mode(
                py=py,
                env=env,
                out_path=out_path,
                log_path=out_dir / f"log_{label}.txt",
                mode=mode,
                system_name=label,
                test=args.test,
                nbest=subset_nbest,
                mapping=args.mapping,
                kenlm=args.kenlm,
                num_sentences=0,
                use_cache=True,
                llm_model=model,
                prompt_mode=prompt,
                subset_file=subset_path,
                cache_file=cache_file,
            )
            items = systems_items(out_path)
            m = metrics_for_items(items, baseline=beam_by_uid)
            ablation_rows.append(
                {
                    "condition": label,
                    "model": model,
                    "prompt_mode": prompt,
                    "subset_n": args.ablation_n,
                    **{k: round(v, 2) if isinstance(v, float) else v for k, v in m.items()},
                }
            )

        # Cold-cache expanded subset
        cold_out = out_dir / "cold_cache_rrf_kenlm_subset.json"
        run_rerank_mode(
            py=py,
            env=env,
            out_path=cold_out,
            log_path=out_dir / "log_cold_cache_subset.txt",
            mode="rrf_kenlm",
            system_name="RRF+KenLM-cold-subset",
            test=args.test,
            nbest=subset_nbest,
            mapping=args.mapping,
            kenlm=args.kenlm,
            num_sentences=0,
            use_cache=False,
            llm_model=os.getenv("OPENAI_MODEL", "gpt-4o"),
            prompt_mode="full",
            subset_file=subset_path,
            cache_file=cache_file,
        )
        cold_data = json.loads(cold_out.read_text())
        cold_profile = cold_data.get("meta", {}).get("timing_summary", {})
    else:
        cold_profile = {"skipped": True, "reason": "skip_api or missing OPENAI_API_KEY"}

    # --- VSR literature context (not our runs) ---
    vsr_rows = [
        {
            "system": "AV-HuBERT (LRS3, 433h labeled)",
            "metric": "WER [%]",
            "value": 26.9,
            "source": "Shi et al., ICLR 2022 (arXiv:2201.02185)",
            "note": "Published full-pipeline VSR; not matched to pub500 subset",
        },
        {
            "system": "This work (pub500 stored pool, beam)",
            "metric": "SeqAcc [%]",
            "value": summary_rows[0]["seqacc_pct"] if summary_rows else 68.72,
            "source": "supplement/evidence/compare_medium_compression1.csv",
            "note": "Controlled decoding metric; not directly commensurable with WER",
        },
        {
            "system": "This work (pub500 LLM-only fixed pool)",
            "metric": "SeqAcc [%]",
            "value": next((r["seqacc_pct"] for r in summary_rows if r["system"] == "LLM-only"), 71.29),
            "source": "review_experiments reruns",
            "note": "Same pool; +delta vs beam",
        },
    ]

    # --- Write artifacts ---
    artifacts = {
        "run_id": "review-experiments-iter012",
        "out_dir": str(out_dir),
        "summary": summary_rows,
        "cv_folds": cv_rows,
        "prompt_model_ablation": ablation_rows,
        "cold_cache_subset": cold_profile,
        "vsr_context": vsr_rows,
        "hashes": {},
    }
    for rel in ["external_baselines.json", "llm_only_full.json", "rrf_kenlm_full.json"]:
        p = out_dir / rel
        if p.exists():
            artifacts["hashes"][rel] = sha256_file(p)

    summary_json = out_dir / "review_experiments_summary.json"
    summary_json.write_text(json.dumps(artifacts, indent=2))

    write_csv(out_dir / "review_baselines_and_rerank.csv", summary_rows)
    write_csv(out_dir / "review_cv5_fold.csv", cv_rows)
    write_csv(out_dir / "review_prompt_model_ablation.csv", ablation_rows)
    write_csv(out_dir / "review_vsr_context.csv", vsr_rows)

    args.supplement_dir.mkdir(parents=True, exist_ok=True)
    for name in [
        "review_experiments_summary.json",
        "review_baselines_and_rerank.csv",
        "review_cv5_fold.csv",
        "review_prompt_model_ablation.csv",
        "review_vsr_context.csv",
    ]:
        shutil.copy(out_dir / name, args.supplement_dir / name)

    print(f"Wrote review experiments to {out_dir}")
    print(f"Copied summaries to {args.supplement_dir}")


if __name__ == "__main__":
    main()
