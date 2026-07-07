# Viseme-to-Phoneme (V2P) Experiments: Reproducibility Notes

This repository contains code and scripts for V2P decoding experiments (beam search, rank fusion, KenLM phonotactics, and optional LLM reranking).

## Source of Truth (SoT)

- `docs/DECISIONS.md`: **Canonical facts** (dataset policies, metrics, KenLM corpus provenance).
- `experiments/ledger.jsonl`: **Canonical execution log** (commands and immutable hashes/manifests).
- `docs/BRIEF.md`: Current status + next steps.

## Public benchmark generation (LRS3)

- The repository **does not redistribute** extracted LRS3 subsets.
- `tools/make_public_subset.py` requires an **LRS3 index** and **fails fast** if it is missing (no fallback).
- Output schema is enforced: each item must include **`uid` / `source` / `text`** (and keeps duration metadata when available).

Note: legacy local subsets in this workspace may contain only `{text}`. The evaluation/reranking scripts now **auto-fill** `uid` (as `auto_<sha256(text)>`) and `source=UNKNOWN` with warnings, but for camera-ready auditability you should regenerate via `tools/make_public_subset.py`.

## KenLM phonotactics (training corpus provenance)

The canonical KenLM training corpus facts (corpus name, split, size, preprocessing, G2P, and independence from LRS3) are fixed in:

- `docs/DECISIONS.md` (see the line starting with **“KenLM学習コーパス（唯一の真実）”**)

If you change or rebuild the LM, you must update that DECISIONS entry and append a new line to `experiments/ledger.jsonl` with the new artifact hashes.

## Reranker CLI (auditable flags)

- `src/test_improved_reranking.py` now exposes explicit modes: `--mode {beam,llm_only,kenlm_only,score_fusion,rrf,rrf_kenlm}`.
- Gating: `--gate_max_len 12` (default) applies LLM/RRF only to short utterances; `--disable_gate` applies to **all** utterances (gate off).
- Score fusion: `--beta` (KenLM weight) and `--gamma` (LLM z-score weight) implement `s_beam + beta*s_lm + gamma*z_llm`.
  - If `--gamma 0`, the run is **no-LLM** (Beam+KenLM only), so you can audit a "no LLM calls" setting explicitly.
- Systems JSON for tables/CI: use `--out runs_pub/<name>.json --system_name <name>`; the schema is `{meta:..., systems:{name:[{uid,source,original,hyp}]}}`.
  - The `meta` includes audit counters for gating/cost notes: `gate_open_n`, `gate_closed_n`, and `llm_apply_n` (utterances where an LLM-dependent step is attempted; may be served from cache).
  - KenLM audit counters (for `rrf_kenlm`): `kenlm_apply_n` (utterances where KenLM scores were used) and `kenlm_drop_n` (utterances where KenLM scoring failed/dropped; should be 0 in paper runs).
- Backward compatibility: if `--mode` is omitted, existing `--rrf/--kenlm_model` paths still work (`mode=rrf` when `--rrf`, otherwise linear).

## Tables and ledger automation

- `tools/make_tables.py`: generate paper-ready comparison/ablation tables.
  - Note: `--systems` order matters: **the first system is the Beam baseline** used for Δ/CI/Degrade/Changed.
  - Example: `python tools/make_tables.py --systems runs_pub/beam.json runs_pub/rrf.json runs_pub/rrf_kenlm.json --names Beam,RRF,RRF+KenLM --out_csv reports_pub/compare.csv --out_tex reports_pub/compare.tex`
  - Columns: System, SeqAcc, Δ vs Beam, 95% CI, Degrade, Changed.
  - Options:
    - `--include_llm_calls`: add **LLM calls [n]** from `meta.llm_apply_n` (utterances where an LLM-dependent step was attempted; may be served from cache).
    - `--manifest <path>`: load a JSON manifest `{systems:[{path,name?,system_key?},...]}` to avoid huge CLI argument lists for sweeps.
- `tools/run_knobs_sweep.py`: run the **Top-K × gate** knobs sweep on a fixed merged n-best pool and produce a manifest for Table Z.
  - Example: `python tools/run_knobs_sweep.py --run_id RUN-YYYYMMDD-knobs-mc1 --merged_nbest_path experiments/nbest_pub/merged_mc1_pub500.json --include_gate_off`
- `tools/concat_ablation_csv.py`: if you run `make_tables.py` separately per mapping (e.g., \(k=9/12/15\)), this helper concatenates the per-mapping CSVs into a single grouped ablation table (CSV + LaTeX).
  - It understands the default `make_tables.py` headers such as `SeqAcc [%]` and `ΔSeqAcc vs Beam [pt]`.
- `tools/log_ledger.py`: append auditable entries to `experiments/ledger.jsonl`.
  - Example: `python tools/log_ledger.py --id EXP-20251219-rrf --tag pub500 --cmd "<exact command>" --mapping_path src/mappings/medium_compression1.json --merged_nbest_path experiments/nbest_pub/merged_pub.json --mode rrf_kenlm --rrf_k 60 --kenlm_lambda 1.0 --gate_max_len 12 --outputs runs_pub/rrf_kenlm.json,reports_pub/compare.csv --summary '{"SeqAcc":71.4,"Delta":2.7,"Degrade":5.0,"Changed":28.6}'`

## Fast n-best generation (for merged n-best comparisons)

- When you only need n-best JSONs for downstream merging/reranking, use `src/test_evaluation.py --dump_nbest_only` to skip metrics/plots/verbose ranks (faster).

## .env / OpenAI proxy

- OpenAI credentials are expected in `.env` (e.g., `OPENAI_API_KEY`, `OPENAI_BASE_URL`).
- `src/llm_reranking.py` loads `.env` via explicit paths first (CWD and repo root) to avoid `python-dotenv` auto-discovery edge cases.

## Archived Japanese notes

The previous Japanese `docs/README.md` was archived to:

- `.archived/docs_README_ja_full_20251219.md`


