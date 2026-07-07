## Changelog

All notable changes to this project are documented here.

### 2025-12-19
- **KenLM training provenance fixed**: Canonicalized the KenLM training corpus details (corpus name, split, size, preprocessing, G2P, independence) in `docs/DECISIONS.md`, and aligned the ICASSP paper (`ICASSP2026_Paper_Templates/kimura.tex`) with the exact same facts.
- **Public benchmark provenance hardening**: Removed non-auditable fallbacks and enforced `uid/source/text` in the public benchmark generation and downstream evaluation/reranking. Benchmark artifacts are not shipped and are now ignored by git.
- **Auditable reranker modes & gating**: `src/test_improved_reranking.py` now supports `--mode {beam,llm_only,kenlm_only,score_fusion,rrf,rrf_kenlm}`, explicit gating controls (`--gate_max_len`, `--disable_gate`), and systems-format JSON output via `--out/--system_name` for CI/table generation.
- **Table/ledger tooling**: Added `tools/make_tables.py` (SeqAcc/Δ/CI/Changed/Degrade → CSV/LaTeX) and `tools/log_ledger.py` (append structured runs to `experiments/ledger.jsonl`) to keep comparison/ablation tables reproducible.
- **Legacy subset compatibility**: `src/test_evaluation.py` and `src/test_improved_reranking.py` now auto-fill missing `uid/source` (deterministic `auto_<sha256(text)>`, `source=UNKNOWN`) with warnings so older `{text}`-only subsets can still be processed end-to-end.
- **Robust .env loading**: `src/llm_reranking.py` now loads `.env` via explicit paths first (CWD and repo root) to avoid `python-dotenv` auto-discovery edge cases.
- **Public subset uid stability**: `src/test_improved_reranking.py` skips duplicate `uid`s in the test set (warns) so `{text}`-only subsets that auto-generate uids do not double-count duplicates when the merged n-best collapses them.
- **n-best uid stability**: `src/test_evaluation.py` now applies the same duplicate-uid skipping policy (warns) so all n-best dumps/merges are consistent with the downstream systems runner.
- **Ledger stage/run grouping**: `tools/log_ledger.py` now supports `--run_id` and `--stage` plus basic count fields (`n_items_in/out`, `n_uid_skipped`, `uid_filled`) for more audit-friendly provenance.

### 2025-12-22
- **Score-fusion no-LLM variant**: `src/test_improved_reranking.py` now treats `--mode score_fusion --gamma 0` as **no LLM calls** (uses only Beam+KenLM fusion). This makes smoke tests and ablations auditable when the LLM is intentionally excluded.
- **Ablation cost audit counters**: `src/test_improved_reranking.py` now records `meta.gate_open_n/gate_closed_n/llm_apply_n` in systems JSON outputs so gate on/off runs can report the LLM-applied utterance count alongside accuracy deltas.
- **Ablation CSV concatenation helper**: Added `tools/concat_ablation_csv.py` to combine per-mapping ablation CSVs into a single paper-ready table grouped by \(k\).
- **Faster n-best dumping**: `src/test_evaluation.py` now supports `--dump_nbest_only` to generate n-best JSONs without computing metrics/plots or printing verbose ranks (significantly faster for the paper pipelines).
- **Ablation concatenation robustness**: `tools/concat_ablation_csv.py` now accepts the default `tools/make_tables.py` column headers (e.g., `SeqAcc [%]`, `ΔSeqAcc vs Beam [pt]`) to avoid blank cells in the combined ablation table.
- **Valid CSV output**: `tools/make_tables.py` now writes CSV via the standard library `csv` module so cells containing commas (notably the CI field) are properly quoted.
- **Knobs sweep tooling (Table Z)**: Added `tools/run_knobs_sweep.py` to run Top-K × gate sweeps on a fixed merged n-best pool and log each run to `experiments/ledger.jsonl`.
- **Tables: LLM calls column + manifest**: `tools/make_tables.py` now supports `--include_llm_calls` (reads `meta.llm_apply_n`) and `--manifest` (load systems/labels from JSON) to generate large sweep tables reproducibly.
- **KenLM usage audit counters**: `src/test_improved_reranking.py` now records `meta.kenlm_apply_n/meta.kenlm_drop_n` and fails fast if `--mode rrf_kenlm` is used without `--kenlm_model` or if KenLM scoring drops.


