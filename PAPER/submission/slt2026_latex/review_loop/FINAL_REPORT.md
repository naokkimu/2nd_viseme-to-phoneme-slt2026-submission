# Auditable Review Loop — Final Report (iter_012)

## Exit criterion

**User:** all 5 reviewers ≥ 5.0/6; 6 content pages filled.

**Result:** `loop_pass: false` — scores `[3.0, 4.0, 4.0, 4.0, 4.2]`; 6 content pages maintained (PDF 7 pages).

## iter_012 experiments (completed)

Command: `python tools/run_review_experiments.py`  
Evidence root: `/Users/naokkimu/viseme_review_experiments`  
Supplement copies: `supplement/evidence/review_*.csv/json`

| Artifact | Key result |
|---|---|
| `review_baselines_and_rerank.csv` | MBR/ROVER −0.33 pt; LLM-only +2.57 pt |
| `review_cv5_fold.csv` | Mean Δ +2.56 pt (LLM-only) across 5 clip-ID folds |
| `review_prompt_model_ablation.csv` | Full +2.41 pt; phonotactic +2.27 pt; mini +1.48 pt (80 utt) |
| `review_vsr_context.csv` | AV-HuBERT WER 26.9% (literature); not commensurable |

## Manuscript changes

- New `sections/10-review-evidence.tex` (external baselines, CV, prompt ablation, VSR context)
- Abstract: LLM-only attribution, cache seeding, clip-ID CV caveat
- Method/setup: KenLM Enron-500 scope; live cache seeding disclosure
- Prose fixes from iter_012 reviewer RC1/RC2

## Gates

| Gate | Status |
|---|---|
| compile | pass (7 pp) |
| format_audit | pass (0 blockers) |
| evidence | pass |
| writing | pass (4/6, Borderline) |
| reviewer_satisfaction | **fail** |

## Blockers for ≥5.0

1. **Methodology (3/6):** same-pool hyperparameter selection; no speaker-held-out eval (pool uids lack speaker metadata).
2. **Novelty framing:** RRF+KenLM ≡ LLM-only on all measured rows.

## Next loop options

1. Relink pub500 uids to LRS3 speaker IDs → speaker-fold CV (new lightweight analysis).
2. Pre-commit ledger citation for grid selection timestamp.
3. Retitle headline contribution around LLM-only reranking.
4. Accept 4-band and run format/compression loop separately.
