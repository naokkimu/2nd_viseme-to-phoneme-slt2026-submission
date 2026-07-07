# iter_010 Verification

## Reviewer Rerun
- Full venue rerun: methodology skeptic 4.5/6, systems pragmatist 4.2/6, SLT-fit advocate 4.4/6.
- Writing gate: Pass, Critical 0, Major 0.
- Raw prompts and raw reviews are saved under `raw/prompts/` and `raw/reviews/`.

## Evidence Trace
- Deployment/live claims trace to:
  - `supplement/evidence/deployment_summary.json`
  - `supplement/evidence/live_pipeline_summary.json`
- Map generalization claims trace to:
  - `supplement/evidence/map_generalization.csv`
- Component and ablation claims trace to:
  - `supplement/evidence/compare_medium_compression1.csv`
  - `supplement/evidence/knobs_table_lambda_mc1.csv`
  - `supplement/evidence/knobs_tableZ_knobs_mc1.csv`
- Recoverability claims trace to:
  - `supplement/evidence/random_map_k8_distribution_summary.csv`
  - `supplement/evidence/budget_sweep_expanded_summary.csv`

## Compile
- Command: `cd PAPER/submission/slt2026_latex && latexmk -pdf -interaction=nonstopmode -outdir=build main.tex`
- Result: pass.
- Output: `build/main.pdf` (4 pages, 243508 bytes).
- Remaining warnings: non-blocking underfull/overfull boxes; no LaTeX errors or undefined control sequences after macro fix.

## Loop Control
- `/loop` equivalent heartbeat armed and observed with sentinel `AGENT_LOOP_WAKE_AUDITABLE_REVIEW`.
- No orphan watcher remains.

## Diff
- Saved to `iter_010/diff.patch`.
