## Score

**4.4 / 6**

## Confidence

**4 / 5**

## Strengths

- The paper now reads as a credible SLT submission: the title, abstract, and first page clearly frame a speech-language decoding problem rather than an overbroad visual-recognition benchmark.
- The main claim is evidence-calibrated: the manuscript consistently says the fixed-pool gain is driven by LLM plausibility, while KenLM-only is null and RRF+KenLM matches LLM-only on the component row.
- Deployment accounting is much stronger than a typical reranking paper: stored-pool, cached live, and cold-cache/API regimes are separated, with live cached RRF+KenLM at about 115 ms median and p95 481 ms.
- The recoverability section is appropriately cautious. It presents transcript-only map/budget analysis as structural prerequisite evidence, not causal proof for live VSR gains.
- Limitations are direct and credible: small pub500 setting, no encoder retraining, proprietary LLM scoring, privacy implications, and non-causal recoverability are all acknowledged.

## Weaknesses

- The contribution remains modest for SLT: the strongest empirical result is a +2.57 SeqAcc-point reranking gain on 498 short LRS3 utterances, with no comparison to modern end-to-end lipreading/VSR systems.
- The LLM component is proprietary and prompt/API-dependent. The paper mitigates this with caching and deterministic settings, but reproducibility is still weaker than a fully local reranker.
- The degradation rate is nontrivial: RRF+KenLM changes 41.4% of outputs and degrades 5.2%, so the deployment story depends heavily on accepting the chosen gate/objective.
- The recoverability experiments are useful, but the budget-sweep evidence is very small at the row level shown in the provided CSV, so it should remain supporting context rather than a central empirical pillar.
- One audit polish issue remains: Table 1/section text cites `supplement/evidence/deployment_summary.json` and `live_pipeline_summary.json`, but the component table caption cites `reports_pub/compare_medium_compression1.csv` while the allowed evidence artifact is `supplement/evidence/compare_medium_compression1.csv`.

## Blocking Issues

- **No scientific blocking issue.** The manuscript is acceptable as an SLT-fit paper if positioned as a controlled decoding/reranking and recoverability study, not as a new state-of-the-art VSR system.
- **Minor audit/source-path issue:** the component table source path should be aligned with the provided evidence path before final archival/submission packaging.

## Score > 4?

**Yes.** The manuscript clears the >4 threshold because the claims are now scoped, the evidence supports the main reranking result, deployment costs are separated honestly, and the remaining weaknesses are mostly scope/reproducibility limits rather than fatal validity problems.
