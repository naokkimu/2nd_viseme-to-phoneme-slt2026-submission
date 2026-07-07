# Smoke-to-Paper Evidence Completion Audit

This audit distinguishes smoke artifacts from expanded evidence and records blockers for missing planned settings.

## Coverage

- random_map_distribution K=4: status=complete, run_scale=expanded, blocker=
- random_map_distribution K=6: status=complete, run_scale=expanded, blocker=
- random_map_distribution K=8: status=complete, run_scale=expanded, blocker=
- random_map_distribution K=10: status=complete, run_scale=expanded, blocker=
- random_map_distribution K=12: status=complete, run_scale=expanded, blocker=
- random_map_distribution K=15: status=complete, run_scale=expanded, blocker=
- random_map_distribution K=20: status=complete, run_scale=expanded, blocker=
- budget_sweep beam_widths=30,100: status=complete, run_scale=expanded, blocker=
- budget_sweep nbest_budgets=10,30,100,300,1000: status=complete, run_scale=expanded, blocker=
- noise_robustness noise_rates=0,5,10,20,30: status=complete, run_scale=expanded, blocker=

## Paper-Facing Guardrails

- experiments/recoverability_landscape/smoke/results.json: eligible_for_smoke_claims_only
- experiments/random_map_distribution/smoke/results.json: eligible_for_smoke_claims_only
- experiments/random_map_distribution/expanded/k8/results.json: expanded_evidence
- experiments/budget_sweep/expanded/results.json: expanded_evidence
- experiments/noise_robustness/expanded/results.json: expanded_evidence
- experiments/pareto_frontier/smoke/results.json: eligible_for_smoke_claims_only

No paid LLM calls, long neural training, or private data were used.