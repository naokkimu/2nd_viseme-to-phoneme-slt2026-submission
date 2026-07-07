# Intrinsic Recoverability Smoke Report

This report summarizes smoke-scale associations between intrinsic map metrics and end-to-end recoverability metrics. These are correlations only, not causal estimates.

## Inputs

- Maps analyzed: 12
- Test file: `data/train.txt`
- Artifacts: `experiments/adversarial_maps/smoke/results.json`, `experiments/optimized_weird/smoke/results.json`, `experiments/random_map_distribution/smoke/results.json`

## Strongest Associations

- `mean_candidate_count_intrinsic` vs `SeqAcc`: Pearson r=-0.946, Spearman rho=-0.739, n=12
- `correct_candidate_rank` vs `WER`: Pearson r=0.868, Spearman rho=0.916, n=12
- `correct_word_retained_rate` vs `WER`: Pearson r=-0.860, Spearman rho=-0.931, n=12
- `H_W_given_token_signature` vs `CER`: Pearson r=0.844, Spearman rho=0.419, n=12
- `correct_word_retained_rate` vs `Oracle@30_WER`: Pearson r=-0.839, Spearman rho=-0.929, n=12

## Weakest Associations

- `mean_candidate_count_intrinsic` vs `candidate_count`: Pearson r=-0.092, Spearman rho=0.149, n=12
- `correct_word_retained_rate` vs `latency_sec`: Pearson r=0.168, Spearman rho=0.362, n=12
- `correct_candidate_rank` vs `candidate_count`: Pearson r=-0.171, Spearman rho=-0.117, n=12
- `correct_candidate_rank` vs `latency_sec`: Pearson r=-0.184, Spearman rho=-0.363, n=12
- `H_W_given_token_signature` vs `SeqAcc`: Pearson r=-0.195, Spearman rho=-0.360, n=12

## Interpretation Guardrails

- Use these metrics as design-screening signals, not as proof of recoverability.
- Bootstrap intervals are unstable at this smoke sample size.
- `LLM_calls` correlations are undefined when all included runs use zero LLM calls.
