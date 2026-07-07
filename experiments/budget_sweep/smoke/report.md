# Candidate Budget and Latency Smoke Report

This smoke separates recoverability from practical candidate and latency budgets.

## Impractical Recovery Signals

- lexical_adversarial_k8: lattice reaches the smoke cap, so theoretical recovery may be impractical.
- lexicon_optimized_weird_k8: lattice reaches the smoke cap, so theoretical recovery may be impractical.
- medium_compression1: lattice reaches the smoke cap, so theoretical recovery may be impractical.

## Best Observed Settings

- identity: Oracle@budget_WER=0.0000, WER=0.0000, beam=30, nbest=10, latency=0.8387s, cost_proxy=0.8487
- lexical_adversarial_k8: Oracle@budget_WER=0.7488, WER=0.8043, beam=30, nbest=10, latency=0.4016s, cost_proxy=0.4116
- lexicon_optimized_weird_k8: Oracle@budget_WER=0.6618, WER=0.6836, beam=100, nbest=30, latency=1.0707s, cost_proxy=1.1007
- medium_compression1: Oracle@budget_WER=0.3406, WER=0.4952, beam=30, nbest=30, latency=0.7021s, cost_proxy=0.7321
- random_balanced_k8_seed7: Oracle@budget_WER=0.0217, WER=0.1981, beam=30, nbest=30, latency=0.8534s, cost_proxy=0.8834

LLM rerank budgets are disabled by default in verification runs; nonzero values are recorded only as constrained candidate-cost proxies.