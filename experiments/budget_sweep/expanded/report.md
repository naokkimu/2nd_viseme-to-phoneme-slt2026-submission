# Candidate Budget and Latency Smoke Report

This smoke separates recoverability from practical candidate and latency budgets.

## Impractical Recovery Signals

- lexical_adversarial_k8: lattice reaches the smoke cap, so theoretical recovery may be impractical.
- lexicon_optimized_weird_k8: lattice reaches the smoke cap, so theoretical recovery may be impractical.
- medium_compression1: lattice reaches the smoke cap, so theoretical recovery may be impractical.
- random_balanced_k8_seed7: lattice reaches the smoke cap, so theoretical recovery may be impractical.

## Best Observed Settings

- identity: Oracle@budget_WER=0.0000, WER=0.0000, beam=30, nbest=10, latency=1.0648s, cost_proxy=1.0748
- lexical_adversarial_k8: Oracle@budget_WER=0.6087, WER=0.6087, beam=30, nbest=100, latency=0.5736s, cost_proxy=0.6036
- lexicon_optimized_weird_k8: Oracle@budget_WER=0.3913, WER=0.4783, beam=100, nbest=100, latency=1.3825s, cost_proxy=1.4825
- medium_compression1: Oracle@budget_WER=0.3478, WER=0.4348, beam=30, nbest=1000, latency=0.9458s, cost_proxy=0.9758
- random_balanced_k8_seed7: Oracle@budget_WER=0.0000, WER=0.1739, beam=100, nbest=300, latency=1.0631s, cost_proxy=1.1631

LLM rerank budgets are disabled by default in verification runs; nonzero values are recorded only as constrained candidate-cost proxies.