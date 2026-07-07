# Noise Robustness Smoke Report

This smoke separates clean-token recoverability from robustness under deterministic synthetic upstream token errors.

Do not interpret these perturbations as a learned neural recognizer confusion model.

## Clean Recoverability

- lexical_adversarial_k8 dropout: clean WER=0.6087, Oracle@100=0.6087
- lexical_adversarial_k8 substitution: clean WER=0.6087, Oracle@100=0.6087
- lexicon_optimized_weird_k8 dropout: clean WER=0.4348, Oracle@100=0.3913
- lexicon_optimized_weird_k8 substitution: clean WER=0.4348, Oracle@100=0.3913
- medium_compression1 dropout: clean WER=0.3478, Oracle@100=0.2609
- medium_compression1 substitution: clean WER=0.3478, Oracle@100=0.2609
- random_balanced_k8_seed7 dropout: clean WER=0.1739, Oracle@100=0.0435
- random_balanced_k8_seed7 substitution: clean WER=0.1739, Oracle@100=0.0435

## Robustness Slopes

- random_balanced_k8_seed7 dropout: slope=1.5942, AURC=0.3949, max_rate=30
- medium_compression1 dropout: slope=1.3043, AURC=0.5543, max_rate=30
- lexicon_optimized_weird_k8 substitution: slope=1.1594, AURC=0.5362, max_rate=30
- medium_compression1 substitution: slope=1.0145, AURC=0.5471, max_rate=30
- random_balanced_k8_seed7 substitution: slope=1.0145, AURC=0.4384, max_rate=30
- lexical_adversarial_k8 substitution: slope=0.8696, AURC=0.7174, max_rate=30
- lexical_adversarial_k8 dropout: slope=0.7246, AURC=0.7355, max_rate=30
- lexicon_optimized_weird_k8 dropout: slope=0.4348, AURC=0.4783, max_rate=30