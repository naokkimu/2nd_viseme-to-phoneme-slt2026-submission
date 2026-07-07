# Train-Split Optimized Map Overfitting Check

Optimized weird maps are generated from the train split only, then evaluated on train, held-out, and external transcript domains.

## Split Protocol

- Use data/train.txt fixed prefix examples 0..train_n-1 for optimization, next heldout_n examples for held-out evaluation, and P18 Harvard/IEEE smoke JSON for external transcript evaluation.

## Generalization Gaps

- lexicon_optimized_weird_k12 on external_harvard: WER_gap=-0.0661, Oracle@100_gap=-0.1028, rank_drop=0.0, collision_shift=0.2308
- lexicon_optimized_weird_k12 on heldout: WER_gap=0.1006, Oracle@100_gap=-0.0611, rank_drop=2.0, collision_shift=0.2857
- lexicon_optimized_weird_k12 on train: WER_gap=0.0000, Oracle@100_gap=0.0000, rank_drop=0.0, collision_shift=0.0000
- lexicon_optimized_weird_k8 on external_harvard: WER_gap=0.0490, Oracle@100_gap=-0.0438, rank_drop=0.0, collision_shift=0.3846
- lexicon_optimized_weird_k8 on heldout: WER_gap=-0.0176, Oracle@100_gap=0.0062, rank_drop=-0.5, collision_shift=0.2857
- lexicon_optimized_weird_k8 on train: WER_gap=0.0000, Oracle@100_gap=0.0000, rank_drop=0.0, collision_shift=0.0000

## Split Rankings

- external_harvard: identity WER=0.042, random_balanced_k8_seed7 WER=0.317, medium_compression1 WER=0.358, lexicon_optimized_weird_k12 WER=0.433, lexicon_optimized_weird_k8 WER=0.600, lexical_adversarial_k8 WER=0.667
- heldout: identity WER=0.033, random_balanced_k8_seed7 WER=0.344, medium_compression1 WER=0.467, lexical_adversarial_k8 WER=0.533, lexicon_optimized_weird_k8 WER=0.533, lexicon_optimized_weird_k12 WER=0.600
- train: identity WER=0.000, random_balanced_k8_seed7 WER=0.132, medium_compression1 WER=0.354, lexicon_optimized_weird_k12 WER=0.499, lexicon_optimized_weird_k8 WER=0.551, lexical_adversarial_k8 WER=0.774

Interpretation guardrail: retained train advantage is only smoke evidence. Any paper claim needs larger held-out coverage and must keep split provenance attached.