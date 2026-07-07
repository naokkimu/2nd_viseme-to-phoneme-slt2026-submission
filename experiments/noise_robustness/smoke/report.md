# Noise Robustness Smoke Report

This smoke separates clean-token recoverability from robustness under deterministic synthetic upstream token errors.

Do not interpret these perturbations as a learned neural recognizer confusion model.

## Clean Recoverability

- lexical_adversarial_k8 adjacent_class_confusion: clean WER=0.8043, Oracle@100=0.7488
- lexical_adversarial_k8 class_specific_confusion: clean WER=0.8043, Oracle@100=0.7488
- lexical_adversarial_k8 deletion: clean WER=0.8043, Oracle@100=0.7488
- lexical_adversarial_k8 dropout: clean WER=0.8043, Oracle@100=0.7488
- lexical_adversarial_k8 insertion: clean WER=0.8043, Oracle@100=0.7488
- lexical_adversarial_k8 substitution: clean WER=0.8043, Oracle@100=0.7488
- lexicon_optimized_weird_k8 adjacent_class_confusion: clean WER=0.6063, Oracle@100=0.6063
- lexicon_optimized_weird_k8 class_specific_confusion: clean WER=0.6063, Oracle@100=0.6063
- lexicon_optimized_weird_k8 deletion: clean WER=0.6063, Oracle@100=0.6063
- lexicon_optimized_weird_k8 dropout: clean WER=0.6063, Oracle@100=0.6063
- lexicon_optimized_weird_k8 insertion: clean WER=0.6063, Oracle@100=0.6063
- lexicon_optimized_weird_k8 substitution: clean WER=0.6063, Oracle@100=0.6063
- medium_compression1 adjacent_class_confusion: clean WER=0.4517, Oracle@100=0.2971
- medium_compression1 class_specific_confusion: clean WER=0.4517, Oracle@100=0.2971
- medium_compression1 deletion: clean WER=0.4517, Oracle@100=0.2971
- medium_compression1 dropout: clean WER=0.4517, Oracle@100=0.2971
- medium_compression1 insertion: clean WER=0.4517, Oracle@100=0.2971
- medium_compression1 substitution: clean WER=0.4517, Oracle@100=0.2971
- random_balanced_k8_seed7 adjacent_class_confusion: clean WER=0.1981, Oracle@100=0.0217
- random_balanced_k8_seed7 class_specific_confusion: clean WER=0.1981, Oracle@100=0.0217
- random_balanced_k8_seed7 deletion: clean WER=0.1981, Oracle@100=0.0217
- random_balanced_k8_seed7 dropout: clean WER=0.1981, Oracle@100=0.0217
- random_balanced_k8_seed7 insertion: clean WER=0.1981, Oracle@100=0.0217
- random_balanced_k8_seed7 substitution: clean WER=0.1981, Oracle@100=0.0217

## Robustness Slopes

- random_balanced_k8_seed7 dropout: slope=3.4300, AURC=0.3696, max_rate=10
- random_balanced_k8_seed7 deletion: slope=3.1884, AURC=0.3575, max_rate=10
- medium_compression1 deletion: slope=2.9710, AURC=0.6002, max_rate=10
- random_balanced_k8_seed7 adjacent_class_confusion: slope=2.5362, AURC=0.3249, max_rate=10
- random_balanced_k8_seed7 insertion: slope=2.5362, AURC=0.3249, max_rate=10
- medium_compression1 dropout: slope=2.3188, AURC=0.5676, max_rate=10
- medium_compression1 insertion: slope=1.9807, AURC=0.5507, max_rate=10
- medium_compression1 substitution: slope=1.7633, AURC=0.5399, max_rate=10
- random_balanced_k8_seed7 substitution: slope=1.7633, AURC=0.2862, max_rate=10
- lexicon_optimized_weird_k8 insertion: slope=1.7633, AURC=0.6944, max_rate=10
- medium_compression1 adjacent_class_confusion: slope=1.2077, AURC=0.5121, max_rate=10
- lexicon_optimized_weird_k8 deletion: slope=0.9903, AURC=0.6558, max_rate=10
- random_balanced_k8_seed7 class_specific_confusion: slope=0.7729, AURC=0.2367, max_rate=10
- lexicon_optimized_weird_k8 adjacent_class_confusion: slope=0.7729, AURC=0.6449, max_rate=10
- lexicon_optimized_weird_k8 substitution: slope=0.7729, AURC=0.6449, max_rate=10
- lexical_adversarial_k8 substitution: slope=0.6522, AURC=0.8370, max_rate=10
- lexical_adversarial_k8 deletion: slope=0.4348, AURC=0.8261, max_rate=10
- lexical_adversarial_k8 class_specific_confusion: slope=0.2174, AURC=0.8152, max_rate=10
- lexical_adversarial_k8 insertion: slope=0.2174, AURC=0.8152, max_rate=10
- lexicon_optimized_weird_k8 dropout: slope=0.0000, AURC=0.6063, max_rate=10
- medium_compression1 class_specific_confusion: slope=0.0000, AURC=0.4517, max_rate=10
- lexical_adversarial_k8 adjacent_class_confusion: slope=-0.1208, AURC=0.7983, max_rate=10
- lexicon_optimized_weird_k8 class_specific_confusion: slope=-0.2174, AURC=0.5954, max_rate=10
- lexical_adversarial_k8 dropout: slope=-0.6763, AURC=0.7705, max_rate=10