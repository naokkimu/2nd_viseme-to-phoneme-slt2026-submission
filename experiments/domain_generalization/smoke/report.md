# Dataset and Domain Generalization Smoke

This transcript-only smoke compares map rankings and ambiguity signals across explicitly documented corpus domains.

## Corpora

- lrs3_train_head_smoke: existing_lrs3_style_train_transcripts; provenance=Existing repository data/train.txt; used as the current in-repo transcript baseline.
- harvard_ieee_sentence_smoke: phonetically_balanced_speech_test_sentences; provenance=Small manually curated smoke subset from the standard Harvard/IEEE phonetically balanced sentence lists used in speech intelligibility testing.

## Recoverability Ranking

- harvard_ieee_sentence_smoke: identity WER=0.042, random_balanced_k8_seed7 WER=0.317, medium_compression1 WER=0.358, lexicon_optimized_weird_k8 WER=0.600, lexical_adversarial_k8 WER=0.667
- lrs3_train_head_smoke: identity WER=0.000, random_balanced_k8_seed7 WER=0.132, medium_compression1 WER=0.354, lexicon_optimized_weird_k8 WER=0.551, lexical_adversarial_k8 WER=0.774

## Stability Metrics

- harvard_ieee_sentence_smoke WER_rank_spearman vs lrs3_train_head_smoke: 0.9999999999999998
- harvard_ieee_sentence_smoke Oracle@100_WER_rank_spearman vs lrs3_train_head_smoke: 0.9999999999999998
- lrs3_train_head_smoke WER_rank_spearman vs lrs3_train_head_smoke: 0.9999999999999998
- lrs3_train_head_smoke Oracle@100_WER_rank_spearman vs lrs3_train_head_smoke: 0.9999999999999998

Guardrail: these results test transcript-domain sensitivity only. They do not establish acoustic, visual, EMG, or neural recognizer generalization.