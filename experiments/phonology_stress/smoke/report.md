# Phonological Stress-Test Smoke Report

This smoke compares English text recoverability losses from targeted phonological collapses.

Do not overclaim universal phonology from these English transcript-only results.

## Recoverability Loss Ranking

- stress_consonants_collapsed_vowels_preserved (consonant_collapse): WER=0.6011, Oracle@100_WER=0.4887, delta_WER_vs_identity=0.6011, candidate_count=100.0
- stress_place_preserved_manner_collapsed (place_preserved): WER=0.2299, Oracle@100_WER=0.0886, delta_WER_vs_identity=0.2299, candidate_count=100.0
- stress_vowels_collapsed_consonants_preserved (vowel_collapse): WER=0.1848, Oracle@100_WER=0.0660, delta_WER_vs_identity=0.1848, candidate_count=100.0
- stress_manner_preserved_place_collapsed (manner_preserved): WER=0.1176, Oracle@100_WER=0.0370, delta_WER_vs_identity=0.1176, candidate_count=100.0
- stress_voicing_collapsed (voicing_collapse): WER=0.0370, Oracle@100_WER=0.0000, delta_WER_vs_identity=0.0370, candidate_count=100.0
- identity (identity): WER=0.0000, Oracle@100_WER=0.0000, delta_WER_vs_identity=0.0000, candidate_count=85.3
- stress_nasality_collapsed (nasality_collapse): WER=0.0000, Oracle@100_WER=0.0000, delta_WER_vs_identity=0.0000, candidate_count=85.3