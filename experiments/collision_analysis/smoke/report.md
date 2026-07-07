# Minimal-Pair and High-Frequency Collision Analysis

This smoke separates candidate-count effects from high-frequency and minimal-pair-like token collisions.

## Summary

- identity (identity): freq_weighted_collision=0.0000, minimal_pair_collision_rate=0.0000, high_frequency_collision=0.0000, rank_collapse_rate=0.0000, WER=0.0000
- medium_compression1 (designed_compressed): freq_weighted_collision=0.1304, minimal_pair_collision_rate=0.0000, high_frequency_collision=0.1304, rank_collapse_rate=1.0000, WER=0.3539
- stress_consonants_collapsed_vowels_preserved (phonology_stress_test): freq_weighted_collision=0.0870, minimal_pair_collision_rate=1.0000, high_frequency_collision=0.0870, rank_collapse_rate=1.0000, WER=0.6011

## Top Collision Groups

- medium_compression1 g0001: words=[where your], WER_contribution=0.0870, rank_collapse_rate=1.0000, minimal_pairs=[]
- medium_compression1 g0002: words=[to be], WER_contribution=0.0435, rank_collapse_rate=1.0000, minimal_pairs=[]
- stress_consonants_collapsed_vowels_preserved g0002: words=[in it], WER_contribution=0.0870, rank_collapse_rate=1.0000, minimal_pairs=[in/it]
- stress_consonants_collapsed_vowels_preserved g0001: words=[for your], WER_contribution=0.0435, rank_collapse_rate=1.0000, minimal_pairs=[for/your]

## Probe Pairs

- identity to/do: same_signature=False, corpus_counts=(2,0), quantitative_use=yes
- identity to/two: same_signature=True, corpus_counts=(2,0), quantitative_use=yes
- identity bat/pat: same_signature=False, corpus_counts=(0,0), quantitative_use=lexicon_only_probe
- identity can/man: same_signature=False, corpus_counts=(0,0), quantitative_use=lexicon_only_probe
- identity right/light: same_signature=False, corpus_counts=(0,0), quantitative_use=lexicon_only_probe
- medium_compression1 to/do: same_signature=True, corpus_counts=(2,0), quantitative_use=yes
- medium_compression1 to/two: same_signature=True, corpus_counts=(2,0), quantitative_use=yes
- medium_compression1 bat/pat: same_signature=True, corpus_counts=(0,0), quantitative_use=lexicon_only_probe
- medium_compression1 can/man: same_signature=True, corpus_counts=(0,0), quantitative_use=lexicon_only_probe
- medium_compression1 right/light: same_signature=True, corpus_counts=(0,0), quantitative_use=lexicon_only_probe
- stress_consonants_collapsed_vowels_preserved to/do: same_signature=True, corpus_counts=(2,0), quantitative_use=yes
- stress_consonants_collapsed_vowels_preserved to/two: same_signature=True, corpus_counts=(2,0), quantitative_use=yes
- stress_consonants_collapsed_vowels_preserved bat/pat: same_signature=True, corpus_counts=(0,0), quantitative_use=lexicon_only_probe
- stress_consonants_collapsed_vowels_preserved can/man: same_signature=True, corpus_counts=(0,0), quantitative_use=lexicon_only_probe
- stress_consonants_collapsed_vowels_preserved right/light: same_signature=True, corpus_counts=(0,0), quantitative_use=lexicon_only_probe

Do not treat lexicon-only probes as quantitative corpus evidence.