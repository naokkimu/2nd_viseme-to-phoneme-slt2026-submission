# Compression / Recoverability / Cost Pareto Frontier

This report summarizes compression, recoverability, and practical cost together. It does not select the maximum-accuracy map without cost context.

## Non-Dominated Rows

- random_balanced_k8_seed9 [random_distribution default]: K=8, compression=0.7949, WER=0.0898, SeqAcc=0.0, cost=0.9071, candidate_count=100.0, lattice_size=None
- random_balanced_k8_seed7 [optimized_weird default]: K=8, compression=0.7949, WER=0.1320, SeqAcc=0.3333333333333333, cost=0.8873, candidate_count=30.0, lattice_size=None
- random_balanced_k8_seed7 [budget_sweep beam_width=30;nbest_budget=10;llm_rerank_budget=0]: K=8, compression=0.7949, WER=0.1981, SeqAcc=0.0, cost=0.8681, candidate_count=30.0, lattice_size=500012068352.0
- random_unbalanced_k8_seed7 [optimized_weird default]: K=8, compression=0.7949, WER=0.2509, SeqAcc=0.0, cost=0.7260, candidate_count=30.0, lattice_size=None
- lexicon_optimized_weird_k8 [optimized_weird default]: K=8, compression=0.7949, WER=0.5510, SeqAcc=0.0, cost=0.6607, candidate_count=30.0, lattice_size=None
- lexical_adversarial_k8 [budget_sweep beam_width=30;nbest_budget=10;llm_rerank_budget=0]: K=8, compression=0.7949, WER=0.8043, SeqAcc=0.0, cost=0.4116, candidate_count=30.0, lattice_size=1000000000000.0
- medium_compression1 [route_ablation route_id=R3;route_name=token_to_direct_word_lattice]: K=9, compression=0.7692, WER=0.3539, SeqAcc=0.0, cost=0.1725, candidate_count=100.0, lattice_size=None
- medium_compression1 [route_ablation route_id=R1;route_name=token_to_1best_phoneme_to_text]: K=9, compression=0.7692, WER=0.8654, SeqAcc=0.0, cost=0.1532, candidate_count=1.0, lattice_size=None
- lexicon_optimized_weird_k20 [optimized_weird default]: K=20, compression=0.4872, WER=0.1942, SeqAcc=0.0, cost=0.7454, candidate_count=30.0, lattice_size=None
- stress_vowels_collapsed_consonants_preserved [phonology_stress map_type=vowel_collapse]: K=25, compression=0.3590, WER=0.1848, SeqAcc=0.0, cost=0.8060, candidate_count=100.0, lattice_size=None
- stress_voicing_collapsed [phonology_stress map_type=voicing_collapse]: K=31, compression=0.2051, WER=0.0370, SeqAcc=0.6666666666666666, cost=0.9914, candidate_count=100.0, lattice_size=None
- stress_nasality_collapsed [phonology_stress map_type=nasality_collapse]: K=37, compression=0.0513, WER=0.0000, SeqAcc=1.0, cost=1.0064, candidate_count=85.33333333333333, lattice_size=None
- identity [route_ablation route_id=R3;route_name=token_to_direct_word_lattice]: K=39, compression=0.0000, WER=0.0000, SeqAcc=1.0, cost=0.0077, candidate_count=85.33333333333333, lattice_size=None

## Best Row Per Map

- identity (identity): WER=0.0000, compression=0.0000, cost=0.0077, status=non_dominated
- stress_nasality_collapsed (phonology_stress_test): WER=0.0000, compression=0.0513, cost=1.0064, status=non_dominated
- stress_voicing_collapsed (phonology_stress_test): WER=0.0370, compression=0.2051, cost=0.9914, status=non_dominated
- random_balanced_k8_seed9 (random_balanced): WER=0.0898, compression=0.7949, cost=0.9071, status=non_dominated
- stress_manner_preserved_place_collapsed (phonology_stress_test): WER=0.1176, compression=0.4615, cost=1.0167, status=dominated
- random_unbalanced_k8_seed8 (random_unbalanced): WER=0.1269, compression=0.7949, cost=0.9539, status=dominated
- random_balanced_k8_seed7 (random_balanced): WER=0.1320, compression=0.7949, cost=0.8873, status=non_dominated
- stress_vowels_collapsed_consonants_preserved (phonology_stress_test): WER=0.1848, compression=0.3590, cost=0.8060, status=non_dominated
- lexicon_optimized_weird_k20 (lexicon_optimized_weird): WER=0.1942, compression=0.4872, cost=0.7454, status=non_dominated
- random_balanced_k8_seed8 (random_balanced): WER=0.2154, compression=0.7949, cost=0.9184, status=dominated
- stress_place_preserved_manner_collapsed (phonology_stress_test): WER=0.2299, compression=0.4103, cost=0.9795, status=dominated
- random_unbalanced_k8_seed7 (random_unbalanced): WER=0.2509, compression=0.7949, cost=0.7260, status=non_dominated
- random_unbalanced_k8_seed9 (random_unbalanced): WER=0.2798, compression=0.7949, cost=0.7893, status=dominated
- medium_compression1 (designed_compressed): WER=0.3539, compression=0.7692, cost=0.1725, status=non_dominated
- strong_9 (designed_compressed): WER=0.3539, compression=0.7692, cost=0.7043, status=dominated

Missing metrics are preserved in `missing_metrics`; no values are invented.