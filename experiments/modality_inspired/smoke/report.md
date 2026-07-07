# Modality-Inspired Map Comparison

These are transcript-only recoverability profiles for hypothesis maps. They do not establish modality-optimal or neural separability claims.

## Recoverability Profiles

- lexical_adversarial_k8 (adversarial_control): K=8, compression=0.7949, WER=0.7743, Oracle@100=0.7372900851161721, candidate_count=30.0
- identity (identity_control): K=39, compression=0.0000, WER=0.0000, Oracle@100=0.0, candidate_count=30.0
- modality_generic_articulatory (modality_inspired): K=9, compression=0.7692, WER=0.2892, Oracle@100=0.18357487922705315, candidate_count=30.0
- modality_lip_viseme (modality_inspired): K=12, compression=0.6923, WER=0.3831, Oracle@100=0.269496204278813, candidate_count=30.0
- modality_emg_muscle (modality_inspired): K=7, compression=0.8205, WER=0.4546, Oracle@100=0.3448355187485623, candidate_count=30.0
- modality_bci_motor_articulator (modality_inspired): K=8, compression=0.7949, WER=0.4649, Oracle@100=0.41212330342765124, candidate_count=30.0
- modality_ultrasound_tongue (modality_inspired): K=8, compression=0.7949, WER=0.4980, Oracle@100=0.42270531400966177, candidate_count=30.0
- lexicon_optimized_weird_k8 (optimized_control): K=8, compression=0.7949, WER=0.5510, Oracle@100=0.5271451575799402, candidate_count=30.0
- random_balanced_k8_seed7 (random_matched_or_near_k): K=8, compression=0.7949, WER=0.1320, Oracle@100=0.014492753623188406, candidate_count=30.0

## Assumptions

- modality_lip_viseme: Groups emphasize broad visible lip/face articulation. | Voicing and many internal tongue distinctions are not assumed visible.
- modality_emg_muscle: Groups approximate muscle-region activation: lips, jaw/vowel opening, tongue tip, tongue body, velum, laryngeal. | This is not an EMG classifier result; it is a recoverability stress profile.
- modality_ultrasound_tongue: Groups emphasize tongue body/tip shape and backness. | Lip-only and laryngeal distinctions are intentionally coarse.
- modality_bci_motor_articulator: Groups approximate high-level articulator motor commands. | No private patient or neural data is used.
- modality_generic_articulatory: Groups preserve broad place/manner-like articulatory categories. | This is a generic articulatory baseline, not tied to one sensor.

Paper wording: describe these as modality-inspired recoverability profiles only.