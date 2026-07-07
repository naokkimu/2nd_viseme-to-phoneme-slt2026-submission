# Custom-Token Neural Recognizability Smoke

This smoke creates non-destructive custom-token label artifacts and separates token-label recognizability from downstream text recoverability.

## External Decoder Status

- Expected repo check: `test -d /Volumes/ly_backup/lyworks/cpu-local-streaming-neural-to-phoneme-decoding` -> path not found
- SpeechBCI candidate repo: `/Volumes/ly_backup/lyworks/speechBCI` exists=True
- SpeechBCI private TFRecord dir: `/oak/stanford/groups/henderj/fwillett/speechPaperRelease_08_20/derived/tfRecords` exists=False
- Training status: not_run_private_tfrecords_missing

## Metrics

- identity: K=39, nClasses=40, token_error_rate=0.0000, PER_like=0.0000, recoverability_WER=0.0000, final_WER_status=not_connected_to_neural_decoder
- medium_compression1: K=9, nClasses=10, token_error_rate=0.0000, PER_like=0.2842, recoverability_WER=0.4952, final_WER_status=not_connected_to_neural_decoder
- lexicon_optimized_weird_k8: K=8, nClasses=9, token_error_rate=0.0000, PER_like=0.5518, recoverability_WER=0.6836, final_WER_status=not_connected_to_neural_decoder
- lexical_adversarial_k8: K=8, nClasses=9, token_error_rate=0.0000, PER_like=0.8360, recoverability_WER=0.8043, final_WER_status=not_connected_to_neural_decoder
- modality_bci_motor_articulator: K=8, nClasses=9, token_error_rate=0.0000, PER_like=0.3181, recoverability_WER=0.4831, final_WER_status=not_connected_to_neural_decoder

Guardrail: token_error_rate here is a label-roundtrip smoke metric, not neural decoder performance. Neural training remains blocked by missing local TFRecords and is not launched by default.