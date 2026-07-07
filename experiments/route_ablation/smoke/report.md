# Route Ablation Smoke Report

This smoke compares whether collapsing compressed tokens to a 1-best phoneme path is an early bottleneck.

## identity

- R1 WER: 0.0000
- R3 WER: 0.0000
- R1 minus R3 WER: 0.0000
- Interpretation: No R1 penalty observed in this smoke.

## medium_compression1

- R1 WER: 0.8654
- R3 WER: 0.3539
- R1 minus R3 WER: 0.5115
- Interpretation: 1-best phoneme collapse is worse in this smoke.

LLM/RRF routes are marked `not_run_unconfigured` because default verification must avoid unconstrained or paid LLM generation.