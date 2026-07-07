## Score

**4.5 / 6**

## Confidence

**4 / 5**

## Strengths

- The paper is now properly framed as a **controlled decoding / recoverability** study, not as a full modern VSR benchmark.
- The core empirical claim is supported by the listed evidence: on `N=498`, RRF+KenLM and LLM-only both reach **71.29% SeqAcc**, a **+2.57 pt** gain over beam at **68.72%**, with **5.22% degradation**.
- The KenLM interpretation is appropriately constrained. The manuscript states that **KenLM-only is null** and that RRF+KenLM matches LLM-only on the fixed-pool row, so the observed gain is not misattributed to KenLM.
- The cache regimes are separated clearly: stored-pool reranking, live cached reranking, and cold-cache/API reranking. The latency evidence supports the stated distinction.
- The recoverability section now uses `M` for map class count and `K` for candidate pool size, reducing notation ambiguity.
- The transcript-only recoverability claims are mostly cautious: the paper states that these are structural, correlational, and not evidence of end-to-end visual recognizability.

## Weaknesses

- The methodological contribution is narrower than the title and framing may initially suggest. The effective result is mostly **LLM plausibility reranking over stored or live-generated N-best pools**, while KenLM contributes little or nothing in the main fixed-pool comparison.
- The LLM scorer is proprietary and only described at a high level. Deterministic API scoring helps reproducibility somewhat, but the exact scoring behavior is not independently reproducible.
- The evaluation remains small: public LRS3 subset, `N=498`, short utterances, and no comparison to stronger full VSR systems. This is acceptable only because the paper explicitly limits its scope.
- Some secondary claims in the manuscript depend on artifacts not included in the allowed evidence list, especially the bundled RRF no-LM configuration and knob-sweep table. I do not treat those as blockers, but they are weaker than the fixed-pool/component and deployment claims supported by the listed files.
- Map generalization is limited. `medium_compression1` and `strong_9` appear numerically identical in the listed map evidence, so the map-sensitivity argument should be read as preliminary rather than broad generalization.
- Recoverability evidence is useful but synthetic/transcript-only; it supports a structural-prerequisite argument, not a causal explanation for the observed LRS3 reranking gains.

## Blocking Issues

None.

The current manuscript is acceptable as a controlled decoding/recoverability paper if reviewed under the stated scope. I do not see a remaining methodological blocker after the final notation/source/cache fixes.

## Whether Score > 4

**Yes.**
