# LLM Dependency and Hallucination Audit

This smoke uses local deterministic mock selectors only. It makes zero paid API calls.

## Guidance

- Constrained reranking is evaluated only against supplied lattice candidates.
- Direct generation and map-definition-only outputs are treated as unconstrained and audited for candidate-OOV words.
- The report uses reference WER/CER and candidate membership, not subjective fluency.

## Aggregate Signals

- mock_constrained_llm_rerank: changed_rate=0.500, degradation_rate=0.000, hallucination_oov_rate=0.000, LLM_helped=3, LLM_hurt=0
- mock_direct_llm_generation: changed_rate=1.000, degradation_rate=1.000, hallucination_oov_rate=1.000, LLM_helped=0, LLM_hurt=6
- mock_lattice_candidate_rerank: changed_rate=0.000, degradation_rate=0.000, hallucination_oov_rate=0.000, LLM_helped=0, LLM_hurt=0
- mock_map_definition_only_generation: changed_rate=1.000, degradation_rate=1.000, hallucination_oov_rate=1.000, LLM_helped=0, LLM_hurt=6
- no_llm_top_candidate: changed_rate=0.000, degradation_rate=0.000, hallucination_oov_rate=0.000, LLM_helped=0, LLM_hurt=0

## Paper Use

Use these outputs to separate constrained reranking utility from unconstrained direct-generation risk. Do not present the mock reranker as a real LLM result.