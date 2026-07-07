## 1. Overall Score Out Of 6

**4.3 / 6**

## 2. Confidence Out Of 5

**4 / 5**

## 3. Main Strengths

- **Clear SLT relevance:** The paper addresses compressed viseme-to-phoneme decoding, candidate-pool recoverability, and reranking under practical latency constraints, all of which fit SLT's speech/language technology scope.
- **Evidence-calibrated claims:** The manuscript no longer overclaims end-to-end lipreading improvement. It consistently frames the work as a controlled decoding and reranking study on fixed V2P N-best pools.
- **Useful deployment accounting:** The live-path evidence is a significant strength. The reported live beam median is about **112 ms/utterance**, cached live RRF+KenLM is about **115 ms/utterance**, and stored-pool reranking is sub-millisecond. This makes the practical trade-off legible.
- **Measured improvement is real and statistically supported:** On the main medium-compression condition, RRF+KenLM / LLM-only improves SeqAcc from about **68.72% to 71.29%** (**+2.57 pt**, CI **[+1.89, +3.27]**) on **N=498** utterances.
- **Limitations are unusually honest:** The paper explicitly states that recoverability analysis is transcript-only and correlational, that the study is not a modern full VSR benchmark, and that proprietary LLM scoring has privacy/cost implications.
- **Ablations improve interpretability:** The manuscript makes clear that KenLM-only is null, LLM-only explains the full headline gain in the fixed-pool row, and calibrated score fusion gives similar accuracy with lower degradation.

## 4. Main Weaknesses

- **The headline method is weaker than the title suggests:** The title emphasizes “Stored-Pool LLM Reranking and Recoverability Analysis,” which is fair, but the RRF+KenLM framing risks overselling KenLM. In the fixed-pool component table, **LLM-only and RRF+KenLM are identical**, while KenLM-only is null.
- **Gain is modest and comes with nontrivial degradation:** A +2.57 pt SeqAcc gain is useful, but **5.2% degradation** and **41.4% changed outputs** mean the reranker is not simply improving easy cases.
- **Evaluation scope is narrow:** The main evidence is **498 short public LRS3 utterances**, with no comparison against modern end-to-end VSR systems and no retraining of the visual encoder.
- **LLM dependence limits deployability:** Cached latency is attractive, but uncached live or deployment paths involve second-scale API latency.
- **Recoverability analysis is supportive but not decisive:** The transcript-only map analysis is useful for understanding collision structure, but it does not prove that map redesign will improve live visual decoding without retraining.
- **Map generalization is suggestive, not broad:** The added map table helps, but the map set is still small.

## 5. Blocking Issues, If Any

- **No blocking issue for an SLT submission, provided the paper remains framed as a controlled V2P decoding/reranking study.**

## 6. Whether This Reviewer Score Is >4

**Yes.**
