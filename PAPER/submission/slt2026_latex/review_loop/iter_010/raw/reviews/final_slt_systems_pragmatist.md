## Score

**4.2 / 6**

## Confidence

**4 / 5**

## Strengths

- The revised manuscript now clearly separates **stored-pool reranking**, **live cached reranking**, and **cold-cache/API reranking**, which removes the main systems ambiguity I would otherwise treat as blocking.
- The deployment table is supported by the listed evidence: stored KenLM+RRF is genuinely sub-millisecond, live cached end-to-end median is about 115 ms/utterance, and uncached API latency is explicitly much larger.
- The paper is appropriately cautious about scope: it states this is a controlled decoding/reranking study, not a full modern VSR benchmark.
- Component isolation is strong: the evidence shows KenLM-only is null, LLM-only matches RRF+KenLM on the fixed-pool row, and score fusion is a credible lower-degradation alternative.
- The live path is a useful addition: regenerated beam hypotheses produce nearly the same SeqAcc as stored pools, making the stored-pool result less artificial.

## Weaknesses

- The systems story is still somewhat awkward because the headline configuration is named **RRF+KenLM**, but the evidence shows the actual gain is driven by LLM plausibility and that RRF+KenLM exactly matches LLM-only on the anchor row. This is disclosed, but the title and headline framing still overemphasize KenLM/RRF as the operating contribution.
- Cold-cache cost is only measured on a 40-utterance subset with 28 API calls. The manuscript states pub500 cold-cache would have at most 352 gated calls, but does not estimate or bound full-run wall-clock cost beyond extrapolation.
- The deployment evidence is single-environment and short-utterance specific. The 4-second LRS3 clip cap and p95 live beam latency should be treated as a narrow operating regime, not a general real-time VSR claim.
- Map generalization is limited: `medium_compression1` and `strong_9` appear numerically identical in the evidence, so the apparent four-map sensitivity is less independent than the table may suggest.
- Recoverability analysis is carefully labeled transcript-only, but it remains only loosely connected to the reranking result. It supports intuition about collision structure, not a systems conclusion about visual decoding performance under map redesign.

## Blocking Issues

- **No hard blocking issue remains** after the final notation/source fixes.
- I would not block acceptance on the remaining limitations, because the current text now discloses the operational regimes and avoids claiming cold-cache real-time behavior.

## Whether Score > 4

**Yes.** The score is above 4 because the manuscript now makes a defensible systems claim: fixed-recognizer V2P candidate pools can be improved by cached LLM plausibility reranking, with measured live-path latency and explicit cold-cache caveats.
