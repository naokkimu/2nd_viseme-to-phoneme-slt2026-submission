1. **Readiness: Borderline**

2. **Critical issue count: 0**

3. **Major issue count: 3**

4. **Main writing risks**
- **Recoverability notation and definitions are not locally clear.** `K` is used for Top-K candidate pool size, RRF damping `k`, and “K=8 random-map distribution.” The recoverability section needs a distinct symbol/name for map token count and a local definition of balanced/unbalanced random maps.
- **Recoverability wording is internally tense.** It says the analysis is transcript-only and does not use the visual recognizer, but Table 4 says “WER is measured on the beam-best transcript.” That makes the setup hard to audit.
- **KenLM/RRF contribution can be misread.** Results correctly state that RRF+KenLM matches LLM-only exactly on the fixed-pool row, but ablation prose says adding KenLM weight improves RRF by +0.49 pt. Clarify that this is relative to beam+LLM RRF, not evidence that KenLM improves over LLM-only.
- **Evidence references are present but scattered.** Run IDs, CSV paths, and supplement paths appear across sections and comments. The manuscript should make the source file/run for each headline table explicit in captions or nearby prose.

5. **Required edits if not Pass**
- Rename or disambiguate the recoverability map-size notation, avoiding `K` for both candidate budget and map token count.
- Add one sentence defining the K=8 balanced/unbalanced random-map experiment: map construction, seeds, and whether “beam-best” is simulated or recognizer-derived.
- Rewrite the Table 4 caption or recoverability setup so “transcript-only” and “beam-best transcript” are not in conflict.
- Rephrase the KenLM/RRF claim to state: KenLM-only is null; LLM-only drives the fixed-pool gain; KenLM changes RRF behavior relative to beam+LLM RRF but does not improve over LLM-only in the factorial row.
- Add explicit evidence-source captions for deployment, main component results, map generalization, and recoverability tables.
