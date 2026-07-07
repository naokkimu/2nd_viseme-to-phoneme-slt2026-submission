## 1. Overall score out of 6

**4 / 6**

## 2. Confidence out of 5

**4 / 5**

## 3. Main strengths

- The manuscript is now clearly scoped as a controlled decoding/recoverability study, not a full modern VSR benchmark.
- The main pub500 result is traceable to the supplied evidence: Beam 68.72%, LLM-only/RRF+KenLM 71.29%, +2.57 pt, with degradation 5.22%.
- The paper explicitly reports that KenLM-only is null and that RRF+KenLM matches LLM-only on the fixed-pool row, which avoids overstating KenLM's role.
- Live-path accounting is useful: live beam and cached RRF+KenLM reproduce the stored-pool result within about 0.1 pt, with measured latency.
- The limitations section correctly flags stored-pool scope, proprietary LLM dependence, transcript-only recoverability, and absence of full VSR benchmarking.

## 4. Main weaknesses

- The headline title and framing still risk overselling RRF+KenLM: the supplied evidence shows the full fixed-pool gain is already achieved by LLM-only, while KenLM-only is exactly null.
- Hyperparameter selection remains hard to audit. The paper says configurations were pre-selected from grids, but the supplied evidence does not establish pre-registration or protect against post-hoc selection.
- The recoverability section is a major claimed contribution, but the prompt-provided evidence files do not include the random-map/budget artifacts supporting Tables 4 and 5. As reviewed here, those claims are under-supported.
- Map generalization is thin. `medium_compression1` and `strong_9` have identical rows in the supplied CSV, which may be legitimate but looks suspicious without explanation.
- The main gain is modest and evaluated on only 498 short LRS3 utterances. The paper reports uncertainty for the anchor condition but not for map-generalization rows.
- The degradation rate is nontrivial: 5.22% of utterances get worse, and score fusion gives similar accuracy with lower degradation. The paper notes this, but the proposed operating point is not fully justified.
- The proprietary LLM scoring path limits reproducibility. Cached runs are useful for deployment accounting, but they do not substitute for independent rerun reproducibility.

## 5. Blocking issues, if any

- **No fatal blocking issue for a controlled SLT decoding study**, provided the venue accepts the limited scope.
- **Near-blocking evidence gap:** recoverability tables and random-map claims need auditable artifacts in the supplied evidence set or should be softened further.
- **Near-blocking interpretation issue:** the manuscript should avoid implying that KenLM materially improves the headline result unless it foregrounds that LLM-only equals RRF+KenLM in the main fixed-pool comparison.

## 6. Whether this reviewer score is >4

**No.**
