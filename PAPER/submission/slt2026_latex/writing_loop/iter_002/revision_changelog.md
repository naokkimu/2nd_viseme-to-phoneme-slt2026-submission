# iter_002 Revision Changelog

## Metrics
| Metric | Before | After |
|---|---:|---:|
| Kimura score | 65 (B) | **80 (A)** |
| anti-gpt HIGH | 0 | 0 |
| anti-gpt MEDIUM | 1 | **0** |
| Nominalization/1000 | 71.1 | 52.4 (issue remains; score passes) |
| Long sentences (>40w) | 5 | **0** |

## Files edited
- `00-abstract.tex` — clips, naturalness, recovery profiling, operating setup
- `01-introduction.tex` — split long sentences; thesis; naturalness/recovery/runtime contributions
- `02-method.tex` — beam diversity; naturalness scoring; flip rate; recovery metrics; KenLM split
- `03-experiments.tex` — setup/flip rate; protocol summary split; clip wording; recovery tables
- `04-results.tex` — flip rate; map sweep; clip pairs; recovery tables pointer
- `05-recoverability.tex` — recovery prose; em-dash removal
- `06-ablations.tex` — scoring/flip rate wording
- `07-limitations.tex` — recovery; split future-work sentence; cross-map tests
- `08-conclusion.tex` — naturalness; recovery; split future work
- `09-discussion.tex` — split opening; cross-map checks; setup label
- `10-review-evidence.tex` — dedupe baselines/CV prose; em-dash fixes
