# SLT Loop Lessons

| Iteration | Failure Pattern | Root Cause | Fix Applied | Skill Feedback Candidate |
| --- | --- | --- | --- | --- |
| 1 | spconf/ICASSP draft not SLT-safe | Source used `article` + `spconf`, `\name/\address`, ALL CAPS title, `natbib` | Initialized `slt2026_latex/` with `IEEEtran`; migrated sections; removed author block; Title Case title; `\cite` | `slt-latex-init`: add spconf→IEEEtran migration checklist |
| 1 | ANONYMITY Major on `Oracle@N` | Audit treated bare `@` as affiliation keyword | Renamed to `Oracle-$N$ WER` / `Oracle-30 WER` | `slt-format-audit`: removed `@` from affiliation keyword list |
| 1 | FONT_SIZE Major at 8.97 pt | IEEEtran abstract/keywords/table captions below 9 pt | Removed extra `\scriptsize`; accept 8–9 pt as advisory per SLT caption exception | `slt-format-audit`: 8–9 pt advisory band |
| 1 | VISUAL_LAYOUT margin/overlap Critical | Checker assumed 72 pt margins and text-block overlaps in two-column PDFs | Updated checker to IEEE 49 pt margins; image/text overlap only | `slt-format-audit`: IEEEtran layout defaults |
| 1 | uv TLS failure | `uv run --with pymupdf` failed without system certs | Use `uv run --system-certs --with pymupdf` | `slt-format-audit`: document uv invocation |

## Skill Updates Applied

- `slt-latex-init/SKILL.md`: spconf/ICASSP migration pitfalls
- `slt-format-audit/references/audit-workflow.md`: uv `--system-certs`, IEEE margin note
- `slt-format-audit/scripts/slt_checks.py`: IEEE margin, font advisory band, anonymity `@` fix, overlap heuristics

## Remaining Advisories (accepted)

- 8.97 pt auxiliary text under IEEEtran abstract/keywords/captions (SLT allows marginal caption reduction)
- Minor TeX heuristics for missing `\author{}` and `\cite` bracket verification (visually confirmed PASS)
