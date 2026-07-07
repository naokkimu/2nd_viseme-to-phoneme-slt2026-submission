# iter_005 Edit Log

Cluster: **MF-01 internal path/artifact leaks** + intro/limitations micro-paragraph merge + Kimura long-sentence trim.

| Issue ID | File | Change |
|---|---|---|
| MF-01-INTRO | `sections/01-introduction.tex` | `supplement/evidence/` → supplementary material; merged hypothesis micro-paragraphs |
| MF-01-METHOD | `sections/02-method.tex` | Removed `src/llm_reranking.py` path |
| MF-01-SETUP | `sections/03-experiments.tex` | Removed run slugs, manifest paths, artifact-path wording |
| MF-01-RESULTS | `sections/04-results.tex` | Removed RUN-ID; split oracle headroom sentence |
| MF-01-RECOV | `sections/05-recoverability.tex` | Removed CSV filename |
| MF-01-ABL | `sections/06-ablations.tex` | Removed ledger/CSV paths |
| MF-01-SEC10 | `sections/10-review-evidence.tex` | Removed RUN ID and wildcard CSV path |
| MF-03-LIMITS | `sections/07-limitations.tex` | Grouped scope block into 4 paragraphs |
| MF-03-ABSTRACT | `sections/00-abstract.tex` | Split scope cross-ref sentences |

Verification: `grep` on `sections/` shows zero internal path hits; `latexmk` → `build/main.pdf` OK.
