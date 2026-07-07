# Verification — iter_004

## Evidence provenance
| Claim in manuscript | Source | Hash |
|---|---|---|
| RRF λ=0 SeqAcc 70.80%, Δ+2.08 | table_lambda_mc1.csv row 3 | b8b61a7e... |
| RRF+KenLM λ=1 SeqAcc 71.29%, Δ+2.57 | table_lambda_mc1.csv row 7 | b8b61a7e... |
| KenLM increment +0.49 pt | computed 71.29−70.80 from same CSV | — |
| RRF K=20→30 λ=0 +0.24 pt | tableZ rows RRF K=20/30 g<=12 | e27c4963... |
| Gate off +3.22 pt, 8.4% degrade | tableZ RRF+KenLM K=30 gate=off | e27c4963... |

## Compile
- Command: `latexmk -pdf -interaction=nonstopmode -output-directory=build main.tex`
- Result: **PASS** (build/main.pdf, 3 pages)

## Diff
- Saved: iter_004/diff.patch

## Orphan claims
- 0 new numbers without artifact trace

## Post-revision reviewer satisfaction (full rerun summary)
| Reviewer | Pre-edit | Post-edit |
|---|---:|---:|
| methodology-skeptic | 3 | **4** |
| systems-pragmatist | 4 | 4 |
| slt-fit-advocate | 5 | 5 |
| Mean overall | 4.00 | **4.33** |
| Floor | 3 (fail) | **4 (pass)** |

Composite writing: Pass (Critical=0, Major=0 open after edits)
