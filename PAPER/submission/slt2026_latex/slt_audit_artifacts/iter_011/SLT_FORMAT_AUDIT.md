# SLT Format Audit Report

**Audit-only — no fixes applied.**

| Field | Value |
| --- | --- |
| TeX | `PAPER/submission/slt2026_latex/main.tex` |
| PDF | `PAPER/submission/slt2026_latex/build/main.pdf` |
| Track | double-blind |
| Lanes run | A (tex), B (pdf), C (visual) |
| Generated | 2026-07-01 (iter_011 post-revision) |

## Verdict

**Overall**: PASS (with advisories)

**Submission blockers** (FAIL): 0

## Compliance Summary

| Guideline | Status | Lane | Notes |
| --- | --- | --- | --- |
| LENGTH (6+2) | PASS | B | 7 pages total; content through page 6; refs pages 6–7 |
| LANGUAGE | PASS | A,B,C | English throughout |
| MARGINS | PASS | B | Right-margin overflow on page 4 resolved in post-audit revision |
| FONT FACE | PASS | B | Times + Computer Modern |
| FONT SIZE | ADVISORY | B | Min 8.97 pt in caption/abstract band |
| TITLE | PASS | A,B,C | Title Case |
| AUTHOR LIST | PASS | A,B,C | Double-blind (no author block) |
| ABSTRACT | PASS | A,B,C | 129 words |
| BODY | PASS | A,C | IEEEtran headings |
| REFERENCES | PASS | A,B,C | Numbered bracket citations |
| ILLUSTRATIONS | PASS | B,C | Tables captioned |
| PAGE NUMBERS | PASS | A,B,C | None visible |

## Submission Blockers

None.

## Advisories

### [ADVISORY] FONT SIZE — 8.97 pt auxiliary text
- **Provenance**: [Script]
- **Rule**: Minimum 9 pt; IEEEtran caption/abstract exception
- **Finding**: Min detected 8.97 pt in template auxiliary bands

### [ADVISORY] LENGTH — references share page 6 with body
- **Provenance**: [Script]
- **Rule**: 6+2 page budget
- **Finding**: REFERENCES begin at bottom of page 6; page 7 continues bibliography (within 2-page ref allowance)

## Lane Artifacts

- Lane A: `slt_audit_artifacts/iter_011/lane_a/`
- Lane B: `slt_audit_artifacts/iter_011/lane_b/`
- Lane C: `slt_audit_artifacts/iter_011/lane_c/pages/`

## Commands Run

```bash
uv run --system-certs --with pymupdf python ~/.codex/skills/slt-format-audit/scripts/slt_checks.py build/main.pdf --tex-file main.tex --track double-blind
uv run --system-certs --with pymupdf python ~/.codex/skills/slt-format-audit/scripts/slt_checks.py build/main.pdf --track double-blind
uv run --system-certs --with pymupdf python ~/.codex/skills/slt-format-audit/scripts/slt_checks.py build/main.pdf --render-dir slt_audit_artifacts/iter_011/lane_c/pages --render-dpi 150
```
