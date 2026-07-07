# SLT Format Audit Report (Closeout)

**Audit-only — no fixes applied.**

| Field | Value |
| --- | --- |
| TeX | `PAPER/submission/slt2026_latex/main.tex` |
| PDF | `PAPER/submission/slt2026_latex/build/main.pdf` |
| Track | double-blind |
| Lanes run | A (tex), B (pdf), D (packet @200 DPI), C (all 6 full-page PNGs read) |
| Lane C log | `slt_audit_artifacts/closeout/lane_c/VISUAL_PAGE_LOG.yaml` |
| Visual gate | PASS |
| Generated | 2026-07-01 (pre-submission closeout) |

## Verdict

**Overall**: **PASS with advisories**

**Submission blockers** (FAIL): **0**

## Compliance Summary

| Guideline | Status | Lane | Notes |
| --- | --- | --- | --- |
| LENGTH (6+2) | PASS | B,C | 6 pages total (5 content + refs on p.6) |
| LANGUAGE | PASS | A,B,C | English |
| MARGINS | PASS | A,B,C | Letter; no gutter overflow |
| FONT FACE | PASS | B | CM / NimbusRom |
| FONT SIZE | ADVISORY | B,C | Min 8.88 pt (IEEE caption band) |
| TITLE | PASS | A,C | Bold Title case |
| AUTHOR LIST | PASS | A,C | Double-blind OK |
| ABSTRACT | PASS | A,B,C | 110 words |
| BODY | PASS | C | IEEE headings; Limitations `\paragraph{}` blocks |
| REFERENCES | PASS | B,C | [1]–[11] continuous on p.6 |
| ILLUSTRATIONS | PASS | B,C | Tables captioned; margins OK |
| PAGE NUMBERS | PASS | B,C | None visible |

## Advisories

### [ADVISORY] BODY — Section IV orphan (p.3)

- **Provenance**: [Visual]
- **Anchor**: PDF page 3
- **Status**: P2 polish

### [ADVISORY] LENGTH — dense final page (p.6)

- **Provenance**: [Script] + [Visual]
- **Anchor**: PDF page 6
- **Finding**: Section IX, Conclusion, References, and Tables IX–XII on same page; within 6-page cap.
- **Status**: P2

### [ADVISORY] FONT SIZE — 8.88 pt minimum

- **Provenance**: [Script]
- **Status**: P2 (IEEE abstract/caption bands)

## Visual Page Log (Lane C)

| Page | Render read | Notes |
| --- | --- | --- |
| 1 | yes | Title/abstract OK |
| 2 | yes | Method + setup |
| 3 | yes | Tables I–III; Section IV orphan (P2) |
| 4 | yes | Tables IV–VII; Sections V–VI |
| 5 | yes | Table VIII; Discussion; Limitations start |
| 6 | yes | Tables IX–XII; Conclusion; References |

**Lane C complete**: yes (all full-page PNGs read; see `lane_c/VISUAL_PAGE_LOG.yaml`)

## Aesthetic Audit (Lane D)

- Camera-ready visual status: **Pass with minor polish**
- Overall aesthetic risk: **Low**
- See `lane_d/AESTHETIC_AUDIT.md`

## Lane Artifacts

- Lane A: `slt_audit_artifacts/closeout/lane_a/`
- Lane B: `slt_audit_artifacts/closeout/lane_b/`
- Lane D: `slt_audit_artifacts/closeout/lane_d/packet/`
- Lane C: `slt_audit_artifacts/closeout/lane_c/VISUAL_PAGE_LOG.yaml`

## Commands Run

```bash
uv run --system-certs --with pymupdf python slt_checks.py ... --tex-file main.tex  # exit 0
uv run --system-certs --with pymupdf python slt_checks.py ...                     # exit 0
uv run ... aesthetic_review_packet.py build/main.pdf --dpi 200                    # exit 0
uv run ... validate_visual_gate.py --out_dir closeout                             # exit 0
```
