# SLT Format Audit — iter_012

**Verdict:** PASS with advisories (0 blockers)

**PDF:** `build/main.pdf` (7 pages; content pages 1–6)

## Issues (8 advisories)

| ID | Page | Severity | Note |
|---|---|---|---|
| FONT_SIZE | Global | Minor | Min 8.97 pt (IEEE abstract/captions) |
| LENGTH | 7 | Minor | References page heuristic |
| VISUAL_LAYOUT | 4 | Major advisory | Right margin overflow x=614.2pt (resizebox applied to Table external_baselines) |
| TEX_LAYOUT_HACK | results.tex | Minor | vspace in table footnotes |
| TEX_ANONYMITY | main.tex | Minor | No author block (double-blind) |
| TEX_REFERENCES | main.tex | Minor | Verify bracket citations |

## Commands

```bash
cd PAPER/submission/slt2026_latex
uv run --system-certs --with pymupdf python ~/.codex/skills/slt-format-audit/scripts/slt_checks.py \
  build/main.pdf --tex-file main.tex --track double-blind \
  --render-dir slt_audit_artifacts/iter_012/lane_c/pages --render-dpi 150
```

Rendered pages: `slt_audit_artifacts/iter_012/lane_c/pages/page-01.png` … `page-07.png`
