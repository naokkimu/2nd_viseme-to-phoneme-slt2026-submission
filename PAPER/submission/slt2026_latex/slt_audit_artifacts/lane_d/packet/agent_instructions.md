# Agent execution instructions for main.pdf

This packet is ready for Codex, Claude Code, or another coding agent that can run shell commands and inspect images.

## Required steps
1. Open every contact sheet listed below. Use these for macro-layout triage only.
2. Open full-page PNGs for all pages with figures, tables, equations, references, obvious whitespace, or any issue seen on the contact sheets.
3. For camera-ready or submission-critical review, open every full-page PNG at readable zoom.
4. Read `preflight.json`, `inspect.json`, and `latex_log_findings.txt` if present, but do not replace visual judgment with diagnostics.
5. Write the final audit in `audit_report_template.md` format, or fill `audit_findings_template.json` if structured output is requested.

## Contact sheets to inspect
- `contact_sheets/contact_sheet_01_p1-6.png`

## Full-page PNGs
- Page 1: `renders/page-1.png`
- Page 2: `renders/page-2.png`
- Page 3: `renders/page-3.png`
- Page 4: `renders/page-4.png`
- Page 5: `renders/page-5.png`
- Page 6: `renders/page-6.png`

## Do not do these
- Do not claim pass/fail from text extraction, OCR, preflight, or LaTeX logs alone.
- Do not invent page-specific findings without inspecting the corresponding render.
- Do not suggest margin/font/template changes unless allowed by the target venue or explicitly requested.
- Do not use vague recommendations. Each issue needs a concrete LaTeX or design fix.
