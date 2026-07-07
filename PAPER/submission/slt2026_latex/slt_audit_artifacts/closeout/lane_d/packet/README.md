# Visual review packet for main.pdf

- Rendered pages: 6
- Render dimensions observed: 1700x2200px

## Start here
- Contact sheet: `contact_sheets/contact_sheet_01_p1-6.png`
- Full-page PNGs: `renders/`
- Page checklist: `page_index.md`
- Agent instructions: `agent_instructions.md`
- Fillable report template: `audit_report_template.md`
- Optional JSON findings template: `audit_findings_template.json`
- PDF preflight: `preflight.json` plus stderr log if any
- PDF structure: `inspect.json` plus stderr log if any
- LaTeX log findings: `latex_log_findings.txt`

## Recommended inspection order
1. Open every contact sheet to find macro-layout problems: density, whitespace, float placement, page balance, and repeated visual inconsistencies.
2. Open full-page PNGs for every page that contains a figure/table/equation-heavy area or any visible defect on the contact sheet.
3. For final/camera-ready review, inspect every full-page PNG at 100% zoom before declaring pass.
4. Convert observations into page-specific findings with severity and concrete LaTeX/design fixes.

## Common high-signal defects
- Unbalanced columns, accidental white holes, widows/orphans, and awkward final-page fill.
- Overfull lines, URL/reference overflow, clipped math, and cramped equations.
- Low-resolution figures, tiny labels, inconsistent plot font sizes, and legends that dominate data.
- Tables that are too small, over-ruled, horizontally squeezed, or misaligned.
- Captions too far from floats, caption text too dense, or inconsistent caption spacing.
