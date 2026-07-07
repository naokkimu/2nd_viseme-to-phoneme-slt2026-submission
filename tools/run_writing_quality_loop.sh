#!/usr/bin/env bash
# Orchestrate composite-writing-reviewer + anti-gpt-linter + editor subagent loop.
# Artifacts live under $HOME/viseme_writing_loop/slt2026 (repo volume may be full).
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
MS_DIR="$ROOT/PAPER/submission/slt2026_latex"
export KIMURA_STYLE_TOOL_ROOT="${KIMURA_STYLE_TOOL_ROOT:-/Users/naokkimu/Desktop/SLT_submission/extras/kimuras_word_distribution}"
ART_ROOT="${VISeme_WRITING_ART_ROOT:-$HOME/viseme_writing_loop/slt2026}"
ITER="${1:-001}"
ITER_DIR="$ART_ROOT/iter_${ITER}"
mkdir -p "$ITER_DIR/raw/reviews" "$ITER_DIR/raw/prompts" "$ITER_DIR/aggregated"

echo "[1/4] Extract LaTeX prose..."
EXTRACT="$ITER_DIR/extracted.txt"
"$KIMURA_STYLE_TOOL_ROOT/.venv/bin/python" "$KIMURA_STYLE_TOOL_ROOT/latex_to_text.py" "$MS_DIR" "$EXTRACT"

echo "[2/4] anti-gpt-linter..."
LINTER="${CODEX_HOME:-$HOME/.codex}/skills/anti-gpt-linter/scripts/anti_gpt_lint.py"
"$KIMURA_STYLE_TOOL_ROOT/.venv/bin/python" "$LINTER" "$EXTRACT" --tool-root "$KIMURA_STYLE_TOOL_ROOT" \
  --out-md "$ITER_DIR/anti_gpt_report.md" \
  --out-json "$ITER_DIR/anti_gpt_report.json" || true

echo "[3/4] Kimura score..."
"$KIMURA_STYLE_TOOL_ROOT/.venv/bin/python" "$KIMURA_STYLE_TOOL_ROOT/kimura_english_styler.py" "$EXTRACT" --json \
  > "$ITER_DIR/kimura.json"

echo "[4/4] Artifact paths:"
echo "  ITER_DIR=$ITER_DIR"
echo "  EXTRACT=$EXTRACT"
python3 - <<PY
import json
from pathlib import Path
k = json.loads(Path("$ITER_DIR/kimura.json").read_text())
d = k.get("diagnosis", {})
print(f"  Kimura score={d.get('score')} grade={d.get('grade')}")
ag = json.loads(Path("$ITER_DIR/anti_gpt_report.json").read_text())
high = sum(r.get("count", 0) for r in ag.get("rules", {}).get("high", []))
print(f"  anti-gpt HIGH hits={high}")
PY
