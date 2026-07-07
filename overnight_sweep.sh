#!/usr/bin/env bash
set -euo pipefail

# =============================
# Overnight sweep (KenLM + RRF)
# =============================

# Paths (defaults aligned to this repo)
TEST=${TEST:-src/enron_models/enron_test_sentences.json}
MAP=${MAP:-src/mappings/medium_compression1.json}
NBEST_DIR=${NBEST_DIR:-experiments/nbest_full}
MERGED=${MERGED:-$NBEST_DIR/merged_full.json}
MODEL_DIR=${MODEL_DIR:-models}
EXP_DIR=${EXP_DIR:-src/experiments/reranking_tests}
LOG_DIR=${LOG_DIR:-logs}
REPORT_DIR=${REPORT_DIR:-reports}
JOBS=${JOBS:-4}

# QUICK=1 limits the sweep for smoke test
QUICK=${QUICK:-0}

mkdir -p "$NBEST_DIR" "$MODEL_DIR" "$EXP_DIR" "$LOG_DIR" "$REPORT_DIR"

cmd_exists() { command -v "$1" >/dev/null 2>&1; }

# =============
# 0) KenLM LMs
# =============
# Ensure train.txt exists (fallback: extract from enron test)
if [ ! -f data/train.txt ]; then
  mkdir -p data
  if [ -f src/enron_models/enron_test_sentences.json ]; then
    python - <<'PY'
import json,sys
with open('src/enron_models/enron_test_sentences.json') as f:
    d=json.load(f)
with open('data/train.txt','w') as w:
    for c in d.get('test_cases',[]):
        s=c.get('target_sentence','')
        if s: w.write(s+'\n')
print('Wrote data/train.txt')
PY
  else
    echo "[WARN] data/train.txt not found and enron_test_sentences.json missing; KenLM build may fail" >&2
  fi
fi

# Build phoneme corpora and KenLM binaries if missing
if [ ! -f "$MODEL_DIR/phn5.klm" ] || [ ! -f "$MODEL_DIR/phn6p.klm" ] || [ ! -f "$MODEL_DIR/phn7p.klm" ]; then
  if ! cmd_exists phonemizer; then
    echo "[WARN] phonemizer not found; attempting to pip install phonemizer==3.2.1" >&2
    python -m pip install --quiet phonemizer==3.2.1 || true
  fi
  if [ ! -f data/train.phn ] && cmd_exists phonemizer; then
    phonemizer -l en -p ' ' -s '\n' < data/train.txt > data/train.phn || true
  fi
  if ! cmd_exists lmplz || ! cmd_exists build_binary; then
    echo "[WARN] lmplz/build_binary not found; using external/kenlm build if present" >&2
    if [ -x external/kenlm/build/bin/lmplz ] && [ -x external/kenlm/build/bin/build_binary ]; then
      export PATH="$(pwd)/external/kenlm/build/bin:$PATH"
    fi
  fi
  if cmd_exists lmplz && [ -f data/train.phn ]; then
    [ -f "$MODEL_DIR/phn5.klm" ] || (
      lmplz -o 5 --discount_fallback -S 50% < data/train.phn > "$MODEL_DIR/phn5.arpa" && \
      build_binary "$MODEL_DIR/phn5.arpa" "$MODEL_DIR/phn5.klm" || true
    )
    [ -f "$MODEL_DIR/phn6p.klm" ] || (
      lmplz -o 6 --discount_fallback -S 50% --prune 0 0 1 1 2 < data/train.phn > "$MODEL_DIR/phn6p.arpa" && \
      build_binary "$MODEL_DIR/phn6p.arpa" "$MODEL_DIR/phn6p.klm" || true
    )
    [ -f "$MODEL_DIR/phn7p.klm" ] || (
      lmplz -o 7 --discount_fallback -S 50% --prune 0 0 1 1 2 3 < data/train.phn > "$MODEL_DIR/phn7p.arpa" && \
      build_binary "$MODEL_DIR/phn7p.arpa" "$MODEL_DIR/phn7p.klm" || true
    )
  fi
fi

# ============================================
# 1) Generate n-best (len-pen -0.4/-0.2/0.0/0.3/0.6)
# ============================================
need_nbest=0
for p in -0.4 -0.2 0.0 0.3 0.6; do
  tag=${p//./}
  [ -f "$NBEST_DIR/nbest_${tag}.json" ] || need_nbest=1
done

run_nbest_one() {
  local PEN=$1; local TAG=${PEN//./}
  echo "[INFO] nbest len-pen=${PEN} → $NBEST_DIR/nbest_${TAG}.json"
  python src/test_evaluation.py \
    --mapping-file "$MAP" \
    --beam-width 30 \
    --len-pen "$PEN" \
    --test-file "$TEST" \
    --dump_nbest "$NBEST_DIR/nbest_${TAG}.json" \
    > "$LOG_DIR/nbest_${TAG}.log" 2>&1
}

if [ $need_nbest -eq 1 ]; then
  if cmd_exists parallel; then
    parallel -j "$JOBS" --halt soon,fail=1 run_nbest_one ::: -0.4 -0.2 0.0 0.3 0.6
  else
    run_nbest_one -0.4 & run_nbest_one -0.2 & run_nbest_one 0.0 & run_nbest_one 0.3 & run_nbest_one 0.6 & wait
  fi
else
  echo "[INFO] nbest files exist; skipping generation"
fi

# ===================
# 2) Merge n-best
# ===================
if [ ! -f "$MERGED" ]; then
  echo "[INFO] Merging n-best → $MERGED"
  python tools/merge_nbest.py "$NBEST_DIR"/nbest_*.json -o "$MERGED"
else
  echo "[INFO] Using existing merged n-best: $MERGED"
fi

# ==========================================
# 3) Rerank sweep (RRF + KenLM weighted)
# ==========================================
if [ "$QUICK" = "1" ]; then
  TOPKS=(30)
  LAMBDAS=(0.5)
  MAXLENS=(12)
  LMVERS=(phn5)
  RRFKS=(60)
else
  TOPKS=(30 40 50 60)
  LAMBDAS=(0.25 0.5 0.75 1 1.5 2 3 4)
  MAXLENS=(12 10)
  LMVERS=(phn5 phn6p phn7p)
  RRFKS=(60 90)
fi

run_rerank_one() {
  local K=$1 L=$2 ML=$3 LMVER=$4 RRFK=$5
  local TAG="top${K}_lam${L}_lenle${ML}_rrfk${RRFK}_${LMVER}"
  echo "[INFO] Rerank $TAG"
  python src/test_improved_reranking.py \
    --mapping_file "$MAP" \
    --alpha 0.1 \
    --topk "$K" \
    --nbest_file "$MERGED" \
    --min_len 0 --max_len "$ML" \
    --rrf \
    --rrf_k "$RRFK" \
    --kenlm_model "$MODEL_DIR/${LMVER}.klm" \
    --kenlm_lambda "$L" \
    --kenlm_lang en \
    ${QUICK:+--num_sentences 5} \
    > "$LOG_DIR/rerank_${TAG}.log" 2>&1 || true

  # Copy the produced JSON to a unique, tagged filename if source exists
  local SRC_JSON="$EXP_DIR/reranking_test_medium_compression1.json"
  local DST_JSON="$EXP_DIR/rerank_${TAG}.json"
  if [ -f "$SRC_JSON" ]; then
    cp -f "$SRC_JSON" "$DST_JSON"
  else
    # Try to grep path from log tail
    local SAVED=$(grep -E "結果を保存しました:|saved to" -i "$LOG_DIR/rerank_${TAG}.log" | tail -1 | sed -E 's/.*[=:]\s*([^ ]+)$/\1/')
    if [ -n "$SAVED" ] && [ -f "$SAVED" ]; then cp -f "$SAVED" "$DST_JSON"; fi
  fi
}
export -f run_rerank_one

if cmd_exists parallel; then
  parallel -j "$JOBS" --halt now,fail=1 run_rerank_one {1} {2} {3} {4} {5} ::: "${TOPKS[@]}" ::: "${LAMBDAS[@]}" ::: "${MAXLENS[@]}" ::: "${LMVERS[@]}" ::: "${RRFKS[@]}"
else
  for K in "${TOPKS[@]}"; do
    for L in "${LAMBDAS[@]}"; do
      for ML in "${MAXLENS[@]}"; do
        for LMVER in "${LMVERS[@]}"; do
          for RRFK in "${RRFKS[@]}"; do
            run_rerank_one "$K" "$L" "$ML" "$LMVER" "$RRFK"
          done
        done
      done
    done
  done
fi

# ==================
# 4) Summarization
# ==================
python tools/summarize_overnight.py \
  --exp_dir "$EXP_DIR" \
  --baseline_json "$EXP_DIR/reranking_test_medium_compression1.json" \
  --out_csv "$REPORT_DIR/overnight_summary.csv" \
  --out_best "$REPORT_DIR/best_config.json" \
  --out_plots "$REPORT_DIR" || true

echo "[DONE] Reports → $REPORT_DIR/overnight_summary.csv, $REPORT_DIR/best_config.json"


