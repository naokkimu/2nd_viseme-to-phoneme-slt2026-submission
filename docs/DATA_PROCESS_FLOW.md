## データ処理フローと出力物の所在

本プロジェクトにおける公開ベンチ実験（LRS3≤4s, n=500）までの処理フローと、各ステップの入出力を明示する。

### 0) 主要入出力ディレクトリ
- 入力
  - `data/`:
    - `lrs3_index.json`（同梱しない。手元のLRS3インデックスを配置）  
    - `public_lrs3_500.json` … 生成物（uid/source/text必須, **git非同梱**）
    - `public_lrs3_5.json` … スモーク（5件, git非同梱）
- 中間
  - `experiments/nbest_pub/` … n-best群と結合物（git非同梱）
  - `src/experiments/reranking_tests/` … RRF+KenLM結果JSON（既定出力, git非同梱）
- 出力（最終）
  - `runs_pub/` … ベースライン, RRF+KenLM（git非同梱）
  - `reports_pub/` … 統計, 速度, コスト（git非同梱）

### 1) 公開サブセット抽出
- 実行: `tools/make_public_subset.py`  
  - **LRS3 index必須**。存在しなければ即エラー（fallback廃止）。
  - 期待形式: list of `{uid,text,duration[,start_sec,end_sec,split]}`
- 出力: `data/public_lrs3_500.json`（n=500, dur≤4.0s, seed固定, 各行に uid/source/text, source=LRS3）  
  - 生成物はgit非同梱。manifestとして uidハッシュ/seed/max_dur をログ出力。

### 2) n-best 生成（CTCビーム）
- 実行: `src/test_evaluation.py`
- 入力: `data/public_lrs3_500.json`, マッピング `src/mappings/medium_compression1.json`
- 出力:
  - `experiments/nbest_pub/nbest_-0.2.json`
  - `experiments/nbest_pub/nbest_0.0.json`
  - `experiments/nbest_pub/nbest_0.3.json`
  - 付随: 詳細ログ `experiments/medium_compression1/beam30_YYYYmmdd_HHMMSS/results.json`

### 3) n-best 結合
- 実行: `tools/merge_nbest.py`
- 入力: 上記3本の n-best JSON
- 出力: `experiments/nbest_pub/merged_pub.json`（重複整合後, 498件）

### 4) 強基線（RRF, KenLM, LLM）
- 実行: `src/test_improved_reranking.py`
- 入力: `experiments/nbest_pub/merged_pub.json`, `models/phoneme-5gram.klm`
- 主要引数: `--rrf --topk 30 --min_len 0 --max_len 12 --rrf_k 60 --kenlm_lambda 1.0`
- 出力（既定）: `src/experiments/reranking_tests/reranking_test_medium_compression1.json`
  - ビーム/再ランクのbest, 改善率配列, `avg_improvement`
  - 必要に応じ `tools/extract_system_from_rrf.py` で `runs_pub/rrf_kenlm.json` へ抽出

補助:
- 浅層LM融合（CTC内・簡易）: `tools/run_shallow_fusion.py` → `runs_pub/shallow.json`
- 既存ベースライン: `tools/run_baselines.py` → `runs_pub/baselines.json`
- WFST（任意）: `tools/wfst_build.sh`, `tools/wfst_decode.sh` → `runs_pub/wfst.json`
- 小Neural-LM（任意）: `tools/train_small_lm.py`, `tools/score_small_lm.py` → `runs_pub/neurlm_scores.json`

### 5) 統計（有意性・信頼区間）
- 95% CI: `tools/ci_bootstrap.py` → `reports_pub/ci.json`
- McNemar: `tools/mcnemar.py` → `reports_pub/mcnemar.json`
- 句単位WER差: `tools/wer_paired.py` → `reports_pub/wer_stats.json`

### 6) 速度・コスト
- 速度/内訳: `tools/profile.py` → `reports_pub/latency.json`
- コスト: `tools/cost_from_logs.py --logs logs/*.log` → `reports_pub/cost.json`

### 7) ログ/メタデータ（SoT）
- ブリーフ: `docs/BRIEF.md`
- 決定ログ: `docs/DECISIONS.md`
- 実験台帳: `experiments/ledger.jsonl`

### 参照コマンド（代表）
```bash
# 抽出
python tools/make_public_subset.py --corpus LRS3 --max_dur 4.0 --n 500 --seed 42 \
  --out data/public_lrs3_500.json

# n-best 生成（α∈{-0.2,0.0,0.3}）
python src/test_evaluation.py --mapping-file src/mappings/medium_compression1.json \
  --beam-width 30 --len-pen -0.2 --test-file data/public_lrs3_500.json \
  --dump_nbest experiments/nbest_pub/nbest_-0.2.json

# 結合
python tools/merge_nbest.py experiments/nbest_pub/*.json -o experiments/nbest_pub/merged_pub.json

# RRF+KenLM（len≤12）
OPENAI_TIMEOUT=60 python src/test_improved_reranking.py --num_sentences 0 \
  --mapping_file src/mappings/medium_compression1.json --alpha 0.1 \
  --test_sentences_file data/public_lrs3_500.json --no_cache --topk 30 --rrf \
  --nbest_file experiments/nbest_pub/merged_pub.json --min_len 0 --max_len 12 \
  --kenlm_model models/phoneme-5gram.klm --kenlm_lambda 1.0 --rrf_k 60

# 統計
python tools/ci_bootstrap.py --json runs_pub/rrf_kenlm.json --metric seqacc --n 1000 \
  --out reports_pub/ci.json
```


