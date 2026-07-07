2025-09-18  冗長節を削減し再構成方針を適用  Related/Seq2Seq/実装細目を圧縮
2025-09-18  AbstractのSeqAcc定義を本文(式)に統一  体裁整合
2025-09-18  Public benchmarksのTable(スケルトン)を削除  カメラレディ文言排除
2025-09-18  内部パス/運用記述を付録相当へ縮約  本文は方法/結果に集中
2025-09-18  KenLM表記を統一(“KenLM5”→“KenLM”)  5-gramは本文で明記
2025-09-18  medium_compression1の脚注を追加  記述の自足性向上
2025-09-18  公開500 n-best結合完了  498/500揃い（2件は重複/欠落で整合）
2025-09-18  Proxy接続確認・タイムアウト  LY社内Proxy接続OK。OpenAI timeout=60sに設定
2025-09-18  レイテンシ集計方針  refs×n-bestは`original`一致の共通集合(N=498)で算出
2025-09-18  コスト集計方針  LLM usage(prompt/completion/total)をログ出力→logs/*.logから集計
2025-09-18  ログ監査所見  ビーム=安定。RRF+KenLM=Proxy 200 OK多数/稀にtimeout→自動再試行で回復、全件完走
2025-09-16  ソース・オブ・トゥルース初期化  既存の結果群から初期要約と台帳を起票
2025-09-16  主指標=avg_match_ratio  圧縮比較サマリに基づく暫定設定
2025-09-16  最新ベースライン=medium_compression1+LLM(alpha=0.2)  avg≈74.14%
2025-09-16  圧縮率定義=(1 - マップ後カテゴリ数/原始音素数)×100  例: 44→9で79.55%
2025-09-16  圧縮スペクトラム確認  minimal=75.00%, medium1=79.55%, best=81.82%, medium2=84.09%, max=88.64%
2025-09-16  論文ドラフト着手  PAPER/DRAFT.md に2ページ草稿を作成

2025-09-17  ベンチ実行対象スクリプト確定  READMEの実行節に基づき4本を正式採用
2025-09-17  OpenAI Proxy必須  OPENAI_API_KEYとOPENAI_BASE_URLを.envで設定
2025-09-17  Proxyスモーク成功  gpt-4oでチャット応答を取得し接続確認
2025-09-17  評価スクリプトの引数差異  test_evaluation.py は --verbose 非対応
2025-09-17  圧縮スモーク方針  quick_testでLLM無/有を確認後、全マップで短尺(20件)
2025-09-17  ベストマップ採用  20件短尺で medium_compression1 が最高(≈69.85%)
2025-09-17  LLM再ランク短尺  alpha=0.5, mapping=medium_compression1  平均改善≈2.75%
2025-09-17  α最適化(短尺20件)  最適α=0.1  平均改善≈3.70%
2025-09-17  調査:候補多様化不足の主因  1) 発音variant未活用(phonemes_list[0]固定) 2) Viseme完全一致のみで近傍探索なし 3) 各語候補=頻度順→ビーム収束 4) ビーム毎語で上位Nのみ保持→多様性喪失 5) LLM再ランクは上位5件のみ 6) スコア結合でスケール不整合(ngram≪0, llm∈[0,1])→LLM影響弱
2025-09-17  改善方針  A) 発音全variant展開+語候補TopK多め B) 近傍許容(部分一致/編集距離/n-best合流) C) 3本デコード(長さ/正則化係数変更)の候補結合 D) LLM再ランク対象をTop5→Top20 E) スコア標準化(ngramをz正規化or min-max)、もしくは順位融合(RRF) F) 指標をWERに統一
2025-09-17  実装: 発音variant全展開/Viseme編集距離≤1(オプション)/RRF+TopK  低リスク改修を投入
2025-09-17  フル再ランク完了  RRF+Top20+α=0.1で500件実行。Beam 69.63%→LLM 71.96%（+2.32%改善）
2025-09-17  フル再ランク結果  改善/不変/悪化=140/323/37, 平均+2.32pt (69.63→71.96)
2025-09-17  次アクション承認  長さゲート(len≤12)+Top30+3本デコード結合+KenLM(任意) を実施

2025-09-17  KenLM 5-gram 併用決定  RRFにLM順位をWeighted-RRF(λ)で追加しゲート達成を目指す


2025-09-17  λ×TopK(30/40)グリッド実行  KenLM加重RRFのλ最適化・TopK比較
2025-09-17  KenLM統合で+2.49pt。λ=0.5スモーク+5.56pt。K=30グリッド進行中
2025-09-17  Overnightスイープ開始  K∈{30,40} λ最適化 len≤{10,12} RRFk∈{60,90} LM∈{5g,6g}
2025-09-18  追加実験プラン策定  消融/強化/エラー解析の3系統
2025-09-18  公開ベンチ採用  LRS3≤4sの500発話を主評価セットに固定
2025-09-18  n-best生成方針  beam=30, len_pen∈{-0.2,0.0,0.3}を結合してRRF系へ供給
2025-09-18  主基線  RRF+KenLM(5-gram, Kneser–Ney, prune 0 0 1 1 2) を主張核
2025-09-18  パイプライン煙突OK  5件でn-best結合→RRF+KenLM(avg_impr≈+5.56%)を確認
2025-09-18  ドキュメント自動生成を導入  MkDocs+mkdocstrings+pydeps+PlantUMLを採用
2025-09-18  コスト指標の定義  通貨換算は可変のため、当面はトークン数(prompt/completion/total)のみ報告
2025-09-18  関連研究反映  サーベイ（survey_refs.csv/bib）を RELATED_WORK に統合し、比較軸を固定
2025-09-18  公開500結果フリーズ  主表=公開LRS3≤4s(500)。Beam WER=30.88, Oracle=20.78, SeqAcc=68.73→71.38(Δ=+2.65pt, 95%CI=[1.99,3.38], Degrade=5.0%, Changed=28.6%), McNemar p=5.25e-06。レイテンシ=交差集合N=498。コスト=トークン数のみ
2025-09-18  Method章を最終仕様に更新  候補多様化(α∈{-0.2,0.0,0.3})+LLM正規化(logit→z)+KenLM(5-gram)+RRF(k=60, λ=1.0)+長さゲート(≤12) を明記
2025-09-18  Experimental Setup/Resultsを全面増補  データ作成(500/5 smoke), アーティファクト経路, 統計手順(bootstrap/sign/McNemar), RRF+KenLM設定, 考察/感度分析を確定
2025-09-18  Public BenchmarksをResults配下に統合  外部比較の主表として位置付け（Skeleton→最終にCIs付与）
2025-09-18  Analysis/Limitationsを書き換え  結果の解釈/利点・リスク/感度/外部妥当性/運用/制約を整理
2025-09-18  Intro+Relatedを統合  背景章を単一セクションに再編し手法と整合
2025-09-18  Introを~1000語に圧縮  冗長節(古典/LLM生成/MBR/表)を要約して一本化
2025-09-18  LaTeXビルド修復  paper.tex先頭の非LaTeX行/コードフェンス削除、refs_clean.bibへ切替
2025-09-18  主表の列幅対策  table環境にresizebox+footnotesize+tabcolsep=4ptで紙面内に収める
2025-09-18  公開ベンチ生成ポリシー  LRS3 index必須・fallback廃止。生成物はuid/source/text必須・git非同梱。下流はuid欠落でfail-fast
2025-12-19  KenLM学習コーパス（唯一の真実）  Corpus=Enron Email Corpus sentences（`src/enron_models/enron_test_sentences.json` → `data/train.txt`, n_sent=500, n_word_tokens=6489）, split=train-only(Enron); preprocessing=as-is lines（no extra normalization; URLs/emails/numbers kept; whitespace tokenization）; G2P=`phonemizer` 3.2.1 (en, espeak backend) → ARPAbet tokens (`data/train.phn`, n_phoneme_tokens=29484); independence=LRS3 eval transcripts are never used for LM training; ARPA=`models/phoneme-5gram.arpa` sha256=186c59f6535bb330ef08f85f950a708e2985b9dcc030b5c5b9e7a5bc21c17b14, KLM=`models/phoneme-5gram.klm` sha256=668efeb0dbaace579d361dc6fc73cca109f24db2bdd18ac983c22de161f3c9d7
2025-12-22  Table Z knobs (K/gate)  Fixed pool: merged n-best=`experiments/nbest_pub/merged_mc1_pub500.json` (sha256=921b030192188e4f96de1d7669c4047fa5d5304bda19cecc2e3e0c1972e7655a) from medium_compression1 with len_pen∈{-0.2,0.0,0.3}; dataset=`data/public_lrs3_500.json` intersection n=498. Sweep: Top-K∈{10,20,30}, gate_max_len∈{8,10,12} plus gate=off (`--disable_gate`), modes∈{llm_only,rrf,rrf_kenlm}. Report: SeqAcc/Δ/95%CI/Degrade/Changed + LLM calls.\n+2025-12-22  LLM calls definition  LLM calls [n] in tables is `meta.llm_apply_n` from `src/test_improved_reranking.py` (utterances where an LLM-dependent step is attempted; may be served from cache).\n+2025-12-22  KenLM λ sweep (audit knob)  Sensitivity for rrf_kenlm: λ∈{0,0.1,1.0}, K=30 fixed, gate∈{12,off}. Same pool, same n=498.
