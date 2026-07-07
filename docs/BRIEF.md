目的: ICASSP原稿最終化＋公開ベンチの監査可能化（LRS3 index必須・生成物非同梱）
現況: LRS3 subset生成はindex必須/fail-fast化。公開JSONはuid/source/text必須、nbest/再ランクはuid透過。出力物はgit非同梱。
次: KenLM学習コーパス（Enron 500文/6489 tokens; phonemizer 3.2.1; no LRS3 leak）をDECISIONSに固定し、README/論文/ledgerへ同一文言で反映。refs整形→最終ビルド確認
入口: tools/make_public_subset.py, src/test_evaluation.py, tools/merge_nbest.py, src/test_improved_reranking.py
最新実験: EXP-20250918-tex-table-fit
