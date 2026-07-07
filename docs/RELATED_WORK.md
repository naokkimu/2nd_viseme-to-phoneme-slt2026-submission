## 関連研究サマリ（サーベイ反映）

- Shallow fusion / Rescoring
  - afouras_deepavsr2018a, ma_conformer_avsr2021a, shi_avhubert2022a, pytorch_torchaudio_ctc2022a, icefall_shallowfusion2023a
  - CTC/Seq2Seqデコーダにn-gram/Neural LMを浅層融合。LMスケールは小さめ（~0.3前後の報告）。
  - 我々: CTCビーム＋KenLM（5-gram）を採用。len≤12でRRFと併用。

- WFST デコーディング
  - shillingford_lsvsr2018a（RNN-T/phoneme）: L(CMUdict)+G(Word n-gram) の合成で大規模VSR。
  - 我々: 最小構成のWFSTを付録比較として用意（scripts/tools）。

- システム結合法（ROVER/MBR）
  - fiscus_rover1997a, goel_mbr2000a
  - 歴史的にWERを相対で~数%〜20%削減の報告。現行ベンチでも強力な単純基線。
  - 我々: Weighted sum / Borda / MBR / ROVER を実装し主結果に併記。

- AV/VSRアーキテクチャ
  - av-hubert（shi_avhubert2022a）: 自己教師事前学習＋CTCでV-onlyを強化。
  - conformer-avsr（ma_conformer_avsr2021a, burchi_avec2023a）: Conformer系、Hybrid CTC/Attention。
  - lipnet（assael_lipnet2016a）, wlas（chung_wlas2017a）: 古典的ベースライン。

- 本研究の位置づけ
  - 公開ベンチ（LRS3≤4s, n=500）で、CTCビームのn-bestに対する軽量再ランク（RRF+KenLM）を主張核に据え、
    伝統的結合法（ROVER/MBR）と浅層融合を比較。WFSTは参考構成。
  - コストはLLMトークン数で報告（通貨換算は変動のため省略）。


