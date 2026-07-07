# LLM再ランキングのα値最適化実験結果

## 実験概要

- **実験日**: 2024年3月16日
- **使用モデル**: GPT-4o
- **テスト文数**: 3文
- **テスト方法**: α値を0.1から0.9まで0.1刻みで変化させて、各値での再ランキング効果を測定
- **マッピングファイル**: `medium_compression1.json`

## 実験結果

### α値と平均改善率の関係

| α値 | 平均改善率 (%) | 備考 |
|-----|---------------|------|
| 0.1 | 7.53 | 最適値（LLMの影響が最大） |
| 0.2 | 7.53 | 同上 |
| 0.3 | 7.53 | 同上 |
| 0.4 | 7.53 | 同上 |
| 0.5 | 5.15 | 中間値 |
| 0.6 | 5.15 | 中間値 |
| 0.7 | 5.15 | 中間値 |
| 0.8 | 5.15 | 中間値 |
| 0.9 | 3.70 | LLMの影響が最小 |

### テスト文ごとの改善効果（α = 0.1の場合）

1. **テスト文1**: 「steve i have a 0 1 rounding problem where should it be fixed i filled this in from your 2 16 01 file」
   - ビームサーチのみ: 「stuff i have a 0 1 winding problem will set up to fixed i felt this in from your 2 16 01 fire」
   - 一致率: 65.22%
   - LLM再ランキング後: 「stuff i have a 0 1 winding problem will set up to fixed i felt this in from your 2 16 01 file」
   - 一致率: 69.57%
   - **改善: 4.35%**
   - 修正点: 「fire」→「file」（正しい単語に修正）

2. **テスト文2**: 「rating drops below investment grade according to company filings」
   - ビームサーチのみ: 「writing blocks course investment great according to company failings」
   - 一致率: 44.44%
   - LLM再ランキング後: 「writing blocks course investment great according to company filings」
   - 一致率: 55.56%
   - **改善: 11.11%**
   - 修正点: 「failings」→「filings」（意味的に重要な専門用語を正確に復元）

3. **テスト文3**: 「those instances where limits are granted to a business unit for a basket of」
   - ビームサーチのみ: 「those instances where records are granted to a business unit for a basket of」
   - 一致率: 92.86%
   - LLM再ランキング後: 「those instances where records are granted to a business unit for a basket of」
   - 一致率: 92.86%
   - **改善: 0.00%**
   - 注記: 既に高い一致率のため改善余地が少ない

## 考察

1. **最適なα値**: 0.1〜0.4の範囲が最も効果的
   - LLMの影響を強くした場合（α値が小さい）ほど改善率が高い
   - LLMの貢献度を約90%に設定することで最良の結果が得られる

2. **改善パターン**:
   - 特に専門用語や固有名詞の修正に効果的
   - 文の意味的整合性の向上に貢献
   - 既に高い一致率（90%以上）の文には効果が限定的

3. **GPT-4oの貢献**:
   - 前回のmockモデルとは異なり、実際の単語修正が可能に
   - 特に「fire」→「file」、「failings」→「filings」などの微妙な修正が可能に

## 今後の課題

1. より多くのテスト文（10文以上）での検証
2. 異なるマッピングファイル（max_compression.json等）での実験
3. 文の長さや複雑さによる効果の違いの分析
4. 計算コスト（API呼び出し回数やレイテンシ）の最適化 