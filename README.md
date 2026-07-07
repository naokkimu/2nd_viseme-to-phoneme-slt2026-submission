# Viseme-to-Phoneme Converter with Beam Search and LLM Reranking

ビームサーチと大規模言語モデル（LLM）を組み合わせた最先端の視素（Viseme）から音素（Phoneme）への変換システム。

## 研究目的

本研究は以下の目標に焦点を当てています：

1. トークン数と精度のトレードオフ関係の解明
   - 視素グループ数と認識精度の関係性分析
   - 最適なグループ化戦略の探索
   - 圧縮率と情報損失の定量的評価

2. 効率的な音素グルーピング手法の探索
   - 混同行列に基づく動的グルーピング
   - 音響的・調音的特徴を考慮したグループ化
   - 言語モデルとの統合による最適化

3. トレードオフを超えるための新しいアプローチの開発
   - ビームサーチと言語モデルの統合
   - 文脈情報の活用による曖昧性の解消
   - 適応的なグループ化手法の提案

4. **統計モデルとLLMの最適な統合**
   - N-gramモデルとLLMの重み付け最適化（α値の探索）
   - ドメイン別最適化パラメータの特定
   - プロンプトエンジニアリングによる性能向上

## 実験手法

### 1. ビームサーチの実装

ビームサーチアルゴリズムは以下の特徴を持つ：

1. スコアリング関数
   - 単語頻度スコア（重み: 0.7）
   - bi-gramスコア（重み: 0.3）
   - 正規化された対数確率の使用

2. 候補生成プロセス
   - 視素列からの音素候補の生成
   - 言語モデルによる候補のフィルタリング
   - N-bestリストの管理

3. 最適化手法
   - 動的なビーム幅の調整
   - スコアの正規化
   - 早期枝刈りの実装

### 2. マッピング最適化プロセス

以下の手順で音素グループの最適化を実施：

1. 初期マッピング
   - 子音：5グループ
   - 母音：3グループ
   - 音響的・調音的特徴に基づく初期グループ化

2. 反復的最適化
   - グループ数を維持しながらメンバーの再配置
   - 混同行列に基づくグループの再構成
   - PER閾値（0.1）を用いた品質管理

3. グループ削減プロセス
   - 段階的なグループ数の削減
   - 各段階での最適化の実行
   - 性能閾値に基づく停止条件

## 実験結果

### 1. ビーム幅と精度の関係分析

| ビーム幅 | PER (%) | CER (%) | WER (%) | Oracle PER (%) | Oracle WER (%) | 備考 |
|---------|---------|---------|---------|----------------|----------------|------|
| 15      | 11.61   | 10.98   | 34.60   | 5.12          | 13.13         | 基準実験 |
| 30      | 9.08    | 9.90    | 26.19   | 1.43          | 3.33          | 最適値 |
| 200     | 8.76    | 7.45    | 28.90   | 1.31          | 3.13          | 計算コスト増 |

主な知見：
- ビーム幅30が精度とコストの最適なバランスを実現
- それ以上の増加は限界的な改善のみ
- Oracle性能との大きな差は改善の余地を示唆

### 2. マッピング最適化の結果

#### 2.1 初期マッピング（PER: 9.08%）

子音グループ（5）:
1. 唇歯/歯摩擦音 [F, V, TH, DH]
2. 歯茎/声門摩擦音 [S, Z, SH, ZH, HH]
3. 破擦音と鼻音 [CH, JH, N, NG]
4. 流音と半母音 [L, R, W, Y]
5. 破裂音 [B, D, G, K, M, P, T]

母音グループ（3）:
1. 低母音 [AE, AA]
2. 二重母音 [EY, AY, OY, AW, OW]
3. その他の母音 [AH, AO, EH, ER, IH, IY, UH, UW]

#### 2.2 最適化後の性能

- 最良PER: 4.57%（ビーム幅30）
- グループ構造を維持しながら54.6%の精度向上
- 混同の大幅な減少を確認

### 3. 音素混同分析

最頻出の混同パターン：
1. AY → AH: 8回
2. AY → D: 6回
3. AY → R: 5回
4. AY → T: 4回

主な知見：
- 二重母音の認識に課題
- 子音と母音の混同が予想以上に発生
- 文脈依存の混同パターンを確認

### 4. LLM再ランキングの改良

#### 4.1 プロンプトエンジニアリングによる改善

LLM（大規模言語モデル）を使用した再ランキングでは、プロンプトの設計が性能に大きく影響します。以下のプロンプト改良を実施し、再ランキング性能を向上させました：

##### 改良前プロンプト：
```
Task: Evaluate the contextual validity of the following sentence candidates.
Candidates:
[候補文リスト]

For each candidate, provide a score from 0 to 10 where:
- 0 indicates a completely incoherent or nonsensical sentence
- 10 indicates a perfectly natural and contextually valid sentence

Consider grammar, semantics, and real-world plausibility in your scoring.
```

##### 改良後プロンプト：
```
Task: You are a specialized sentence evaluator assessing candidates for phoneme-to-viseme compression systems. Your goal is to identify which sentences are most natural, coherent, and likely to have been spoken by a human.

Context: These sentences are outputs from a system that compresses speech phonemes into fewer viseme categories, then tries to reconstruct the original sentence. The reconstructed sentences often contain errors or awkward phrasings due to information loss during compression.

Candidates:
[候補文リスト]

For each candidate, provide a score from 0 to 10 where:
- 0: Completely unintelligible or nonsensical sentence
- 2: Severely broken grammar with multiple critical meaning errors
- 4: Understandable but with significant grammatical or semantic issues
- 6: Mostly coherent with minor grammatical or word choice errors
- 8: Natural-sounding with very minor errors
- 10: Perfectly natural, grammatically correct, and semantically plausible

Evaluation criteria (in order of importance):
1. Semantic coherence - Does the sentence convey a clear and plausible meaning?
2. Grammatical correctness - Is the sentence structurally sound?
3. Word choice appropriateness - Are the words used in natural contexts?
4. Real-world plausibility - Could this sentence occur in actual human speech?
5. Preservation of key information - Are important content words maintained?
```

#### 4.2 α値最適化実験

N-gramスコアとLLMスコアの最適な重み付けを決定するため、α値（N-gramの重み）を0.1から0.9まで0.1刻みで変化させる詳細な実験を行いました。

| α値 | N-gram重み | LLM重み | 平均改善率 | 備考 |
|-----|-----------|---------|----------|------|
| 0.1 | 10%       | 90%     | 7.53%    | 最高改善率 |
| 0.2 | 20%       | 80%     | 7.53%    | 最高改善率 |
| 0.3 | 30%       | 70%     | 7.53%    | 最高改善率 |
| 0.4 | 40%       | 60%     | 7.53%    | 最高改善率 |
| 0.5 | 50%       | 50%     | 5.15%    | 中程度改善 |
| 0.6 | 60%       | 40%     | 5.15%    | 中程度改善 |
| 0.7 | 70%       | 30%     | 5.15%    | 中程度改善 |
| 0.8 | 80%       | 20%     | 5.15%    | 中程度改善 |
| 0.9 | 90%       | 10%     | 3.70%    | 最低改善率 |

**主要な発見**:
- LLMに大きな重み（60%〜90%）を与えると最大の改善（7.53%）が得られる
- α値が0.5を超えると改善率が低下する傾向
- LLMの影響が非常に小さい場合でも（α=0.9）、改善効果（3.70%）は存在

#### 4.3 改良の効果と具体的事例

改良したプロンプトとα値最適化により、以下の改善が達成されました：

1. **専門用語の正確な処理**:
   - 元の文: "rating drops below investment grade according to company filings"
   - ビームサーチのみ: "writing blocks course investment great according to company **failings**"
   - LLM再ランキング後: "writing blocks course investment great according to company **filings**"
   - 一致率改善: 11.11%
   - 分析: 「filings」と「failings」は視覚的に区別できないが、LLMが文脈から正しい専門用語を選択

2. **文脈に基づく曖昧性解消**:
   - 元の文: "steve i have a 0 1 rounding problem where should it be fixed i filled this in from your 2 16 01 file"
   - ビームサーチのみ: "stuff i have a 0 1 winding problem will set up to fixed i felt this in from your 2 16 01 **fire**"
   - LLM再ランキング後: "stuff i have a 0 1 winding problem will set up to fixed i felt this in from your 2 16 01 **file**"
   - 分析: 技術的文脈において「file」は「fire」よりも適切であり、LLMがこの区別を行った

#### 4.4 効果が高い場面と限定的な場面

1. **効果が高かった事例**:
   - 専門用語を含む文（「filings」「file」など）
   - 文法的に曖昧な構造を持つ文
   - 文脈依存の強い単語を含む文
   - 意味的に正しいが視覚的に似た単語の区別（「meat」vs「meet」など）

2. **効果が限定的だった事例**:
   - URLや固有名詞が多い文
   - 既に高い一致率（85%以上）の文
   - 数字や特殊記号を多く含む文
   - 非常に短い文または非常に一般的な単語のみの文

## 考察

### 1. 技術的な知見

1. ビームサーチの効果
   - 適切なビーム幅の選択が重要
   - 言語モデルとの統合が効果的
   - 計算コストと精度のバランスが鍵

2. グループ化戦略
   - 音響的特徴に基づくグループ化が有効
   - 動的な再グループ化の重要性
   - 混同パターンの活用が効果的

3. システムの限界
   - 二重母音の認識精度
   - 文脈依存の曖昧性
   - 計算コストの制約

### 2. 今後の課題

1. モデルの改善
   - より高度な言語モデルの導入
   - 文脈情報の効果的な活用
   - 適応的なビーム幅の実装

2. グループ化の最適化
   - 動的なグループ構造の導入
   - 文脈依存のグループ化
   - 混同パターンの自動学習

3. 実用化に向けて
   - リアルタイム処理の実現
   - メモリ使用量の最適化
   - エラー回復メカニズムの実装

## システム要件と実装詳細

### 1. 環境設定

#### 1.1 必須環境
- Python 3.8以上
- NLTK 3.8.1以上
- NumPy 1.24.0以上
- OpenAI 1.3.0以上（LLM再ランキング機能用）
- scikit-learn（評価・分析用）
- pandas, seaborn, matplotlib（可視化用）
- dotenv（環境変数管理用）

#### 1.2 セットアップ手順

```bash
# 1. リポジトリのクローン
git clone <repository-url>
cd viseme-to-phoneme

# 2. 仮想環境の作成
python -m venv venv_new
source venv_new/bin/activate  # Windows: venv_new\Scripts\activate

# 3. 依存パッケージのインストール
pip install -r requirements.txt

# 4. 必要なNLTKデータのダウンロード
python -c "import nltk; nltk.download('cmudict'); nltk.download('brown')"

# 5. OpenAI APIキーの設定（LLM機能を使用する場合）
# .envファイルを作成または編集
echo "OPENAI_API_KEY=your_api_key_here" > .env
```

#### 1.3 ディレクトリ構造の準備

```bash
# 実験結果保存用ディレクトリの作成
mkdir -p src/experiments/compression_results
mkdir -p src/experiments/reranking_tests
mkdir -p src/experiments/alpha_optimization
```

### 2. システムアーキテクチャ

#### 2.1 コアコンポーネント

- **BeamSearchVisemeProcessor** (`beam_search_viseme.py`): 
  - 視素列生成と処理
  - ビームサーチによる候補探索
  - スコアリング機能（単語頻度、N-gram確率）

- **LLMReranker** (`llm_reranking.py`):
  - 候補文のLLM評価
  - OpenAI APIを使用したスコアリング
  - キャッシング機能

- **AlphaOptimizer** (`test_alpha_optimization.py`):
  - α値の最適化実験
  - 異なる重み設定でのパフォーマンス評価
  - 結果の可視化

- **CompressionExperimenter** (`run_compression_experiments.py`):
  - 圧縮実験の実行
  - 異なるマッピングでのテスト
  - 包括的な結果レポート

#### 2.2 補助モジュール

- **モックLLM** (`llm_reranking_mock.py`):
  - OpenAI APIを使わないテスト用モック
  - 開発・デバッグ時のコスト削減

- **環境テスト** (`test_env.py`):
  - 環境変数の確認
  - APIキーのバリデーション

- **評価とモニタリング**:
  - 実験結果の自動保存
  - JSON形式でのデータ記録
  - グラフ生成と可視化

#### 2.3 主要パラメータ解説

| パラメータ | 存在場所 | 説明 | 推奨値 | 影響 |
|-----------|---------|------|-------|------|
| beam_width | beam_search_viseme.py | ビーム探索の候補数 | 30 | 大きいほど精度向上だが計算コスト増加 |
| alpha | llm_reranking.py | N-gramとLLMの重み | 0.2 | 小さいほどLLMの影響が大きい |
| temperature | llm_reranking.py | LLM出力の多様性 | 0.0 | 低いほど結果が安定 |
| use_cache | llm_reranking.py | LLM結果をキャッシュ | True | True推奨（APIコスト削減） |
| mapping_file | 複数ファイル | 視素-音素マッピング | medium_compression1.json | 圧縮率と性能のバランス |
| quick_test | run_compression_experiments.py | 高速テストモード | False | 短いテスト用 |
| max_sentences | run_compression_experiments.py | 処理する最大文数 | 全文 | APIコスト管理用 |

### 3. 詳細な使用方法

#### 3.1 基本的な文章処理

最も単純な使用例は、テキストから視素への変換と再構築です：

```python
from beam_search_viseme import BeamSearchVisemeProcessor

# プロセッサーの初期化（マッピングファイルとビーム幅を指定）
processor = BeamSearchVisemeProcessor(
    beam_width=30,
    mapping_file="src/mappings/medium_compression1.json"
)

# 文章の処理
sentence = "hello world"
results = processor.process_sentence(sentence)

# 結果の表示
print(f"入力文: {sentence}")
print("\n上位5件の復元結果:")
for i, (result_sentence, score) in enumerate(results[:5]):
    print(f"候補{i+1}: {result_sentence} (スコア: {score:.4f})")
```

#### 3.2 LLM再ランキングのテスト

大規模言語モデル（LLM）を使用した再ランキングのテストを実行します：

```bash
# 基本的なLLM再ランキングテスト実行（デフォルトパラメータ使用）
python src/test_improved_reranking.py

# テスト文の数を指定
python src/test_improved_reranking.py --num_sentences 5

# αパラメータを変更してLLMの影響力を調整（小さい値ほどLLMの影響大）
python src/test_improved_reranking.py --alpha 0.2

# キャッシュを無効化して常に新しいLLM結果を取得
python src/test_improved_reranking.py --no_cache

# 特定のマッピングファイルを使用
python src/test_improved_reranking.py --mapping_file src/mappings/max_compression.json
```

実行結果は以下のようなレポートが表示され、詳細な結果はJSON形式で保存されます：
```
INFO:__main__:元の文: rating drops below investment grade according to company filings
INFO:__main__:ビームサーチのみ: writing blocks course investment great according to company failings
INFO:__main__:一致率: 44.44%
INFO:__main__:LLM再ランキング後: writing blocks course investment great according to company filings
INFO:__main__:一致率: 55.56%
INFO:__main__:改善: 11.11%
INFO:__main__:平均改善率: 3.70%
```

#### 3.3 α値最適化実験の実行

異なるα値での性能比較実験を実行します：

```bash
# 基本的なα値最適化実験
python src/test_alpha_optimization.py

# カスタム設定（特定のα値セットでテスト）
python src/test_alpha_optimization.py --alphas 0.1 0.3 0.5 0.7 0.9

# テスト文の数を指定
python src/test_alpha_optimization.py --num_sentences 5

# 特定のマッピングファイルで実験
python src/test_alpha_optimization.py --mapping_file src/mappings/max_compression.json

# 結果を特定のディレクトリに保存
python src/test_alpha_optimization.py --output_dir src/experiments/custom_alpha_test
```

実行結果はグラフと詳細なCSVファイルで保存され、異なるα値での改善率を視覚的に確認できます。

#### 3.4 圧縮実験の実行

視素圧縮とLLM再ランキングの効果を検証する包括的な実験を実行します：

```bash
# 基本的な圧縮実験（LLMなし）
python src/run_compression_experiments.py

# LLM再ランキングを有効にした実験
python src/run_compression_experiments.py --use_llm

# α値を指定したLLM実験
python src/run_compression_experiments.py --use_llm --alpha 0.2

# 処理する文の数を制限（APIコスト管理）
python src/run_compression_experiments.py --use_llm --max_sentences 10

# 高速テストモード（3文のみ処理）
python src/run_compression_experiments.py --use_llm --quick_test

# 特定のマッピングファイルでテスト
python src/run_compression_experiments.py --use_llm --mapping_file src/mappings/max_compression.json
```

実験結果は`src/experiments/compression_results/`ディレクトリに保存され、以下のファイルが生成されます：
- `medium_compression1_results.json`: ビームサーチのみの結果
- `medium_compression1_llm_alpha_0.5_results.json`: LLM再ランキング結果
- `summary.json`: すべての実験の要約（圧縮率、一致率など）

#### 3.5 評価の実行

テストセットに対してシステムの性能を評価します：

```bash
# 基本的な評価実行
python src/test_evaluation.py

# 特定のマッピングとビーム幅を指定
python src/test_evaluation.py --mapping-file src/mappings/medium_compression1.json --beam-width 30

# 詳細なログ出力を有効化
python src/test_evaluation.py --verbose

# 特定のテストファイルに対して評価
python src/test_evaluation.py --test-file custom_test_data.json
```

## 結論

本研究では、ビームサーチ、最適化されたマッピング、そして大規模言語モデル（LLM）を組み合わせることで、視素から音素への高精度な変換を実現しました。主な成果は以下の通りです：

1. **精度の向上**
   - 基本ビームサーチでPERを9.08%から4.57%に改善
   - LLM再ランキングによる一致率の平均3.70〜7.53%向上
   - α値の最適化により最大の改善効果を実証（α=0.1〜0.4で最高性能）

2. **効率的なアルゴリズムとパラメータ**
   - ビーム幅30が精度と計算コストの最適なバランスを実現
   - LLMとN-gramの最適な統合比率を特定（LLM: 60〜90%が最適）
   - プロンプトエンジニアリングによる再ランキング性能の向上

3. **実用的な知見**
   - 高圧縮率（89%以上）でもLLM再ランキングにより許容可能な性能を維持
   - 専門用語や文脈依存の強い単語に対するLLMの効果的な処理
   - システムのセットアップと使用のための詳細なガイドライン

今後の展望としては、以下の方向性が考えられます：

1. **さらなる精度向上**
   - より高度なLLMの採用（GPT-4など）
   - ドメイン特化型プロンプトの開発
   - 動的なα値調整メカニズム

2. **実用システムへの展開**
   - リアルタイム処理の実現
   - マルチモーダル入力（映像+音声）への拡張
   - 適応的学習メカニズムの実装

## 付録: 最新のディレクトリ構造

```
viseme-to-phoneme/
├── PAPER/                      # 研究論文ディレクトリ
│   ├── PAPER.md                      # 研究論文本文
│   ├── figures/                      # 論文用図表
│   │   └── alpha_optimization.png    # α値最適化グラフ
│   └── exp1/                         # 実験1の結果データ
│
├── src/                        # ソースコードディレクトリ
│   ├── mappings/                     # 音素-視素マッピング定義ファイル
│   │   ├── medium_compression1.json     # 中圧縮率マッピング(79.55%)
│   │   └── max_compression.json         # 高圧縮率マッピング(89.77%)
│   │
│   ├── experiments/                  # 実験結果の保存ディレクトリ
│   │   ├── compression_results/         # 圧縮実験の結果
│   │   │   ├── medium_compression1_results.json            # 基本実験結果
│   │   │   ├── medium_compression1_llm_alpha_0.5_results.json  # LLM実験結果
│   │   │   └── summary.json                                # 実験要約
│   │   ├── reranking_tests/             # 個別再ランキングテスト結果
│   │   └── alpha_optimization/          # α値最適化実験結果
│   │
│   ├── beam_search_viseme.py         # ビームサーチ実装
│   ├── llm_reranking.py              # LLM再ランキング実装
│   ├── llm_reranking_mock.py         # LLMモックテスト用実装
│   ├── test_improved_reranking.py    # LLM再ランキングテスト
│   ├── test_alpha_optimization.py    # α値最適化実験
│   ├── run_compression_experiments.py # 圧縮実験実行スクリプト
│   ├── test_env.py                   # 環境変数テスト
│   ├── test_sentences.json           # テスト文章データ
│   └── test_evaluation.py            # 評価スクリプト
│
├── venv_new/                         # 新しい仮想環境ディレクトリ
├── requirements.txt                  # 依存パッケージリスト
├── .env                              # 環境変数設定ファイル（OpenAI APIキーなど）
└── README.md                         # プロジェクト説明（本文書）
```

## 更新履歴

- **2024-03-16**: α値最適化実験の完了、GPT-4を用いた再ランキング実験
- **2024-03-15**: LLM再ランキングシステムの実装と初期テスト
- **2024-03-06**: Enronコーパスを使用したビームサーチの拡張
- **2023-12-20**: 最適化ループの実装とマッピング改善
- **2023-12-12**: 初期プロジェクト設定とビームサーチ実装 