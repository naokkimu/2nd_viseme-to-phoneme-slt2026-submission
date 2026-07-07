import os
import json
import logging
import openai
from typing import List, Dict, Tuple, Any
import time
from dotenv import load_dotenv

# 環境変数の読み込み (.envファイルからAPIキーなどを取得)
load_dotenv()

# ロギングの設定
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ImprovedLLMReranker:
    """
    大規模言語モデル(LLM)を使用して、ビームサーチの結果を再ランキングするクラス。
    このクラスは、文脈的な整合性に基づいて候補文をスコアリングし、
    N-gramモデルでは捉えられない意味的な関係を考慮することができる。
    
    改良版: プロンプトエンジニアリングによる性能向上
    """
    
    def __init__(self, 
                 api_key: str = None,
                 model: str = "gpt-4o",
                 temperature: float = 0.0,
                 max_tokens: int = 1000,
                 cache_file: str = "improved_llm_cache.json"):
        """
        Args:
            api_key: OpenAI APIキー。Noneの場合は環境変数から読み込み
            model: 使用するモデル名
            temperature: 生成の多様性（0.0が最も決定論的）
            max_tokens: 応答の最大トークン数
            cache_file: キャッシュファイルのパス
        """
        # APIキーの設定
        if api_key:
            self.api_key = api_key
        else:
            self.api_key = os.getenv("OPENAI_API_KEY")
            if not self.api_key:
                raise ValueError("OpenAI APIキーが設定されていません。環境変数OPENAI_API_KEYを設定するか、初期化時に指定してください。")
        
        openai.api_key = self.api_key
        
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.cache_file = cache_file
        self.cache = self._load_cache()
        
    def _load_cache(self) -> Dict:
        """キャッシュを読み込む"""
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"キャッシュの読み込み中にエラー: {str(e)}")
                return {}
        return {}
    
    def _save_cache(self):
        """キャッシュを保存する"""
        try:
            with open(self.cache_file, 'w') as f:
                json.dump(self.cache, f)
        except Exception as e:
            logger.warning(f"キャッシュの保存中にエラー: {str(e)}")
    
    def _create_prompt(self, candidates: List[str]) -> str:
        """
        候補文のリストからLLMプロンプトを作成（改良版）
        
        Args:
            candidates: 候補文のリスト
            
        Returns:
            LLMに送信するプロンプト
        """
        prompt = """
Task: You are a specialized sentence evaluator assessing candidates for phoneme-to-viseme compression systems. Your goal is to identify which sentences are most natural, coherent, and likely to have been spoken by a human.

Context: These sentences are outputs from a system that compresses speech phonemes into fewer viseme categories, then tries to reconstruct the original sentence. The reconstructed sentences often contain errors or awkward phrasings due to information loss during compression.

Candidates:
"""
        for i, candidate in enumerate(candidates, 1):
            prompt += f"{i}. {candidate}\n"
        
        prompt += """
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

Provide the scores in a JSON format as follows:
{"scores": [score1, score2, ...]}

Do not include any additional explanations or text, only the JSON response.
"""
        return prompt

    def _generate_cache_key(self, candidates: List[str]) -> str:
        """候補リストからキャッシュキーを生成"""
        # 候補リストをソートしてから連結し、一意のキーを作成
        sorted_candidates = sorted(candidates)
        return "_".join(sorted_candidates)
    
    def _call_llm_api(self, prompt: str) -> Dict:
        """
        LLM APIを呼び出して応答を取得
        
        Args:
            prompt: LLMに送信するプロンプト
            
        Returns:
            APIレスポンス
        """
        try:
            response = openai.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            return response
        except Exception as e:
            logger.error(f"LLM API呼び出し中にエラー: {str(e)}")
            # リトライするか、フォールバックオプションを実装することもできます
            raise
    
    def _parse_scores(self, response: Any) -> List[float]:
        """
        LLM応答からスコアを抽出
        
        Args:
            response: LLM API応答
            
        Returns:
            候補ごとのスコアリスト
        """
        try:
            content = response.choices[0].message.content.strip()
            # JSON部分を抽出
            json_str = content
            if not json_str.startswith('{'):
                # JSON以外のテキストがある場合、JSONっぽい部分を探す
                start = content.find('{')
                end = content.rfind('}') + 1
                if start != -1 and end > start:
                    json_str = content[start:end]
            
            score_data = json.loads(json_str)
            return score_data.get("scores", [])
        except Exception as e:
            logger.error(f"スコア解析中にエラー: {str(e)}")
            logger.error(f"応答内容: {response.choices[0].message.content}")
            # エラー時は全ての候補に同じスコアを割り当て
            return [5.0] * 10  # デフォルト値、候補数に合わせて調整が必要
    
    def _normalize_scores(self, scores: List[float]) -> List[float]:
        """
        スコアを[0,1]の範囲に正規化
        
        Args:
            scores: 元のスコアリスト (0-10)
            
        Returns:
            正規化されたスコアリスト (0-1)
        """
        # すべてのスコアが同じ場合、均等に分配
        if len(set(scores)) <= 1:
            return [1.0 / len(scores)] * len(scores)
        
        # 最小値と最大値を使って正規化
        min_score = min(scores)
        max_score = max(scores)
        range_score = max_score - min_score
        
        if range_score == 0:
            return [1.0] * len(scores)
        
        normalized = [(s - min_score) / range_score for s in scores]
        
        # 合計で1になるように調整
        total = sum(normalized)
        if total > 0:
            normalized = [n / total for n in normalized]
        
        return normalized
    
    def rerank_candidates(self, candidates: List[Tuple[str, float]]) -> List[Tuple[str, float, float]]:
        """
        候補のリストをLLMを使って再ランキング
        
        Args:
            candidates: (候補文, N-gramスコア)のリスト
            
        Returns:
            (候補文, N-gramスコア, LLMスコア)のリスト、LLMスコアでソート済み
        """
        # 候補が1つ以下なら再ランキングの必要なし
        if len(candidates) <= 1:
            return [(c, s, 1.0) for c, s in candidates]
        
        # 候補文のみを抽出
        candidate_texts = [c for c, _ in candidates]
        
        # キャッシュをチェック
        cache_key = self._generate_cache_key(candidate_texts)
        if cache_key in self.cache:
            logger.info("キャッシュからスコアを使用")
            llm_scores = self.cache[cache_key]
        else:
            # プロンプトを作成してAPIを呼び出す
            prompt = self._create_prompt(candidate_texts)
            logger.info("LLM APIを呼び出し中...")
            response = self._call_llm_api(prompt)
            
            # スコアを抽出して正規化
            raw_scores = self._parse_scores(response)
            
            # 候補数とスコア数が合わない場合の対応
            if len(raw_scores) != len(candidates):
                logger.warning(f"候補数({len(candidates)})とスコア数({len(raw_scores)})が一致しません")
                # 足りない場合は埋める、多い場合は切る
                if len(raw_scores) < len(candidates):
                    raw_scores.extend([5.0] * (len(candidates) - len(raw_scores)))
                else:
                    raw_scores = raw_scores[:len(candidates)]
            
            llm_scores = self._normalize_scores(raw_scores)
            
            # キャッシュに保存
            self.cache[cache_key] = llm_scores
            self._save_cache()
        
        # 結果を結合してLLMスコアでソート
        reranked = [(c, s, llm_s) for (c, s), llm_s in zip(candidates, llm_scores)]
        return sorted(reranked, key=lambda x: x[2], reverse=True)
    
    def combine_scores(self, reranked_candidates: List[Tuple[str, float, float]], alpha: float = 0.5) -> List[Tuple[str, float]]:
        """
        N-gramスコアとLLMスコアを組み合わせて最終スコアを計算
        
        Args:
            reranked_candidates: (候補文, N-gramスコア, LLMスコア)のリスト
            alpha: N-gramスコアの重み (0.0-1.0)。大きいほどN-gramの影響が大きい
            
        Returns:
            (候補文, 最終スコア)のリスト、最終スコアでソート済み
        """
        # 重み付けして最終スコアを計算
        combined = [(c, alpha * s1 + (1.0 - alpha) * s2, s1, s2) 
                    for c, s1, s2 in reranked_candidates]
        
        # 最終スコアで降順ソート
        sorted_combined = sorted(combined, key=lambda x: x[1], reverse=True)
        
        # 元のスコアとLLMスコアを個別にログ出力
        for i, (c, combined_score, ngram_score, llm_score) in enumerate(sorted_combined[:3], 1):
            logger.info(f"\nRank {i} (combined: {combined_score:.4f}, N-gram: {ngram_score:.4f}, LLM: {llm_score:.4f}):")
            logger.info(f"Text: {c}")
        
        # 簡略化した形式で返す
        return [(c, score) for c, score, _, _ in sorted_combined]

# テスト用コード
if __name__ == "__main__":
    # テスト候補文
    test_candidates = [
        ("i have a meeting tomorrow morning", 0.8),
        ("i have a eating tomorrow mourning", 0.7),
        ("i have a beating to maro morning", 0.6),
        ("i have a meeting toomowro mornin", 0.5),
        ("eye halve ay meating two marrow mourning", 0.4)
    ]
    
    # 再ランカーの初期化
    reranker = ImprovedLLMReranker()
    
    # プロンプトの例を表示
    print("\nExample prompt:")
    print(reranker._create_prompt([c[0] for c in test_candidates[:3]]))
    
    # テスト候補を再ランキング
    reranked = reranker.rerank_candidates(test_candidates)
    
    # 結果の表示
    print("\nRe-ranked candidates (LLM only):")
    for c, ngram_score, llm_score in reranked:
        print(f"Score: {llm_score:.4f}, N-gram: {ngram_score:.4f}, Text: {c}")
    
    # 組み合わせスコアの計算と表示
    print("\nCombined ranking (alpha=0.2):")
    combined = reranker.combine_scores(reranked, alpha=0.2)
    for c, score in combined:
        print(f"Score: {score:.4f}, Text: {c}")
    
    print("\nCombined ranking (alpha=0.8):")
    combined = reranker.combine_scores(reranked, alpha=0.8)
    for c, score in combined:
        print(f"Score: {score:.4f}, Text: {c}") 