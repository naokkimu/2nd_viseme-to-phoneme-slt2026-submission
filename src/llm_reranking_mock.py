import os
import json
import logging
import random
from typing import List, Dict, Tuple, Any

# ロギングの設定
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MockLLMReranker:
    """
    APIリクエストを送信せずにテストするためのモック版LLM再ランカー。
    本来のLLMRerankerと同じインターフェースを持ちますが、
    実際のAPIコールの代わりにランダムなスコアや文脈に基づく簡易的なスコアリングを行います。
    """
    
    def __init__(self, 
                 api_key: str = None,
                 model: str = "mock-model",
                 temperature: float = 0.0,
                 max_tokens: int = 1000,
                 cache_file: str = "mock_llm_cache.json"):
        """
        Args:
            api_key: 使用しませんが、互換性のために残しています
            model: モデル名（使用しません）
            temperature: 使用しません
            max_tokens: 使用しません
            cache_file: キャッシュファイルのパス
        """
        logger.info("Mock LLM再ランカーを初期化しています")
        self.model = model
        self.cache_file = cache_file
        self.cache = self._load_cache()
        
        # 乱数シードを固定して再現性を確保
        random.seed(42)
        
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
    
    def _generate_cache_key(self, candidates: List[str]) -> str:
        """候補リストからキャッシュキーを生成"""
        # 候補リストをソートしてから連結し、一意のキーを作成
        sorted_candidates = sorted(candidates)
        return "_".join(sorted_candidates)
    
    def _mock_score_sentence(self, sentence: str) -> float:
        """
        文章の質をモックでスコアリングする簡易的な方法
        
        以下の基準でスコアを加算:
        - 単語数が適切（3-15単語）
        - 特定の単語が含まれる/含まれない
        - 文末が適切
        """
        base_score = 5.0  # 基本スコア
        
        # 単語数に基づくスコア
        words = sentence.split()
        word_count = len(words)
        
        if 3 <= word_count <= 15:
            # 適切な長さの文章にボーナス
            base_score += 2.0
        elif word_count < 3:
            # 短すぎる文章にペナルティ
            base_score -= 1.0
        elif word_count > 25:
            # 長すぎる文章にペナルティ
            base_score -= 1.0
            
        # 文末のチェック
        if sentence.endswith((".", "?", "!")):
            base_score += 1.0
            
        # 冠詞や前置詞の使用をチェック
        common_words = ["the", "a", "an", "in", "on", "at", "for", "with", "by"]
        if any(word.lower() in common_words for word in words):
            base_score += 1.0
            
        # ランダムな要素を追加（0〜2のランダムな値）
        base_score += random.uniform(0, 2)
        
        # スコアの範囲を0-10に制限
        return max(0, min(10, base_score))
    
    def rerank_candidates(self, candidates: List[Tuple[str, float]]) -> List[Tuple[str, float, float]]:
        """
        候補のリストをモックLLMを使って再ランキング
        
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
            # 候補のスコアリング
            logger.info("モックLLMでスコアリング中...")
            raw_scores = [self._mock_score_sentence(text) for text in candidate_texts]
            llm_scores = self._normalize_scores(raw_scores)
            
            # キャッシュに保存
            self.cache[cache_key] = llm_scores
            self._save_cache()
        
        # 結果を結合してLLMスコアでソート
        results = []
        for (text, ngram_score), llm_score in zip(candidates, llm_scores):
            results.append((text, ngram_score, llm_score))
        
        return sorted(results, key=lambda x: x[2], reverse=True)
    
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
    
    def combine_scores(self, candidates: List[Tuple[str, float, float]], alpha: float = 0.5) -> List[Tuple[str, float]]:
        """
        N-gramスコアとLLMスコアを組み合わせて最終スコアを計算
        
        Args:
            candidates: (候補文, N-gramスコア, LLMスコア)のリスト
            alpha: N-gramスコアの重み (0-1)。1-alphaがLLMスコアの重み
            
        Returns:
            (候補文, 最終スコア)のリスト、最終スコアでソート済み
        """
        combined_results = []
        
        for text, ngram_score, llm_score in candidates:
            # スコアを組み合わせる
            combined_score = alpha * ngram_score + (1 - alpha) * llm_score
            combined_results.append((text, combined_score))
        
        # 最終スコアでソート
        return sorted(combined_results, key=lambda x: x[1], reverse=True)


# LLMRerankerクラスとして使えるようにエイリアスを設定
LLMReranker = MockLLMReranker


# 単体テスト用関数
def test_mock_llm_reranker():
    """MockLLMRerankerクラスの基本機能をテスト"""
    # テスト用の候補リスト (候補文, N-gramスコア)
    test_candidates = [
        ("the cat sat on the mat.", -10.5),
        ("the cat sat on the mad", -12.3),
        ("the cat sad on the mat", -13.1),
        ("the cap sat on the mat", -13.5),
        ("a dog jumped over the fence.", -15.2)
    ]
    
    # MockLLMRerankerのインスタンス化
    reranker = MockLLMReranker()
    
    # 再ランキングを実行
    print("モックLLMで候補を再ランキング中...")
    reranked = reranker.rerank_candidates(test_candidates)
    
    # 再ランキングの結果を表示
    print("\nモックLLMによる再ランキング結果:")
    for i, (text, ngram_score, llm_score) in enumerate(reranked, 1):
        print(f"{i}. {text} (N-gram: {ngram_score:.2f}, LLM: {llm_score:.2f})")
    
    # スコアを組み合わせて最終ランキングを生成
    print("\n異なるα値でのスコア組み合わせ結果:")
    
    alphas = [0.0, 0.3, 0.5, 0.7, 1.0]
    for alpha in alphas:
        print(f"\nα = {alpha} (N-gram重み: {alpha}, LLM重み: {1-alpha})")
        combined = reranker.combine_scores(reranked, alpha)
        for i, (text, score) in enumerate(combined, 1):
            print(f"{i}. {text} (Score: {score:.2f})")

if __name__ == "__main__":
    test_mock_llm_reranker() 