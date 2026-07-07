import os
import json
import logging
import openai
from openai import OpenAI
from typing import List, Dict, Tuple, Any, Optional
import time
from dotenv import load_dotenv
import math
import numpy as np

# Load environment variables (.env) robustly.
# In some environments, python-dotenv's find_dotenv() can fail (e.g., frame inspection issues).
# We try explicit paths first, then fall back to default behavior.
try:
    # Prefer CWD when running from repo root: `python src/...`
    load_dotenv(dotenv_path=os.path.join(os.getcwd(), ".env"), override=True)
except Exception:
    try:
        # Fallback: repo root relative to this file
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        load_dotenv(dotenv_path=os.path.join(repo_root, ".env"), override=True)
    except Exception:
        # Last resort: default search
        load_dotenv(override=True)

# ロギングの設定
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LLMReranker:
    """
    大規模言語モデル(LLM)を使用して、ビームサーチの結果を再ランキングするクラス。
    このクラスは、文脈的な整合性に基づいて候補文をスコアリングし、
    N-gramモデルでは捉えられない意味的な関係を考慮することができる。
    """
    
    def __init__(self, 
                 api_key: str = None,
                 model: str = "gpt-4o",
                 temperature: float = 0.0,
                 max_tokens: int = 1000,
                 cache_file: str = "llm_cache.json",
                 require_api_key: bool = True,
                 prompt_mode: str = "full"):
        """
        Args:
            api_key: OpenAI APIキー。Noneの場合は環境変数から読み込み
            model: 使用するモデル名
            temperature: 生成の多様性（0.0が最も決定論的）
            max_tokens: 応答の最大トークン数
            cache_file: キャッシュファイルのパス
        """
        # APIキーの設定（LLMを呼ばない用途: KenLM-only/beam-only でも使えるようにする）
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = os.getenv("OPENAI_BASE_URL")
        # タイムアウト（秒）: 環境変数 OPENAI_TIMEOUT があれば優先、なければ 60s
        self.timeout = float(os.getenv("OPENAI_TIMEOUT", "60"))

        self.client = None
        if self.api_key:
            openai.api_key = self.api_key
            # v1クライアントを使用して base_url/timeout を明示
            if self.base_url:
                self.client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout)
            else:
                self.client = OpenAI(api_key=self.api_key, timeout=self.timeout)
        else:
            if require_api_key:
                raise ValueError(
                    "OpenAI API key is missing. Set OPENAI_API_KEY or pass api_key=..., "
                    "or construct LLMReranker(require_api_key=False) for KenLM-only/beam-only runs."
                )
        
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.cache_file = cache_file
        self.prompt_mode = prompt_mode
        self.cache = self._load_cache()
        # KenLM related (optional)
        self._kenlm = None
        self._phonemizer_lang = "en"
        self._lm_warned = False
        # Deployment profiling counters (reset per run via reset_stats())
        self.stats: Dict[str, Any] = self._empty_stats()

    def _empty_stats(self) -> Dict[str, Any]:
        return {
            "llm_cache_hits": 0,
            "llm_cache_misses": 0,
            "llm_api_ms": [],
            "llm_prompt_tokens": [],
            "llm_completion_tokens": [],
            "llm_total_tokens": [],
        }

    def reset_stats(self) -> None:
        self.stats = self._empty_stats()
        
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
        候補文のリストからLLMプロンプトを作成
        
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
"""
        if self.prompt_mode == "phonotactic":
            prompt += """1. Phonotactic well-formedness - Are consonant/vowel sequences plausible as spoken English?
2. Grammatical correctness - Is the sentence structurally sound?
Do NOT use semantic coherence, real-world plausibility, or content-word preservation.
"""
        else:
            prompt += """1. Semantic coherence - Does the sentence convey a clear and plausible meaning?
2. Grammatical correctness - Is the sentence structurally sound?
3. Word choice appropriateness - Are the words used in natural contexts?
4. Real-world plausibility - Could this sentence occur in actual human speech?
5. Preservation of key information - Are important content words maintained?
"""
        prompt += """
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
        if self.client is None:
            raise RuntimeError("LLM client is not initialized (missing API key).")
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            # usageトークンのログ（コスト集計用）
            try:
                usage = getattr(response, 'usage', None)
                if usage is None and isinstance(response, dict):
                    usage = response.get('usage')
                if usage is not None:
                    # v1 SDK: usage is an object with attrs
                    pt = getattr(usage, 'prompt_tokens', None)
                    ct = getattr(usage, 'completion_tokens', None)
                    tt = getattr(usage, 'total_tokens', None)
                    # fallback for dict-like
                    if pt is None and isinstance(usage, dict):
                        pt = usage.get('prompt_tokens')
                        ct = usage.get('completion_tokens')
                        tt = usage.get('total_tokens')
                    logger.info(f"LLM usage: prompt_tokens={pt} completion_tokens={ct} total_tokens={tt} model={self.model}")
            except Exception as ue:
                logger.debug(f"usageログ取得に失敗: {ue}")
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
    
    def rerank_candidates(self, candidates: List[Tuple[str, float]], top_k: int = 5) -> List[Tuple[str, float, float]]:
        """
        候補のリストをLLMを使って再ランキング
        
        Args:
            candidates: (候補文, N-gramスコア)のリスト
            top_k: LLMに渡す候補数（上位K）。デフォルト5
            
        Returns:
            (候補文, N-gramスコア, LLMスコア)のリスト、LLMスコアでソート済み
        """
        # 候補が1つ以下なら再ランキングの必要なし
        if len(candidates) <= 1:
            return [(c, s, 1.0) for c, s in candidates]
        
        # 上位K件に制限
        sliced = candidates[:top_k]
        candidate_texts = [c for c, _ in sliced]
        
        # キャッシュをチェック
        raw_key = self._generate_cache_key(candidate_texts)
        if self.prompt_mode == "full" and self.model == "gpt-4o":
            cache_key = raw_key
        else:
            cache_key = f"{self.prompt_mode}:{self.model}:{raw_key}"
        if cache_key in self.cache:
            logger.info("キャッシュからスコアを使用")
            self.stats["llm_cache_hits"] += 1
            llm_scores = self.cache[cache_key]
        else:
            # プロンプトを作成してAPIを呼び出す
            prompt = self._create_prompt(candidate_texts)
            logger.info("LLM APIを呼び出し中...")
            self.stats["llm_cache_misses"] += 1
            t_api0 = time.perf_counter()
            response = self._call_llm_api(prompt)
            self.stats["llm_api_ms"].append((time.perf_counter() - t_api0) * 1000.0)
            try:
                usage = getattr(response, "usage", None)
                if usage is not None:
                    pt = getattr(usage, "prompt_tokens", None) or 0
                    ct = getattr(usage, "completion_tokens", None) or 0
                    tt = getattr(usage, "total_tokens", None) or 0
                    self.stats["llm_prompt_tokens"].append(int(pt))
                    self.stats["llm_completion_tokens"].append(int(ct))
                    self.stats["llm_total_tokens"].append(int(tt))
            except Exception:
                pass
            
            # スコアを抽出して正規化
            raw_scores = self._parse_scores(response)
            
            # 候補数とスコア数が合わない場合の対応
            if len(raw_scores) != len(sliced):
                logger.warning(f"候補数({len(sliced)})とスコア数({len(raw_scores)})が一致しません")
                # 足りない場合は埋める、多い場合は切る
                if len(raw_scores) < len(sliced):
                    raw_scores.extend([5.0] * (len(sliced) - len(raw_scores)))
                else:
                    raw_scores = raw_scores[:len(sliced)]
            
            llm_scores = self._normalize_scores(raw_scores)
            
            # キャッシュに保存
            self.cache[cache_key] = llm_scores
            self._save_cache()
        
        # 結果を結合してLLMスコアでソート
        results = []
        for (text, ngram_score), llm_score in zip(sliced, llm_scores):
            results.append((text, ngram_score, llm_score))
        
        return sorted(results, key=lambda x: x[2], reverse=True)
    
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

    # 追加: RRFによる順位融合（KenLM重み付き対応）
    def combine_scores_rrf(self,
                           candidates: List[Tuple[str, float, float]],
                           k: int = 50,
                           lm_scores: Optional[List[float]] = None,
                           weights: Optional[Dict[str, float]] = None) -> List[Tuple[str, float]]:
        """
        candidates: (text, ngram_score, llm_score)
        lm_scores: 各候補のKenLM平均logP（高いほど良い、長さ正規化済）
        weights: {'beam':1.0,'llm':1.0,'lm':λ}（省略時は beam=1, llm=1, lm=1）
        RRFで融合し、(text, fused_score) を返す
        """
        if not candidates:
            return []
        # n-gramは高いほど良い（ここではそのまま使用）。LLMは高いほど良い。
        ngram_vals = np.array([c[1] for c in candidates], dtype=float)
        llm_vals = np.array([c[2] for c in candidates], dtype=float)
        # ランクを計算（降順が良い）
        r_ng = np.argsort(-ngram_vals).argsort()
        r_ll = np.argsort(-llm_vals).argsort()
        if lm_scores is not None:
            lm_vals = np.array(lm_scores, dtype=float)
            r_lm = np.argsort(-lm_vals).argsort()
        else:
            r_lm = None
        if weights is None:
            weights = {'beam': 1.0, 'llm': 1.0, 'lm': 1.0}
        fused = []
        for i, (text, _, _) in enumerate(candidates):
            score = 0.0
            score += weights.get('beam', 1.0) * (1.0 / (k + int(r_ng[i])))
            score += weights.get('llm', 1.0) * (1.0 / (k + int(r_ll[i])))
            if r_lm is not None:
                score += weights.get('lm', 1.0) * (1.0 / (k + int(r_lm[i])))
            fused.append((text, score))
        return sorted(fused, key=lambda x: x[1], reverse=True)

    # KenLM: optional loader and scoring
    def load_kenlm(self, model_path: str, phonemizer_lang: str = "en") -> None:
        try:
            import kenlm  # type: ignore
        except Exception as e:
            logger.error(f"kenlm の読み込みに失敗: {e}")
            raise
        self._kenlm = kenlm.LanguageModel(model_path)
        self._phonemizer_lang = phonemizer_lang
        logger.info(f"KenLMモデルを読み込みました: {model_path} (lang={phonemizer_lang})")

    def _phonemize(self, texts: List[str]) -> List[str]:
        if not texts:
            return []
        try:
            from phonemizer import phonemize  # type: ignore
            phns = []
            for t in texts:
                p = phonemize(t, language=self._phonemizer_lang, backend='espeak', strip=True, separator=' ')
                # normalize spaces
                phns.append(' '.join(p.split()))
            return phns
        except Exception as e:
            if not self._lm_warned:
                logger.warning(f"phonemizer未利用（{e}）。LMスコアはトークン列を代用")
                self._lm_warned = True
            # fallback: token-level as pseudo-phonemes
            return [' '.join(t.lower().split()) for t in texts]

    def get_lm_avg_logp_list(self, texts: List[str]) -> Optional[List[float]]:
        if self._kenlm is None:
            return None
        phoneme_seqs = self._phonemize(texts)
        scores: List[float] = []
        for seq in phoneme_seqs:
            T = max(1, len(seq.split()))
            lp = self._kenlm.score(seq, bos=True, eos=True)  # log10
            scores.append(lp / T)
        return scores


# 単体テスト用関数
def test_llm_reranker():
    """LLMRerankerクラスの基本機能をテスト"""
    # テスト用の候補リスト (候補文, N-gramスコア)
    # ビームサーチから得られるような実際のユースケースに近い候補文を使用
    test_candidates = [
        ("steve i have a 0 1 rounding problem where should it be fixed i filled this in from your 2 16 01 file", -120.5),
        ("stuff i have a 0 1 winding problem will set up to fixed i felt this in from your 2 16 01 fire", -125.3),
        ("steve i have a rounding problem where should it be fixed i filled this in from your file", -130.1),
        ("stuff i have a 0 1 winding problem will someone is next i felt this in from your 2 16 01 file", -135.5),
        ("steve i have a 0 1 bounding common where should it be next i filled this in from your 2 16 01 file", -140.2)
    ]
    
    # LLMRerankerのインスタンス化
    reranker = LLMReranker()
    
    # プロンプトを表示
    print("=== 使用するLLMプロンプト ===")
    print(reranker._create_prompt([c[0] for c in test_candidates[:3]]))
    print("===========================\n")
    
    # 再ランキングを実行
    print("LLMで候補を再ランキング中...")
    reranked = reranker.rerank_candidates(test_candidates)
    
    # 再ランキングの結果を表示
    print("\nLLMによる再ランキング結果:")
    for i, (text, ngram_score, llm_score) in enumerate(reranked, 1):
        print(f"{i}. {text}")
        print(f"   N-gram: {ngram_score:.2f}, LLM: {llm_score:.2f}, LLM割合: {llm_score*100:.1f}%")
    
    # スコアを組み合わせて最終ランキングを生成
    print("\n異なるα値でのスコア組み合わせ結果:")
    
    alphas = [0.2, 0.5, 0.8]
    for alpha in alphas:
        print(f"\nα = {alpha} (N-gram重み: {alpha}, LLM重み: {1-alpha})")
        combined = reranker.combine_scores(reranked, alpha)
        for i, (text, score) in enumerate(combined, 1):
            print(f"{i}. {text}")
            print(f"   最終スコア: {score:.2f}")
            
    # 2つのプロンプトの比較テスト（開発用）
    print("\n=== プロンプト比較テスト ===")
    # オリジナルのプロンプトと新しいプロンプトの比較を行う場合はこのセクションを使用
    # ここにコードを追加
    
    print("\nテスト完了。実際のモデル性能改善は、より大きなデータセットでの検証が必要です。")

if __name__ == "__main__":
    test_llm_reranker() 