import logging
import math
from typing import List, Dict, Tuple, Set, Optional
from collections import defaultdict
import nltk
from nltk.util import ngrams
from nltk.corpus import brown, cmudict
import json
import os
import pronouncing
from exact_topk_search import enumerate_exact_topk

# 必要なNLTKリソースをダウンロード
try:
    nltk.download('cmudict', quiet=True)
    nltk.download('brown', quiet=True)
except Exception as e:
    logging.warning(f"Could not download NLTK resources: {str(e)}")

# ロギングの設定
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BeamSearchVisemeProcessor:
    def __init__(self, beam_width: int = 15, mapping_file: str = "mappings/viseme_mapping_optimized.json", 
                 use_enron: bool = False, enron_models_dir: str = "enron_models",
                 allow_viseme_edit_distance_one: bool = False,
                 length_penalty: float = 0.0,
                 decode_mode: str = "beam",  # "beam" | "exact_topk"
                 exact_topk_K_eval: Optional[int] = None,
                 exact_topk_K_cap: int = 20000,
                 exact_topk_max_candidates_per_word: int = 200,
                 exact_topk_stop_rule: str = "strict",
                 exact_topk_tie_break: Tuple[str, ...] = ("cost", "len", "lex")):
        """
        Args:
            beam_width: ビームサーチの幅
            mapping_file: 音素→Viseme変換マッピングファイル
            use_enron: Enronコーパスのモデルを使用するか
            enron_models_dir: Enronモデルのディレクトリ
        """
        # CMU発音辞書を読み込む
        self.pronouncing_dict = cmudict.dict()
        
        # 単語頻度辞書を作成
        self.word_frequencies = self._create_word_frequencies()
        
        # マッピングファイルを読み込む
        self.viseme_map = self._load_viseme_map(mapping_file)
        
        # ビーム幅設定
        self.beam_width = beam_width
        # 近傍許容（Viseme編集距離1）
        self.allow_viseme_edit_distance_one = allow_viseme_edit_distance_one
        # 長さ正則化/ペナルティ
        self.length_penalty = length_penalty
        # デコードモード
        if decode_mode not in ("beam", "exact_topk"):
            raise ValueError("decode_mode must be 'beam' or 'exact_topk'")
        self.decode_mode = decode_mode
        # Exact Top-K settings (TN-Keyboard-style)
        self.exact_topk_K_eval = exact_topk_K_eval
        self.exact_topk_K_cap = exact_topk_K_cap
        self.exact_topk_max_candidates_per_word = exact_topk_max_candidates_per_word
        self.exact_topk_stop_rule = exact_topk_stop_rule
        self.exact_topk_tie_break = exact_topk_tie_break

        # Cache: viseme-string -> [(word, score_prob), ...] (sorted, deterministic)
        self._viseme_match_cache: Dict[str, List[Tuple[str, float]]] = {}
        
        # n-gramモデルを作成または読み込む
        if use_enron:
            logging.info("Using Enron Email Corpus language models")
            self._load_enron_models(enron_models_dir)
        else:
            logging.info("Using Brown Corpus language models")
            # Brownコーパスからbi-gramとtri-gramモデルを作成
            self._create_ngram_model()
        
        # n-gramモデルが存在することを確認
        if not hasattr(self, 'bigram_model') or not hasattr(self, 'trigram_model'):
            self._create_ngram_model()

    def _load_viseme_map(self, mapping_file: str) -> Dict[str, str]:
        """音素-視素マッピングを外部ファイルから読み込む"""
        if not os.path.exists(mapping_file):
            raise FileNotFoundError(f"Mapping file not found: {mapping_file}")
            
        with open(mapping_file, 'r') as f:
            mapping_data = json.load(f)
        
        # 構造化されたマッピングをフラットな辞書に変換
        viseme_map = {}
        for viseme, phonemes in mapping_data['consonants'].items():
            for phoneme in phonemes:
                viseme_map[phoneme] = viseme
        for viseme, phonemes in mapping_data['vowels'].items():
            for phoneme in phonemes:
                viseme_map[phoneme] = viseme
        return viseme_map

    def _create_word_frequencies(self) -> Dict[str, float]:
        """単語頻度情報を読み込む（簡易版）"""
        words = brown.words()
        freq_dist = nltk.FreqDist(word.lower() for word in words)
        total = sum(freq_dist.values())
        return {word: count/total for word, count in freq_dist.items()}

    def _create_ngram_model(self):
        """n-gramモデルを初期化（bi-gramとtri-gram）"""
        sentences = brown.sents()
        
        # bi-gramモデルの初期化
        bigram_model = defaultdict(float)
        # tri-gramモデルの初期化
        trigram_model = defaultdict(float)
        
        for sentence in sentences:
            sentence = [word.lower() for word in sentence]
            # bi-gramの学習
            for bigram in ngrams(sentence, 2):
                bigram_model[' '.join(bigram)] += 1
            
            # tri-gramの学習（文が3単語以上ある場合）
            if len(sentence) >= 3:
                for trigram in ngrams(sentence, 3):
                    trigram_model[' '.join(trigram)] += 1
        
        # bi-gram頻度を確率に変換
        bigram_total = sum(bigram_model.values())
        for key in bigram_model:
            bigram_model[key] = math.log(bigram_model[key] / bigram_total)
        
        # tri-gram頻度を確率に変換
        trigram_total = sum(trigram_model.values())
        if trigram_total > 0:  # ゼロ除算を防止
            for key in trigram_model:
                trigram_model[key] = math.log(trigram_model[key] / trigram_total)
        
        self.bigram_model = bigram_model
        self.trigram_model = trigram_model

    def _load_enron_models(self, models_dir: str):
        """Enronモデルを読み込む"""
        try:
            # bi-gramモデルを読み込む
            bigram_path = os.path.join(models_dir, "enron_bigram.json")
            if os.path.exists(bigram_path):
                with open(bigram_path, 'r') as f:
                    self.bigram_model = json.load(f)
                # 値が数値型であることを確認
                self.bigram_model = {k: float(v) for k, v in self.bigram_model.items()}
                logging.info(f"Loaded Enron bi-gram model from {bigram_path}")
                
            # tri-gramモデルを読み込む
            trigram_path = os.path.join(models_dir, "enron_trigram.json")
            if os.path.exists(trigram_path):
                with open(trigram_path, 'r') as f:
                    self.trigram_model = json.load(f)
                # 値が数値型であることを確認
                self.trigram_model = {k: float(v) for k, v in self.trigram_model.items()}
                logging.info(f"Loaded Enron tri-gram model from {trigram_path}")
            
            # Enron特殊単語辞書を読み込む
            special_words_path = os.path.join(models_dir, "enron_special_words.json")
            if os.path.exists(special_words_path):
                with open(special_words_path, 'r') as f:
                    special_words = json.load(f)
                    
                # 特殊単語を発音辞書に追加
                added_words = 0
                for word in special_words:
                    # 既に辞書にない場合のみ追加
                    if word.lower() not in self.pronouncing_dict:
                        try:
                            # CMU辞書から発音を取得
                            phonemes_list = pronouncing.phones_for_word(word.lower())
                            if phonemes_list:
                                phonemes = phonemes_list[0].split()
                                # 発音辞書に追加
                                self.pronouncing_dict[word.lower()] = phonemes
                                added_words += 1
                        except Exception as e:
                            # 発音を取得できない場合はスキップ
                            continue
                
                logging.info(f"Added {added_words} Enron special words to pronunciation dictionary")
                
        except Exception as e:
            logging.error(f"Error loading Enron models: {str(e)}")
            logging.info("Falling back to Brown Corpus models")

    def word_to_phonemes(self, word: str) -> List[List[str]]:
        """単語を音素列に変換"""
        return self.pronouncing_dict.get(word.lower(), [])

    def phonemes_to_visemes(self, phonemes: List[str]) -> List[str]:
        """音素列をViseme列に変換"""
        return [self.viseme_map.get(p.strip("0123456789"), 'x') for p in phonemes]

    def find_matching_words(self, target_visemes: List[str]) -> List[Tuple[str, float]]:
        """Viseme列にマッチする単語を検索"""
        matches = []
        target_str = ''.join(target_visemes)

        cached = self._viseme_match_cache.get(target_str)
        if cached is not None:
            return cached
        
        for word, pronunciations in self.pronouncing_dict.items():
            exact_match_found = False
            for pron in pronunciations:
                visemes = self.phonemes_to_visemes(pron)
                cand_str = ''.join(visemes)
                if cand_str == target_str:
                    score = self.word_frequencies.get(word, 1e-10)
                    matches.append((word, score))
                    exact_match_found = True
                    break
            if (not exact_match_found) and self.allow_viseme_edit_distance_one:
                for pron in pronunciations:
                    visemes = self.phonemes_to_visemes(pron)
                    cand_str = ''.join(visemes)
                    if self._edit_distance_leq_one(cand_str, target_str):
                        score = 0.5 * self.word_frequencies.get(word, 1e-10)
                        matches.append((word, score))
                        break
        
        # スコアで降順ソート（同点は辞書順で決定論的）
        matches.sort(key=lambda x: (-x[1], x[0]))
        self._viseme_match_cache[target_str] = matches
        return matches

    def _edit_distance_leq_one(self, a: str, b: str) -> bool:
        """aとbの編集距離が1以下かどうかを判定"""
        if a == b:
            return True
        la, lb = len(a), len(b)
        if abs(la - lb) > 1:
            return False
        i = j = 0
        diffs = 0
        while i < la and j < lb:
            if a[i] == b[j]:
                i += 1; j += 1
            else:
                if diffs == 1:
                    return False
                diffs += 1
                if la == lb:
                    i += 1; j += 1
                elif la > lb:
                    i += 1
                else:
                    j += 1
        if i < la or j < lb:
            diffs += 1
        return diffs <= 1

    def calculate_sequence_score(self, words: List[str]) -> float:
        """単語列のスコアを計算（単語頻度、bi-gram、tri-gramの組み合わせ）"""
        if not words:
            return float('-inf')
        
        # 単語頻度のスコア
        word_score = sum(math.log(self.word_frequencies.get(word, 1e-10)) for word in words)
        
        # bi-gramスコア
        bigram_score = 0.0
        if len(words) > 1:
            for i in range(len(words)-1):
                bigram = f"{words[i]} {words[i+1]}"
                # 直接self.bigram_modelを使用
                bigram_score += self.bigram_model.get(bigram, math.log(1e-10))
        
        # tri-gramスコア
        trigram_score = 0.0
        if len(words) > 2:
            for i in range(len(words)-2):
                trigram = f"{words[i]} {words[i+1]} {words[i+2]}"
                # 直接self.trigram_modelを使用
                trigram_score += self.trigram_model.get(trigram, math.log(1e-10))
        
        # 各スコアに重みを適用して合計
        # bi-gramとtri-gramにより高い重みを与える
        total_score = 0.2 * word_score + 0.3 * bigram_score + 0.5 * trigram_score
        # 長さペナルティ/正則化
        total_score += self.length_penalty * len(words)

        return total_score

    def _incremental_ngram_score(
        self,
        prev2: Optional[str],
        prev1: Optional[str],
        word: str,
    ) -> float:
        """
        Incremental contribution matching calculate_sequence_score().

        Returns a log-space score increment (<= 0 in typical cases).
        """
        eps_log = math.log(1e-10)
        w_log = math.log(self.word_frequencies.get(word, 1e-10))
        inc = 0.2 * w_log
        if prev1 is not None:
            inc += 0.3 * float(self.bigram_model.get(f"{prev1} {word}", eps_log))
        if prev2 is not None and prev1 is not None:
            inc += 0.5 * float(self.trigram_model.get(f"{prev2} {prev1} {word}", eps_log))
        return inc

    def _word_position_candidates(self, word: str) -> List[str]:
        """
        Build candidate word list for one position, using all pronunciation variants.
        Returns words sorted deterministically by (freq desc, lex asc).
        """
        phonemes_list = self.word_to_phonemes(word)
        if not phonemes_list:
            return [word]

        variant_candidates: Dict[str, float] = {}
        for phonemes in phonemes_list:
            visemes = self.phonemes_to_visemes(phonemes)
            found = self.find_matching_words(visemes)
            for w, s in found:
                old = variant_candidates.get(w)
                if old is None or s > old:
                    variant_candidates[w] = s

        candidates = sorted(variant_candidates.items(), key=lambda x: (-x[1], x[0]))
        if self.exact_topk_max_candidates_per_word and self.exact_topk_max_candidates_per_word > 0:
            candidates = candidates[: self.exact_topk_max_candidates_per_word]
        return [w for w, _ in candidates] if candidates else [word]

    def process_sentence_exact_topk(self, sentence: str) -> List[Tuple[str, float]]:
        """
        Process sentence by exact Top-K enumeration over per-position candidate sets.

        Note: "exact" is with respect to the candidate sets produced here (which may be capped).
        """
        logger.info(f"\nProcessing sentence (exact_topk): {sentence}")
        words = sentence.lower().split()
        if not words:
            return []

        candidates_per_pos: List[List[str]] = []
        for w in words:
            candidates_per_pos.append(self._word_position_candidates(w))

        K_eval = self.exact_topk_K_eval if self.exact_topk_K_eval is not None else self.beam_width

        def edge_cost(prev2: Optional[str], prev1: Optional[str], word: str, _pos: int) -> float:
            # Convert "score increment" to a non-negative cost increment.
            inc = self._incremental_ngram_score(prev2, prev1, word)
            # length_penalty term in calculate_sequence_score is constant for fixed-length decoding,
            # so we can ignore it here without changing ranking.
            return -inc

        seqs_with_cost, _meta = enumerate_exact_topk(
            candidates_per_pos,
            edge_cost,
            K_eval=K_eval,
            K_cap=self.exact_topk_K_cap,
            stop_rule=self.exact_topk_stop_rule,
            tie_break=self.exact_topk_tie_break,
        )

        # Return top-K with "score" (higher is better) consistent with calculate_sequence_score.
        results: List[Tuple[str, float]] = []
        for seq, cost in seqs_with_cost[:K_eval]:
            text = " ".join(seq)
            score = -cost
            results.append((text, float(score)))
        return results

    def process_sentence(self, sentence: str) -> List[Tuple[str, float]]:
        """文章全体を処理（ビームサーチ使用）"""
        if self.decode_mode == "exact_topk":
            return self.process_sentence_exact_topk(sentence)

        logger.info(f"\nProcessing sentence: {sentence}")
        words = sentence.lower().split()
        
        # ビームサーチの初期化
        beam = [([], 0.0)]  # (単語列, スコア)
        
        # 各単語を処理
        for i, word in enumerate(words):
            logger.info(f"\nProcessing word: {word}")
            
            # 現在の単語の候補を取得
            phonemes_list = self.word_to_phonemes(word)
            if not phonemes_list:
                logger.warning(f"Word '{word}' not found in dictionary, keeping as is")
                new_beam = []
                for seq, score in beam:
                    new_seq = seq + [word]
                    new_score = self.calculate_sequence_score(new_seq)
                    new_beam.append((new_seq, new_score))
                beam = sorted(new_beam, key=lambda x: x[1], reverse=True)[:self.beam_width]
                continue
            
            # Visemeに変換して候補を検索（全バリアント）
            variant_candidates = {}
            for phonemes in phonemes_list:
                visemes = self.phonemes_to_visemes(phonemes)
                found = self.find_matching_words(visemes)
                for w, s in found:
                    if (w not in variant_candidates) or (s > variant_candidates[w]):
                        variant_candidates[w] = s
            candidates = sorted(variant_candidates.items(), key=lambda x: x[1], reverse=True)
            logger.info(f"Found {len(candidates)} candidates for '{word}'")
            
            # 新しいビームを生成
            new_beam = []
            for seq, score in beam:
                for cand, _ in candidates[:self.beam_width]:  # 各候補についても上位N個まで
                    new_seq = seq + [cand]
                    new_score = self.calculate_sequence_score(new_seq)
                    new_beam.append((new_seq, new_score))
            
            # 上位N個を保持
            beam = sorted(new_beam, key=lambda x: x[1], reverse=True)[:self.beam_width]
            logger.info(f"Beam size after processing word {i+1}/{len(words)}: {len(beam)}")
        
        # 最終結果を生成（重複を除去）
        seen = set()
        final_results = []
        for seq, score in beam:
            sentence = ' '.join(seq)
            if sentence not in seen:
                final_results.append((sentence, score))
                seen.add(sentence)
        
        logger.info(f"\nFinal unique results: {len(final_results)}")
        return final_results

def test_processor():
    """プロセッサーのテスト"""
    processor = BeamSearchVisemeProcessor(beam_width=15, mapping_file="mappings/viseme_mapping_optimized.json")
    
    # テストケース
    test_sentences = [
        "hello world",
        "welcome to computer",
        "artificial intelligence technology",
        "take me to tech world",
        "this is a very long sentence to test normalization",
        "short test"
    ]
    
    for sentence in test_sentences:
        results = processor.process_sentence(sentence)
        logger.info("\nTop 10 results:")
        for sentence, score in results[:10]:
            logger.info(f"- {sentence} (score: {score:.4f})")

if __name__ == "__main__":
    test_processor() 
