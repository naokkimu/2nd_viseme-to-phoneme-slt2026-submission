import json
import logging
from typing import List, Dict, Tuple, Set
import editdistance
from datetime import datetime
import os
import re
import numpy as np
from nltk import distance
import matplotlib.pyplot as plt
import seaborn as sns
import hashlib

# ロギング設定
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 実験設定
EXPERIMENT_CONFIG = {
    'beam_width': 30,
    'mapping_file': 'mappings/viseme_mapping.json',
    'test_file': 'test_sentences.json',
    'n_best': 5
}

def normalize_text(text: str) -> str:
    """テキストの正規化を行う
    - 小文字化
    - 句読点の削除
    - 余分な空白の削除
    """
    # 小文字化
    text = text.lower()
    # 句読点と記号の削除 (アポストロフィは保持)
    text = re.sub(r'[^\w\s\']', '', text)
    # 余分な空白の削除
    text = ' '.join(text.split())
    return text

class VisemeEvaluator:
    def __init__(self, beam_processor, test_file: str = None, dump_nbest: str = None, dump_nbest_only: bool = False):
        self.beam_processor = beam_processor
        self.test_data = self.load_test_data(test_file)
        self.confusion_matrix = {}
        self.dump_nbest = dump_nbest
        self.dump_nbest_only = bool(dump_nbest_only)
    
    def load_test_data(self, test_file: str = None) -> List[Dict]:
        """テストデータの読み込み（uid/source/textが推奨。欠落時は決定論的に補完）"""
        if test_file is None:
            test_file = EXPERIMENT_CONFIG['test_file']
        with open(test_file, 'r') as f:
            data = json.load(f)

        if not isinstance(data, list):
            raise SystemExit("ERROR: test file must be a list of objects with uid/source/text")
        out: List[Dict] = []
        seen_uids = set()
        n_uid_skipped = 0
        for i, item in enumerate(data):
            if not isinstance(item, dict):
                raise SystemExit(f"ERROR: test item {i} is not an object")
            text = item.get('text')
            if text is None:
                raise SystemExit(f"ERROR: test item {i} missing text")
            uid = item.get('uid')
            source = item.get('source')
            # Backward-compatible fallback: older public subsets may store only {text}.
            # We generate a stable uid from the text, and set a default source.
            if uid is None:
                h = hashlib.sha256(str(text).encode('utf-8')).hexdigest()[:16]
                uid = f"auto_{h}"
                logging.warning(f"test item {i} missing uid; generated uid={uid}")
            if source is None:
                source = "UNKNOWN"
                logging.warning(f"test item {i} missing source; defaulted to source={source}")
            uid = str(uid)
            if uid in seen_uids:
                n_uid_skipped += 1
                logging.warning(f"duplicate uid in test set; skipping later item {i} (uid={uid})")
                continue
            seen_uids.add(uid)
            out.append({'uid': uid, 'source': str(source), 'text': str(text)})
        if n_uid_skipped > 0:
            logging.warning(f"load_test_data: skipped {n_uid_skipped} duplicate-uid items (kept n={len(out)})")
        return out
    
    def calculate_per(self, reference: str, hypothesis: str) -> float:
        """Phoneme Error Rate (PER)の計算"""
        # 単語を音素列に変換
        ref_phonemes = []
        for word in normalize_text(reference).split():
            phonemes = self.beam_processor.word_to_phonemes(word)
            if phonemes:
                # 数値インデックスを除去して音素を追加
                ref_phonemes.extend([p.strip("0123456789") for p in phonemes[0]])
        
        hyp_phonemes = []
        for word in normalize_text(hypothesis).split():
            phonemes = self.beam_processor.word_to_phonemes(word)
            if phonemes:
                # 数値インデックスを除去して音素を追加
                hyp_phonemes.extend([p.strip("0123456789") for p in phonemes[0]])
        
        if not ref_phonemes:
            return 1.0
        
        distance_val = distance.edit_distance(ref_phonemes, hyp_phonemes)
        return distance_val / len(ref_phonemes)
    
    def calculate_cer(self, reference: str, hypothesis: str) -> float:
        """Character Error Rate (CER)の計算"""
        # テキストを正規化
        reference = normalize_text(reference)
        hypothesis = normalize_text(hypothesis)
        
        if not reference:
            return 1.0
        
        distance_val = distance.edit_distance(reference, hypothesis)
        return distance_val / len(reference)
    
    def calculate_wer(self, reference: str, hypothesis: str) -> float:
        """Word Error Rate (WER)の計算"""
        # テキストを正規化
        reference = normalize_text(reference)
        hypothesis = normalize_text(hypothesis)
        
        ref_words = reference.split()
        hyp_words = hypothesis.split()
        
        if not ref_words:
            return 1.0
        
        distance_val = distance.edit_distance(ref_words, hyp_words)
        return distance_val / len(ref_words)
    
    def evaluate(self) -> Dict:
        """評価の実行"""
        # Fast path: n-best dump only (used for paper tables / merged n-best generation).
        # This avoids PER/CER/WER, confusion matrices, plotting, and verbose per-rank logs.
        if self.dump_nbest and self.dump_nbest_only:
            nbest_dump_records = []
            n = len(self.test_data)
            for idx, test_case in enumerate(self.test_data, 1):
                uid = test_case['uid']
                src = test_case['source']
                text = test_case['text']
                if idx == 1 or (idx % 50) == 0 or idx == n:
                    logger.info(f"[dump_nbest_only] {idx}/{n}")
                beam_results = self.beam_processor.process_sentence(text)
                nbest_dump_records.append({
                    'uid': uid,
                    'source': src,
                    'original': text,
                    'candidates': [{ 'text': s, 'score': float(sc) } for s, sc in beam_results],
                })

            os.makedirs(os.path.dirname(self.dump_nbest), exist_ok=True)
            with open(self.dump_nbest, 'w') as f:
                json.dump(nbest_dump_records, f, ensure_ascii=False, indent=2)
            logger.info(f"n-best candidates dumped to {self.dump_nbest} (n={len(nbest_dump_records)})")
            return {"n": len(nbest_dump_records), "dump_nbest": self.dump_nbest, "dump_nbest_only": True}

        results = {
            'test_cases': [],
            'average_metrics': {},
            'oracle_metrics': {},
            'confusion_matrix': None
        }
        
        all_references = []
        all_hypotheses = []
        
        # 実験ディレクトリのパスを作成
        exp_dir = os.path.join('experiments', 
                             os.path.basename(EXPERIMENT_CONFIG['mapping_file']).split('.')[0])
        os.makedirs(exp_dir, exist_ok=True)
        
        # タイムスタンプを含むサブディレクトリを作成
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        result_dir = os.path.join(exp_dir, f'beam{EXPERIMENT_CONFIG["beam_width"]}_{timestamp}')
        os.makedirs(result_dir, exist_ok=True)
        
        nbest_dump_records = []

        for test_case in self.test_data:
            uid = test_case['uid']
            src = test_case['source']
            logger.info(f"\nProcessing: {test_case['text']}")
            
            # ビームサーチの実行
            beam_results = self.beam_processor.process_sentence(test_case['text'])
            
            # 各仮説の評価
            hypotheses = []
            for sentence, score in beam_results:
                per = self.calculate_per(test_case['text'], sentence)
                cer = self.calculate_cer(test_case['text'], sentence)
                wer = self.calculate_wer(test_case['text'], sentence)
                
                hypotheses.append({
                    'text': sentence,
                    'score': score,
                    'per': per,
                    'cer': cer,
                    'wer': wer
                })
            
            # 最良の仮説を記録
            best_hyp = hypotheses[0]
            logger.info(f"\nRank 1 (score: {best_hyp['score']:.4f}):")
            logger.info(f"Hypothesis: {best_hyp['text']}")
            logger.info(f"PER: {best_hyp['per']:.4f}, CER: {best_hyp['cer']:.4f}, WER: {best_hyp['wer']:.4f}")
            
            # 上位5件の仮説を表示
            for rank, hyp in enumerate(hypotheses[:5], 1):
                logger.info(f"\nRank {rank} (score: {hyp['score']:.4f}):")
                logger.info(f"Hypothesis: {hyp['text']}")
                logger.info(f"PER: {hyp['per']:.4f}, CER: {hyp['cer']:.4f}, WER: {hyp['wer']:.4f}")
            
            # 混同行列用のデータを収集
            all_references.append(test_case['text'])
            all_hypotheses.append(best_hyp['text'])
            
            # テストケースの結果を記録
            results['test_cases'].append({
                'uid': uid,
                'source': src,
                'reference': test_case['text'],
                'hypotheses': hypotheses
            })

            # n-bestダンプを収集（必要時）
            if self.dump_nbest:
                nbest_dump_records.append({
                    'uid': uid,
                    'source': src,
                    'original': test_case['text'],
                    'candidates': [
                        { 'text': s, 'score': float(sc) } for s, sc in beam_results
                    ]
                })
        
        # 平均メトリクスの計算
        avg_per = np.mean([case['hypotheses'][0]['per'] for case in results['test_cases']])
        avg_cer = np.mean([case['hypotheses'][0]['cer'] for case in results['test_cases']])
        avg_wer = np.mean([case['hypotheses'][0]['wer'] for case in results['test_cases']])
        
        logger.info("\nEvaluation Results (Best Hypothesis):")
        logger.info(f"Average PER: {avg_per:.4f}")
        logger.info(f"Average CER: {avg_cer:.4f}")
        logger.info(f"Average WER: {avg_wer:.4f}")
        
        results['average_metrics'] = {
            'per': avg_per,
            'cer': avg_cer,
            'wer': avg_wer
        }
        
        # Oracle性能の計算
        oracle_per = np.mean([min(h['per'] for h in case['hypotheses']) 
                            for case in results['test_cases']])
        oracle_cer = np.mean([min(h['cer'] for h in case['hypotheses'])
                            for case in results['test_cases']])
        oracle_wer = np.mean([min(h['wer'] for h in case['hypotheses'])
                            for case in results['test_cases']])
        
        logger.info("\nOracle Performance (Best possible from N-best):")
        logger.info(f"Oracle PER: {oracle_per:.4f}")
        logger.info(f"Oracle CER: {oracle_cer:.4f}")
        logger.info(f"Oracle WER: {oracle_wer:.4f}")
        
        results['oracle_metrics'] = {
            'per': oracle_per,
            'cer': oracle_cer,
            'wer': oracle_wer
        }
        
        # 混同行列の作成とプロット
        confusion_matrix, phoneme_set = self.create_confusion_matrix(all_references, all_hypotheses)
        
        # 混同行列のプロット
        matrix_title = f'confusion_matrix_(beam_width_{EXPERIMENT_CONFIG["beam_width"]})'
        self.plot_confusion_matrix(confusion_matrix, phoneme_set, matrix_title)
        
        # 上位の音素混同パターンを表示
        logger.info("\nTop Phoneme Confusions:")
        sorted_confusions = sorted(confusion_matrix.items(), key=lambda x: x[1], reverse=True)
        for (ref_p, hyp_p), count in sorted_confusions[:10]:
            logger.info(f"{ref_p} -> {hyp_p}: {count} times")
        
        # 結果をJSONファイルとして保存
        result_file = os.path.join(result_dir, 'results.json')
        with open(result_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"\nDetailed results saved to {result_file}")

        # n-bestを保存（必要時）
        if self.dump_nbest and nbest_dump_records:
            os.makedirs(os.path.dirname(self.dump_nbest), exist_ok=True)
            with open(self.dump_nbest, 'w') as f:
                json.dump(nbest_dump_records, f, ensure_ascii=False, indent=2)
            logger.info(f"n-best candidates dumped to {self.dump_nbest}")
        
        return results
    
    def create_confusion_matrix(self, references: List[str], hypotheses: List[str]) -> Tuple[Dict[Tuple[str, str], int], Set[str]]:
        """混同行列の作成"""
        confusion_matrix = {}
        phoneme_set = set()
        
        for ref, hyp in zip(references, hypotheses):
            # 参照とシステム出力の音素列を取得
            ref_phonemes = []
            for word in normalize_text(ref).split():
                phonemes = self.beam_processor.word_to_phonemes(word)
                if phonemes:
                    # 数値インデックスを除去して音素を追加
                    ref_phonemes.extend([p.strip("0123456789") for p in phonemes[0]])
            
            hyp_phonemes = []
            for word in normalize_text(hyp).split():
                phonemes = self.beam_processor.word_to_phonemes(word)
                if phonemes:
                    # 数値インデックスを除去して音素を追加
                    hyp_phonemes.extend([p.strip("0123456789") for p in phonemes[0]])
            
            # 音素セットを更新
            phoneme_set.update(ref_phonemes)
            phoneme_set.update(hyp_phonemes)
            
            # レーベンシュタイン距離のアラインメント
            matrix = [[0] * (len(hyp_phonemes) + 1) for _ in range(len(ref_phonemes) + 1)]
            for i in range(len(ref_phonemes) + 1):
                matrix[i][0] = i
            for j in range(len(hyp_phonemes) + 1):
                matrix[0][j] = j
            
            for i in range(1, len(ref_phonemes) + 1):
                for j in range(1, len(hyp_phonemes) + 1):
                    if ref_phonemes[i-1] == hyp_phonemes[j-1]:
                        matrix[i][j] = matrix[i-1][j-1]
                    else:
                        matrix[i][j] = min(matrix[i-1][j], matrix[i][j-1], matrix[i-1][j-1]) + 1
                        
                        if matrix[i][j] == matrix[i-1][j-1] + 1:
                            pair = (ref_phonemes[i-1], hyp_phonemes[j-1])
                            confusion_matrix[pair] = confusion_matrix.get(pair, 0) + 1
        
        return confusion_matrix, phoneme_set
    
    def plot_confusion_matrix(self, confusion_matrix: Dict[Tuple[str, str], int], phoneme_set: Set[str], title: str):
        """混同行列のプロット"""
        # 音素のリストを作成（ソート済み）
        phonemes = sorted(list(phoneme_set))
        n = len(phonemes)
        
        # インデックスマッピングを作成
        phoneme_to_idx = {p: i for i, p in enumerate(phonemes)}
        
        # numpy行列を作成
        matrix = np.zeros((n, n), dtype=int)
        for (ref_p, hyp_p), count in confusion_matrix.items():
            if ref_p in phoneme_to_idx and hyp_p in phoneme_to_idx:
                ref_idx = phoneme_to_idx[ref_p]
                hyp_idx = phoneme_to_idx[hyp_p]
                matrix[ref_idx][hyp_idx] = count
        
        # プロットの作成
        plt.figure(figsize=(12, 10))
        sns.heatmap(matrix, annot=True, fmt='d', cmap='YlOrRd',
                   xticklabels=phonemes, yticklabels=phonemes)
        plt.title(title)
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        # 結果を保存
        plt.savefig(title.replace(' ', '_') + '.png')
        plt.close()

if __name__ == '__main__':
    import argparse
    from beam_search_viseme import BeamSearchVisemeProcessor
    
    parser = argparse.ArgumentParser(description='Evaluate viseme-to-phoneme conversion')
    parser.add_argument('--decoder', type=str, default='beam', choices=['beam', 'exact_topk'],
                      help='Decoder mode: beam (default) or exact_topk (TN-Keyboard-style Top-K enumeration)')
    parser.add_argument('--mapping-file', type=str, default='mappings/viseme_mapping.json',
                      help='Path to the viseme mapping file')
    parser.add_argument('--beam-width', type=int, default=30,
                      help='Beam width for beam search')
    parser.add_argument('--test-file', type=str, default='test_sentences.json',
                      help='Path to the test sentences file')
    parser.add_argument('--len-pen', type=float, default=0.0,
                      help='Length penalty/normalization added per token')
    parser.add_argument('--dump_nbest', type=str, default=None,
                      help='If set, dump per-sentence n-best candidates to this JSON file')
    parser.add_argument('--dump_nbest_only', action='store_true',
                      help='If set with --dump_nbest, run a fast n-best-only path (no metrics/plots/verbose ranks).')
    # Exact Top-K knobs (only used when --decoder exact_topk)
    parser.add_argument('--exact_topk_K_eval', type=int, default=None,
                      help='K_eval for exact_topk (default: use --beam-width)')
    parser.add_argument('--exact_topk_K_cap', type=int, default=20000,
                      help='K_cap safety valve for exact_topk')
    parser.add_argument('--exact_topk_max_candidates_per_word', type=int, default=200,
                      help='Per-position candidate cap for exact_topk')
    
    args = parser.parse_args()
    
    # 設定を更新
    EXPERIMENT_CONFIG.update({
        'mapping_file': args.mapping_file,
        'beam_width': args.beam_width,
        'test_file': args.test_file
    })
    
    # ビーム探索プロセッサの初期化
    beam_processor = BeamSearchVisemeProcessor(
        mapping_file=EXPERIMENT_CONFIG['mapping_file'],
        beam_width=EXPERIMENT_CONFIG['beam_width'],
        length_penalty=args.len_pen,
        decode_mode=args.decoder,
        exact_topk_K_eval=args.exact_topk_K_eval,
        exact_topk_K_cap=args.exact_topk_K_cap,
        exact_topk_max_candidates_per_word=args.exact_topk_max_candidates_per_word,
    )

    # When dumping n-best (especially dump-only), silence internal logs for speed.
    # WARNING logs can be extremely chatty (e.g., OOV tokens), so we suppress them aggressively.
    if args.dump_nbest:
        logging.getLogger("beam_search_viseme").setLevel(
            logging.ERROR if args.dump_nbest_only else logging.WARNING
        )
    
    # 評価の実行
    evaluator = VisemeEvaluator(
        beam_processor,
        EXPERIMENT_CONFIG['test_file'],
        dump_nbest=args.dump_nbest,
        dump_nbest_only=args.dump_nbest_only,
    )
    evaluator.evaluate() 
