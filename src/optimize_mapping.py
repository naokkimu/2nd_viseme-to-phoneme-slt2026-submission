import json
import logging
import numpy as np
from typing import Dict, List, Set, Tuple
import subprocess
from datetime import datetime
import os
from collections import defaultdict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MappingOptimizer:
    def __init__(self, base_mapping_file: str, num_iterations: int = 10):
        """
        Args:
            base_mapping_file: 初期マッピングファイル
            num_iterations: 最適化の繰り返し回数
        """
        self.base_mapping_file = base_mapping_file
        self.num_iterations = num_iterations
        self.current_mapping = self._load_mapping(base_mapping_file)
        self.best_mapping = None
        self.best_per = float('inf')
        
        # ビーム探索プロセッサの初期化
        from beam_search_viseme import BeamSearchVisemeProcessor
        self.beam_processor = BeamSearchVisemeProcessor(
            mapping_file=base_mapping_file,
            beam_width=30
        )
    
    def _load_mapping(self, mapping_file: str) -> Dict:
        """マッピングファイルを読み込む"""
        with open(mapping_file, 'r') as f:
            return json.load(f)
    
    def _save_mapping(self, mapping: Dict, filename: str):
        """マッピングをファイルに保存"""
        with open(filename, 'w') as f:
            json.dump(mapping, f, indent=4)
    
    def _count_groups(self, mapping: Dict) -> int:
        """グループ数をカウント"""
        return len(mapping['consonants']) + len(mapping['vowels'])
    
    def _get_phonemes_from_mapping(self, mapping: Dict) -> Set[str]:
        """マッピングから全音素を取得"""
        phonemes = set()
        for groups in mapping.values():
            for group in groups.values():
                phonemes.update(group)
        return phonemes

    def _get_phonemes_from_text(self, text: str) -> Set[str]:
        """テキストから音素を抽出"""
        phonemes = set()
        for word in text.lower().split():
            word_phonemes = self.beam_processor.word_to_phonemes(word)
            if word_phonemes:
                # 数値インデックスを除去して音素を追加
                phonemes.update([p.strip("0123456789") for p in word_phonemes[0]])
        return phonemes

    def _analyze_confusion_matrix(self, results_file: str) -> Dict[Tuple[str, str], float]:
        """混��行列を分析し、音素ペアのスコアを計算"""
        with open(results_file, 'r') as f:
            results = json.load(f)
        
        # 混同頻度の集計
        confusion_scores = defaultdict(float)
        for case in results['test_cases']:
            best_hyp = case['hypotheses'][0]
            # PERとWERの重み付き平均でスコアを計算
            score = 0.7 * best_hyp['per'] + 0.3 * best_hyp['wer']
            
            # 音素ペアごとのスコアを更新
            ref_phonemes = self._get_phonemes_from_text(case['reference'])
            hyp_phonemes = self._get_phonemes_from_text(best_hyp['text'])
            
            for ref_p in ref_phonemes:
                for hyp_p in hyp_phonemes:
                    if ref_p != hyp_p:
                        pair = tuple(sorted([ref_p, hyp_p]))
                        confusion_scores[pair] += score
        
        return confusion_scores
    
    def _generate_new_mapping(self, current_mapping: Dict, confusion_scores: Dict[Tuple[str, str], float]) -> Dict:
        """混同スコアに基づいて新しいマッピングを生成"""
        # 現在のグループ数を保持
        target_groups = self._count_groups(current_mapping)
        
        # 全音素を取得
        phonemes = self._get_phonemes_from_mapping(current_mapping)
        
        # 音素間の距離行列を作成
        n = len(phonemes)
        phoneme_list = sorted(list(phonemes))
        phoneme_to_idx = {p: i for i, p in enumerate(phoneme_list)}
        distance_matrix = np.zeros((n, n))
        
        # 混同スコアを距離に変換
        max_score = max(confusion_scores.values()) if confusion_scores else 1.0
        for (p1, p2), score in confusion_scores.items():
            i, j = phoneme_to_idx[p1], phoneme_to_idx[p2]
            # 混同が多いほど距離を大きく
            distance = score / max_score
            distance_matrix[i, j] = distance_matrix[j, i] = distance
        
        # 階層的クラスタリングでグループ化
        from sklearn.cluster import AgglomerativeClustering
        clustering = AgglomerativeClustering(
            n_clusters=target_groups,
            metric='precomputed',
            linkage='complete'
        )
        labels = clustering.fit_predict(distance_matrix)
        
        # 新しいマッピングを作成
        new_mapping = {
            'consonants': {},
            'vowels': {}
        }
        
        # 子音と母音の比率を保持
        n_consonant_groups = len(current_mapping['consonants'])
        consonant_phonemes = set()
        for group in current_mapping['consonants'].values():
            consonant_phonemes.update(group)
        
        # クラスタリング結果をマッピングに変換
        clusters = defaultdict(list)
        for phoneme, label in zip(phoneme_list, labels):
            clusters[label].append(phoneme)
        
        # 子音と母音のグループに分配
        sorted_clusters = sorted(clusters.items(), key=lambda x: len([p for p in x[1] if p in consonant_phonemes]), reverse=True)
        
        for i, (_, group) in enumerate(sorted_clusters):
            if i < n_consonant_groups:
                key = f'group_{i+1}'
                new_mapping['consonants'][key] = sorted(group)
            else:
                key = f'group_{i+1-n_consonant_groups}'
                new_mapping['vowels'][key] = sorted(group)
        
        return new_mapping
    
    def _run_experiment(self, mapping_file: str) -> Tuple[float, str]:
        """実験を実行してPERを取得"""
        cmd = [
            'python', 'test_evaluation.py',
            '--mapping-file', mapping_file,
            '--beam-width', '30'
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            logger.error(f"Experiment failed: {result.stderr}")
            return float('inf'), ''
        
        # マッピングファイル名からベース名を取得
        mapping_base = os.path.splitext(os.path.basename(mapping_file))[0]
        
        # 結果ファイルを探索
        results_file = None
        exp_dir = os.path.join('experiments', mapping_base)
        if os.path.exists(exp_dir):
            for root, _, files in os.walk(exp_dir):
                for file in files:
                    if file == 'results.json':
                        results_file = os.path.join(root, file)
                        if results_file:
                            break
        
        if not results_file:
            logger.error("Results file not found")
            return float('inf'), ''
        
        # 結果を読み込んでPERを取得
        with open(results_file, 'r') as f:
            results = json.load(f)
            per = results['average_metrics']['per']
        
        return per, results_file
    
    def optimize(self):
        """マッピングの最適化を実行"""
        logger.info("Starting mapping optimization...")
        
        for i in range(self.num_iterations):
            logger.info(f"\nIteration {i+1}/{self.num_iterations}")
            
            # 現在のマッピングで実験を実行
            current_file = f'mappings/temp_mapping_{i}.json'
            self._save_mapping(self.current_mapping, current_file)
            
            per, results_file = self._run_experiment(current_file)
            logger.info(f"Current PER: {per:.4f}")
            
            # 最良の結果を更新
            if per < self.best_per:
                self.best_per = per
                self.best_mapping = self.current_mapping.copy()
                logger.info(f"New best PER: {per:.4f}")
            
            # 混同行列を分析
            confusion_scores = self._analyze_confusion_matrix(results_file)
            
            # 新しいマッピングを生成
            self.current_mapping = self._generate_new_mapping(
                self.current_mapping,
                confusion_scores
            )
            
            # 一時ファイルを削除
            os.remove(current_file)
        
        # 最良のマッピングを保存
        best_file = 'mappings/best_mapping.json'
        self._save_mapping(self.best_mapping, best_file)
        logger.info(f"\nOptimization completed. Best PER: {self.best_per:.4f}")
        logger.info(f"Best mapping saved to: {best_file}")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Optimize viseme mapping')
    parser.add_argument('--base-mapping', type=str, default='mappings/viseme_mapping_high_compression.json',
                      help='Base mapping file to start optimization')
    parser.add_argument('--iterations', type=int, default=10,
                      help='Number of optimization iterations')
    
    args = parser.parse_args()
    
    optimizer = MappingOptimizer(args.base_mapping, args.iterations)
    optimizer.optimize() 