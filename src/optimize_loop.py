import json
import os
import logging
import subprocess
from datetime import datetime
from typing import Dict, List, Tuple
import shutil
from optimize_mapping import MappingOptimizer

# ログ設定を更新
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('optimization.log')
    ]
)
logger = logging.getLogger(__name__)

class MappingReducer:
    def __init__(self, base_mapping_file: str):
        self.base_mapping_file = base_mapping_file
        self.current_mapping = self._load_mapping(base_mapping_file)
    
    def _load_mapping(self, mapping_file: str) -> Dict:
        """マッピングファイルを読み込む"""
        with open(mapping_file, 'r') as f:
            return json.load(f)
    
    def _save_mapping(self, mapping: Dict, filename: str):
        """マッピングをファイルに保存"""
        with open(filename, 'w') as f:
            json.dump(mapping, f, indent=4)
    
    def _count_groups(self, mapping: Dict) -> Tuple[int, int]:
        """子音と母音のグループ数をカウント"""
        consonant_groups = len(mapping['consonants'])
        vowel_groups = len(mapping['vowels'])
        return consonant_groups, vowel_groups
    
    def _merge_groups(self, mapping: Dict, category: str, group1_idx: int, group2_idx: int) -> Dict:
        """指定された2つのグループをマージ"""
        new_mapping = {
            'consonants': mapping['consonants'].copy(),
            'vowels': mapping['vowels'].copy()
        }
        
        groups = mapping[category]
        group_items = list(groups.items())
        
        # マージするグループを取得
        _, group1_phonemes = group_items[group1_idx]
        _, group2_phonemes = group_items[group2_idx]
        
        # 新しいマッピングを作成
        new_groups = {}
        merged_group = sorted(group1_phonemes + group2_phonemes)
        
        # マージしないグループを追加
        current_idx = 1
        for i, (_, phonemes) in enumerate(group_items):
            if i not in [group1_idx, group2_idx]:
                new_groups[f'group_{current_idx}'] = phonemes
                current_idx += 1
        
        # マージしたグループを追加
        new_groups[f'group_{current_idx}'] = merged_group
        
        new_mapping[category] = new_groups
        return new_mapping
    
    def generate_merge_candidates(self) -> List[Dict]:
        """可能なすべてのグループのマージパターンを生成"""
        candidates = []
        
        # 子音グループと母音グループそれぞれでマージを試す
        for category in ['consonants', 'vowels']:
            groups = self.current_mapping[category]
            n_groups = len(groups)
            
            # すべての可能な組み合わせを試す
            for i in range(n_groups):
                for j in range(i + 1, n_groups):
                    merged_mapping = self._merge_groups(self.current_mapping, category, i, j)
                    candidates.append(merged_mapping)
        
        return candidates

def evaluate_mapping(mapping_file: str) -> float:
    """マッピングを評価してPERを取得"""
    print(f"Evaluating mapping file: {mapping_file}")
    cmd = [
        'python', '-u',
        'test_evaluation.py',
        '--mapping-file', mapping_file,
        '--beam-width', '30'
    ]
    
    # 評価を実行
    process = subprocess.run(cmd, capture_output=True, text=True)
    
    if process.returncode != 0:
        print(f"Command failed with error: {process.stderr}")
        return float('inf')
    
    # マッピングファイル名からベース名を取得
    mapping_base = os.path.splitext(os.path.basename(mapping_file))[0]
    
    # 結果ファイルを探索
    results_file = None
    exp_dir = os.path.join('experiments', mapping_base)
    if os.path.exists(exp_dir):
        # 最新のディレクトリを探す
        subdirs = [os.path.join(exp_dir, d) for d in os.listdir(exp_dir)]
        if subdirs:
            latest_dir = max(subdirs, key=os.path.getmtime)
            results_file = os.path.join(latest_dir, 'results.json')
    
    if not results_file or not os.path.exists(results_file):
        print("Results file not found")
        return float('inf')
    
    # 結果ファイルからPERを読み込
    try:
        with open(results_file, 'r') as f:
            results = json.load(f)
            per = results['average_metrics']['per']
            print(f"Found PER: {per}")
            return per
    except Exception as e:
        print(f"Error reading results file: {e}")
        return float('inf')

def main():
    print("Starting optimization loop...")
    base_mapping = 'mappings/best_mapping.json'
    results_dir = 'optimization_results'
    os.makedirs(results_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # 初期PERを評価
    initial_per = evaluate_mapping(base_mapping)
    print(f"Initial PER: {initial_per:.4f}")
    
    current_mapping = f"{results_dir}/mapping_{timestamp}.json"
    shutil.copy2(base_mapping, current_mapping)
    
    reducer = MappingReducer(current_mapping)
    best_per = initial_per
    best_mapping_file = base_mapping
    iteration = 0
    
    while True:
        iteration += 1
        print(f"\nIteration {iteration}")
        
        # すべての可能なマージパターンを生成
        print("Generating merge candidates...")
        candidates = reducer.generate_merge_candidates()
        print(f"Generated {len(candidates)} candidates")
        
        # 各候補を評価
        best_candidate = None
        best_candidate_per = float('inf')
        
        for i, candidate in enumerate(candidates, 1):
            print(f"\nTrying candidate {i}/{len(candidates)}...")
            candidate_file = f"{results_dir}/candidate_{timestamp}_{iteration}_{i}.json"
            reducer._save_mapping(candidate, candidate_file)
            
            candidate_per = evaluate_mapping(candidate_file)
            print(f"Candidate PER: {candidate_per:.4f}")
            
            if candidate_per < best_candidate_per:
                best_candidate_per = candidate_per
                best_candidate = candidate
                print(f"New best candidate PER: {best_candidate_per:.4f}")
        
        # 最良の候補が現在のベストPERより悪く、かつ0.1を超える場合は停止
        if best_candidate_per > 0.1 and best_candidate_per >= best_per:
            print("\nNo better candidates found. Stopping reduction.")
            break
        
        # 最良の候補で最適化を実行
        print("\nOptimizing best candidate...")
        best_candidate_file = f"{results_dir}/best_candidate_{timestamp}_{iteration}.json"
        reducer._save_mapping(best_candidate, best_candidate_file)
        
        # 最適化結果を保存するファイル
        optimized_file = f"{results_dir}/optimized_{timestamp}_{iteration}.json"
        
        # 最良の候補を最適化
        optimizer = MappingOptimizer(best_candidate_file, num_iterations=5)
        optimizer.optimize()
        
        # 最適化されたマッピングを新しいファイルにコピー
        shutil.copy2('mappings/best_mapping.json', optimized_file)
        
        # 最適化後のマッピングを評価
        optimized_per = evaluate_mapping(optimized_file)
        print(f"PER after optimization: {optimized_per:.4f}")
        
        if optimized_per > 0.1 and optimized_per >= best_per:
            print("No improvement after optimization. Stopping.")
            break
        
        # 最適化結果を次のイテレーションの入力として使用
        current_mapping = f"{results_dir}/mapping_{timestamp}_{iteration}.json"
        shutil.copy2(optimized_file, current_mapping)
        reducer = MappingReducer(current_mapping)
        
        if optimized_per < best_per:
            best_per = optimized_per
            best_mapping_file = optimized_file
            print(f"New best PER: {best_per:.4f}")
        else:
            print(f"No improvement (best: {best_per:.4f}, current: {optimized_per:.4f})")
    
    print(f"\nOptimization loop completed.")
    print(f"Initial PER: {initial_per:.4f}")
    print(f"Final best PER: {best_per:.4f}")
    print(f"Best mapping file: {best_mapping_file}")
    
    # グループ数の変化を表示
    initial_reducer = MappingReducer(base_mapping)
    final_reducer = MappingReducer(best_mapping_file)
    initial_cons, initial_vowels = initial_reducer._count_groups(initial_reducer.current_mapping)
    final_cons, final_vowels = final_reducer._count_groups(final_reducer.current_mapping)
    
    print(f"\nGroup counts:")
    print(f"Initial - Consonants: {initial_cons}, Vowels: {initial_vowels}")
    print(f"Final   - Consonants: {final_cons}, Vowels: {final_vowels}")
    
    # 最良のマッピングを表示
    print("\nBest mapping structure:")
    best_mapping = final_reducer.current_mapping
    print("\nConsonant groups:")
    for group, phonemes in best_mapping['consonants'].items():
        print(f"{group}: {phonemes}")
    print("\nVowel groups:")
    for group, phonemes in best_mapping['vowels'].items():
        print(f"{group}: {phonemes}")

if __name__ == '__main__':
    main() 