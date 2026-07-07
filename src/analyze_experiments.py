#!/usr/bin/env python3
import os
import json
import glob
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
import numpy as np
from datetime import datetime

class ExperimentAnalyzer:
    def __init__(self, experiments_dir: str = 'experiments'):
        self.experiments_dir = experiments_dir
        self.results = self._load_all_results()
        self.detailed_results = self._load_detailed_results()
    
    def _load_all_results(self) -> List[Dict]:
        """全ての実験結果を読み込む"""
        results = []
        
        # 実験ディレクトリを探索
        for mapping_dir in glob.glob(f'{self.experiments_dir}/*/'):
            mapping_name = os.path.basename(os.path.dirname(mapping_dir))
            
            # 各ビーム幅の実験結果を読み込む
            for exp_dir in glob.glob(f'{mapping_dir}/beam*_*/'):
                result_file = os.path.join(exp_dir, 'results.json')
                if os.path.exists(result_file):
                    with open(result_file, 'r') as f:
                        data = json.load(f)
                        # 実験設定と結果を結合
                        result = {
                            'mapping_name': mapping_name,
                            'beam_width': data['config']['beam_width'],
                            'num_samples': data['summary']['num_samples'],
                            'per': data['summary']['averages']['per'] * 100,
                            'cer': data['summary']['averages']['cer'] * 100,
                            'wer': data['summary']['averages']['wer'] * 100,
                            'oracle_per': data['summary']['oracle_averages']['per'] * 100,
                            'oracle_cer': data['summary']['oracle_averages']['cer'] * 100,
                            'oracle_wer': data['summary']['oracle_averages']['wer'] * 100,
                            'timestamp': data['summary']['timestamp']
                        }
                        results.append(result)
        
        return results
    
    def _load_detailed_results(self) -> List[Dict]:
        """N-bestリストを含む詳細な実験結果を読み込む"""
        detailed_results = []
        
        for mapping_dir in glob.glob(f'{self.experiments_dir}/*/'):
            mapping_name = os.path.basename(os.path.dirname(mapping_dir))
            
            for exp_dir in glob.glob(f'{mapping_dir}/beam*_*/'):
                result_file = os.path.join(exp_dir, 'results.json')
                if os.path.exists(result_file):
                    with open(result_file, 'r') as f:
                        data = json.load(f)
                        beam_width = data['config']['beam_width']
                        
                        # 各テストケースのN-best結果を分析
                        for test_case in data['test_cases']:
                            reference = test_case['reference']
                            for nbest_result in test_case['nbest_results']:
                                result = {
                                    'mapping_name': mapping_name,
                                    'beam_width': beam_width,
                                    'reference': reference,
                                    'rank': nbest_result['rank'],
                                    'hypothesis': nbest_result['hypothesis'],
                                    'score': nbest_result['score'],
                                    'per': nbest_result['metrics']['per'] * 100,
                                    'cer': nbest_result['metrics']['cer'] * 100,
                                    'wer': nbest_result['metrics']['wer'] * 100
                                }
                                detailed_results.append(result)
        
        return detailed_results
    
    def create_summary_table(self) -> pd.DataFrame:
        """実験結果のサマリーテーブルを作成"""
        df = pd.DataFrame(self.results)
        df = df.sort_values(['mapping_name', 'beam_width'])
        return df
    
    def plot_beam_width_comparison(self, metric: str = 'wer'):
        """ビーム幅による性能比較をプロット"""
        df = pd.DataFrame(self.results)
        
        plt.figure(figsize=(12, 6))
        sns.barplot(data=df, x='mapping_name', y=metric, hue='beam_width')
        plt.title(f'{metric.upper()} vs Beam Width')
        plt.xlabel('Mapping Configuration')
        plt.ylabel(f'{metric.upper()} (%)')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(f'experiments/beam_width_comparison_{metric}.png')
        plt.close()
    
    def plot_metrics_comparison(self):
        """異なる評価指標の比較をプロット"""
        df = pd.DataFrame(self.results)
        metrics = ['per', 'cer', 'wer']
        
        for beam_width in df['beam_width'].unique():
            beam_df = df[df['beam_width'] == beam_width]
            
            plt.figure(figsize=(12, 6))
            for metric in metrics:
                plt.plot(beam_df['mapping_name'], beam_df[metric], 
                        marker='o', label=metric.upper())
            
            plt.title(f'Metrics Comparison (Beam Width = {beam_width})')
            plt.xlabel('Mapping Configuration')
            plt.ylabel('Error Rate (%)')
            plt.legend()
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig(f'experiments/metrics_comparison_beam{beam_width}.png')
            plt.close()
    
    def plot_oracle_comparison(self):
        """Oracle能との比較をプロット"""
        df = pd.DataFrame(self.results)
        
        plt.figure(figsize=(12, 6))
        for beam_width in df['beam_width'].unique():
            beam_df = df[df['beam_width'] == beam_width]
            plt.plot(beam_df['mapping_name'], beam_df['wer'], 
                    marker='o', linestyle='-', label=f'WER (Beam={beam_width})')
            plt.plot(beam_df['mapping_name'], beam_df['oracle_wer'], 
                    marker='s', linestyle='--', label=f'Oracle WER (Beam={beam_width})')
        
        plt.title('WER vs Oracle WER')
        plt.xlabel('Mapping Configuration')
        plt.ylabel('Error Rate (%)')
        plt.legend()
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('experiments/oracle_comparison.png')
        plt.close()
    
    def create_latex_table(self) -> str:
        """LaTeX形式のテーブルを生成"""
        df = self.create_summary_table()
        latex_table = "\\begin{table}[h]\n\\centering\n"
        latex_table += "\\caption{Experiment Results}\n"
        latex_table += "\\begin{tabular}{lcccccc}\n"
        latex_table += "\\hline\n"
        latex_table += "Mapping & Beam & PER (\\%) & CER (\\%) & WER (\\%) & Oracle WER (\\%) & Samples \\\\\n"
        latex_table += "\\hline\n"
        
        for _, row in df.iterrows():
            latex_table += f"{row['mapping_name']} & {row['beam_width']} & "
            latex_table += f"{row['per']:.2f} & {row['cer']:.2f} & {row['wer']:.2f} & "
            latex_table += f"{row['oracle_wer']:.2f} & {row['num_samples']} \\\\\n"
        
        latex_table += "\\hline\n"
        latex_table += "\\end{tabular}\n"
        latex_table += "\\end{table}"
        
        return latex_table
    
    def analyze_nbest_distribution(self):
        """N-bestリストの分布を分析"""
        df = pd.DataFrame(self.detailed_results)
        
        # ランク別の平均性能
        rank_performance = df.groupby('rank')[['per', 'cer', 'wer']].mean()
        
        # ランク別の性能プロット
        plt.figure(figsize=(12, 6))
        for metric in ['per', 'cer', 'wer']:
            plt.plot(rank_performance.index, rank_performance[metric], 
                    marker='o', label=metric.upper())
        
        plt.title('Error Rates by N-best Rank')
        plt.xlabel('Rank')
        plt.ylabel('Error Rate (%)')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('experiments/nbest_rank_performance.png')
        plt.close()
        
        # スコアと実際の性能の相関
        plt.figure(figsize=(12, 6))
        plt.scatter(df['score'], df['wer'], alpha=0.5)
        plt.title('Beam Search Score vs WER')
        plt.xlabel('Beam Search Score')
        plt.ylabel('WER (%)')
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('experiments/score_vs_wer.png')
        plt.close()
        
        # N-best候補の多様性分析
        diversity_stats = self._analyze_nbest_diversity()
        
        return {
            'rank_performance': rank_performance,
            'diversity_stats': diversity_stats
        }
    
    def _analyze_nbest_diversity(self) -> Dict:
        """N-best候補の多様性を分析"""
        df = pd.DataFrame(self.detailed_results)
        stats = {}
        
        # マッピング設定とビーム幅ごとの分析
        for mapping in df['mapping_name'].unique():
            for beam in df['beam_width'].unique():
                subset = df[
                    (df['mapping_name'] == mapping) & 
                    (df['beam_width'] == beam)
                ]
                
                # 各テストケースのN-best候補の類似度を計算
                similarities = []
                for ref in subset['reference'].unique():
                    hypotheses = subset[subset['reference'] == ref]['hypothesis'].tolist()
                    if len(hypotheses) > 1:
                        # 隣接する候補間の編集距離を計算
                        for i in range(len(hypotheses)-1):
                            similarity = 1.0 - self._normalized_edit_distance(
                                hypotheses[i], hypotheses[i+1]
                            )
                            similarities.append(similarity)
                
                if similarities:
                    stats[f"{mapping}_beam{beam}"] = {
                        'mean_similarity': np.mean(similarities),
                        'std_similarity': np.std(similarities),
                        'unique_ratio': len(set(subset['hypothesis'])) / len(subset)
                    }
        
        return stats
    
    def _normalized_edit_distance(self, s1: str, s2: str) -> float:
        """正規化された編集距離を計算"""
        from nltk.metrics import distance
        max_len = max(len(s1), len(s2))
        if max_len == 0:
            return 0.0
        return distance.edit_distance(s1, s2) / max_len
    
    def analyze(self):
        """すべての分析を実行"""
        # 基本的な分析
        df = self.create_summary_table()
        print("\nExperiment Summary:")
        print(df.to_string(index=False))
        
        # 結果をCSVとして保存
        df.to_csv('experiments/summary.csv', index=False)
        
        # 様々な図を生成
        self.plot_beam_width_comparison('wer')
        self.plot_beam_width_comparison('per')
        self.plot_beam_width_comparison('cer')
        self.plot_metrics_comparison()
        self.plot_oracle_comparison()
        
        # N-bestリストの分析
        nbest_analysis = self.analyze_nbest_distribution()
        
        # 分析結果をJSONとして保存
        with open('experiments/nbest_analysis.json', 'w') as f:
            json.dump({
                'rank_performance': nbest_analysis['rank_performance'].to_dict(),
                'diversity_stats': nbest_analysis['diversity_stats']
            }, f, indent=2)
        
        # LaTeXテーブルを生成
        latex_table = self.create_latex_table()
        with open('experiments/summary_table.tex', 'w') as f:
            f.write(latex_table)
        
        print("\nN-best Analysis Summary:")
        print("\nRank Performance:")
        print(nbest_analysis['rank_performance'])
        print("\nDiversity Statistics:")
        for config, stats in nbest_analysis['diversity_stats'].items():
            print(f"\n{config}:")
            for metric, value in stats.items():
                print(f"  {metric}: {value:.4f}")
        
        print("\nAnalysis completed. Results saved in experiments/ directory.")

def main():
    analyzer = ExperimentAnalyzer()
    analyzer.analyze()

if __name__ == '__main__':
    main() 