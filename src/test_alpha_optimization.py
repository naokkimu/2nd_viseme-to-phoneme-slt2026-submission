#!/usr/bin/env python
"""
LLM再ランキングにおけるα値（LLMとN-gramの重み付けパラメータ）の最適化実験
様々なα値（0.1〜0.9）でテストを実行し、最適なα値を特定する
"""

import json
import os
import logging
import argparse
import matplotlib.pyplot as plt
from beam_search_viseme import BeamSearchVisemeProcessor
from llm_reranking import LLMReranker
from test_improved_reranking import test_reranking

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# スクリプトの場所を取得
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def test_alpha_values(test_sentences, mapping_file, output_dir=None, use_cache=True):
    """
    様々なα値でLLM再ランキングのテストを実行する関数
    
    Args:
        test_sentences: テスト対象の文のリスト
        mapping_file: 使用するマッピングファイルのパス
        output_dir: 結果を保存するディレクトリ
        use_cache: キャッシュを使用するか
    """
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    # テストするα値
    alpha_values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    
    # 結果を格納する辞書
    alpha_results = {}
    
    for alpha in alpha_values:
        logger.info(f"\n{'-'*40}")
        logger.info(f"α値 {alpha} でテスト実行中...")
        logger.info(f"{'-'*40}\n")
        
        # 指定したα値でテスト実行
        results, avg_improvement = test_reranking(
            test_sentences, 
            mapping_file, 
            alpha=alpha, 
            output_dir=output_dir, 
            use_cache=use_cache
        )
        
        # 結果を保存
        alpha_results[alpha] = {
            "avg_improvement": avg_improvement,
            "results": results
        }
        
        logger.info(f"α値 {alpha} の平均改善率: {avg_improvement:.2f}%")
    
    # 結果をファイルに保存
    if output_dir:
        mapping_name = os.path.basename(mapping_file).split('.')[0]
        results_file = os.path.join(output_dir, f"alpha_optimization_{mapping_name}.json")
        with open(results_file, 'w') as f:
            json.dump({
                "alpha_results": {str(k): v for k, v in alpha_results.items()},
                "test_sentences_count": len(test_sentences)
            }, f, indent=2)
        logger.info(f"結果を保存しました: {results_file}")
    
    # グラフを作成して保存
    create_and_save_graph(alpha_results, output_dir, mapping_file)
    
    # 最適なα値を特定
    best_alpha = max(alpha_results.items(), key=lambda x: x[1]["avg_improvement"])[0]
    logger.info(f"\n最適なα値: {best_alpha} (平均改善率: {alpha_results[best_alpha]['avg_improvement']:.2f}%)")
    
    return alpha_results, best_alpha

def create_and_save_graph(alpha_results, output_dir, mapping_file):
    """
    α値と平均改善率のグラフを作成して保存
    
    Args:
        alpha_results: α値ごとの結果
        output_dir: 保存先ディレクトリ
        mapping_file: マッピングファイル名（グラフタイトル用）
    """
    plt.figure(figsize=(10, 6))
    
    # α値と改善率のリストを作成
    alphas = list(alpha_results.keys())
    improvements = [alpha_results[a]["avg_improvement"] for a in alphas]
    
    # グラフをプロット
    plt.plot(alphas, improvements, 'o-', linewidth=2, markersize=8)
    
    # グラフの設定
    plt.title(f"α値と平均改善率の関係 (モデル: GPT-4o)")
    plt.xlabel("α値 (高いほどN-gramの影響大)")
    plt.ylabel("平均改善率 (%)")
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(alphas)
    
    # y軸の範囲を設定（最小値がマイナスの場合もあるため）
    min_improvement = min(improvements)
    max_improvement = max(improvements)
    y_margin = (max_improvement - min_improvement) * 0.1
    plt.ylim(min(0, min_improvement - y_margin), max_improvement + y_margin)
    
    # 最適なα値を強調表示
    best_alpha = max(alpha_results.items(), key=lambda x: x[1]["avg_improvement"])[0]
    best_improvement = alpha_results[best_alpha]["avg_improvement"]
    plt.scatter([best_alpha], [best_improvement], color='red', s=150, zorder=5, label=f'最適なα値: {best_alpha}')
    
    # 各点に値を表示
    for a, imp in zip(alphas, improvements):
        plt.annotate(f'{imp:.2f}%', 
                    (a, imp), 
                    textcoords="offset points", 
                    xytext=(0,10), 
                    ha='center')
    
    plt.legend()
    plt.tight_layout()
    
    # ファイルに保存
    if output_dir:
        mapping_name = os.path.basename(mapping_file).split('.')[0]
        graph_file = os.path.join(output_dir, f"alpha_optimization_{mapping_name}.png")
        plt.savefig(graph_file, dpi=300)
        logger.info(f"グラフを保存しました: {graph_file}")

def main():
    # コマンドライン引数のパース
    parser = argparse.ArgumentParser(description="LLM再ランキングのα値最適化実験")
    parser.add_argument("--num_sentences", type=int, default=3, 
                       help="テストする文の数（デフォルト: 3）")
    parser.add_argument("--mapping_file", type=str,
                       default=os.path.join(SCRIPT_DIR, "mappings", "medium_compression1.json"),
                       help="使用するマッピングファイル")
    parser.add_argument("--test_sentences_file", type=str,
                       default=os.path.join(SCRIPT_DIR, "enron_models", "enron_test_sentences.json"),
                       help="テスト文ファイル")
    parser.add_argument("--no_cache", action="store_true",
                       help="キャッシュを使用しない（常に新しいLLMの結果を取得）")
    args = parser.parse_args()
    
    # テスト文を読み込む
    try:
        with open(args.test_sentences_file, 'r') as f:
            test_data_obj = json.load(f)
    except Exception as e:
        logger.error(f"テスト文ファイルの読み込みエラー: {e}")
        return
    
    # JSONの構造を確認
    if 'test_cases' in test_data_obj:
        test_data = test_data_obj['test_cases']
    else:
        test_data = test_data_obj
    
    # 処理する文数を制限
    if args.num_sentences > 0:
        test_sentences = test_data[:args.num_sentences]
    else:
        test_sentences = test_data
    
    # テスト文を取得
    sentences = []
    for item in test_sentences:
        if isinstance(item, dict) and 'target_sentence' in item:
            sentences.append(item["target_sentence"])
        elif isinstance(item, dict) and 'text' in item:
            sentences.append(item["text"])
        else:
            sentences.append(str(item))
    
    # 結果の保存先
    output_dir = os.path.join(SCRIPT_DIR, "experiments", "alpha_optimization")
    
    # テスト実行の情報を表示
    logger.info(f"マッピングファイル: {args.mapping_file}")
    logger.info(f"テスト文数: {len(sentences)}")
    logger.info(f"キャッシュ使用: {not args.no_cache}")
    logger.info(f"出力ディレクトリ: {output_dir}")
    
    # α値の最適化を実行
    test_alpha_values(sentences, args.mapping_file, output_dir, use_cache=not args.no_cache)

if __name__ == "__main__":
    main() 