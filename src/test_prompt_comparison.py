#!/usr/bin/env python
"""
LLMリランキングにおけるプロンプト設計の影響を分析するテストスクリプト
元のプロンプトと改良されたプロンプトの結果を比較する
"""

import json
import os
import logging
import argparse
from beam_search_viseme import BeamSearchVisemeProcessor
from llm_reranking_original import OriginalLLMReranker
from llm_reranking_improved import ImprovedLLMReranker

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# スクリプトの場所を取得
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def test_prompts_comparison(test_sentences, mapping_file, alpha=0.2, output_dir=None, use_cache=True):
    """
    プロンプト設計の比較テストを実行
    
    Args:
        test_sentences: テスト対象の文のリスト
        mapping_file: 使用するマッピングファイルのパス
        alpha: N-gramとLLMのスコア重み付けパラメータ
        output_dir: 結果を保存するディレクトリ
        use_cache: キャッシュを使用するか
    """
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    # ビームサーチプロセッサを初期化
    processor = BeamSearchVisemeProcessor(
        beam_width=30, 
        mapping_file=mapping_file, 
        use_enron=True
    )
    
    # オリジナルLLMリランカーを初期化
    if use_cache:
        original_reranker = OriginalLLMReranker(cache_file="original_llm_cache.json")
    else:
        # キャッシュを無効にする（一時的なファイルを使用）
        import time
        cache_file = f"temp_original_cache_{int(time.time())}.json"
        original_reranker = OriginalLLMReranker(cache_file=cache_file)
    
    # 改良版LLMリランカーを初期化
    if use_cache:
        improved_reranker = ImprovedLLMReranker(cache_file="improved_llm_cache.json")
    else:
        # キャッシュを無効にする（一時的なファイルを使用）
        import time
        cache_file = f"temp_improved_cache_{int(time.time())}.json"
        improved_reranker = ImprovedLLMReranker(cache_file=cache_file)
    
    # 結果を格納
    results = []
    
    for i, sentence in enumerate(test_sentences):
        logger.info(f"テスト {i+1}/{len(test_sentences)}: {sentence}")
        
        # 1. ビームサーチで候補を生成
        beam_results = processor.process_sentence(sentence)
        
        # 最上位の候補を取得
        best_beam_match = beam_results[0][0] if beam_results else ""
        
        # 単語単位の一致率を計算（ビームサーチのみ）
        original_words = sentence.lower().split()
        beam_match_words = best_beam_match.lower().split()
        common_beam_words = sum(1 for w in beam_match_words if w in original_words)
        beam_match_ratio = (common_beam_words / len(original_words)) * 100 if original_words else 0.0
        
        # 2. オリジナルLLM再ランキングを適用
        # 上位5候補をLLMで再ランキング
        top_candidates = beam_results[:5] if len(beam_results) >= 5 else beam_results
        
        # オリジナルリランカーの実行
        original_reranked = original_reranker.rerank_candidates(top_candidates)
        original_final = original_reranker.combine_scores(original_reranked, alpha)
        
        # 最上位の候補を取得
        best_original_match = original_final[0][0] if original_final else ""
        
        # 単語単位の一致率を計算（オリジナル再ランキング後）
        original_match_words = best_original_match.lower().split()
        common_original_words = sum(1 for w in original_match_words if w in original_words)
        original_match_ratio = (common_original_words / len(original_words)) * 100 if original_words else 0.0
        
        # 3. 改良版LLM再ランキングを適用
        improved_reranked = improved_reranker.rerank_candidates(top_candidates)
        improved_final = improved_reranker.combine_scores(improved_reranked, alpha)
        
        # 最上位の候補を取得
        best_improved_match = improved_final[0][0] if improved_final else ""
        
        # 単語単位の一致率を計算（改良版再ランキング後）
        improved_match_words = best_improved_match.lower().split()
        common_improved_words = sum(1 for w in improved_match_words if w in original_words)
        improved_match_ratio = (common_improved_words / len(original_words)) * 100 if original_words else 0.0
        
        # 4. 結果を保存
        result = {
            "original_sentence": sentence,
            "beam_search": {
                "best_match": best_beam_match,
                "match_ratio": beam_match_ratio
            },
            "original_reranking": {
                "best_match": best_original_match,
                "match_ratio": original_match_ratio
            },
            "improved_reranking": {
                "best_match": best_improved_match,
                "match_ratio": improved_match_ratio
            },
            "difference": improved_match_ratio - original_match_ratio
        }
        
        results.append(result)
        
        # 結果をログに出力
        logger.info(f"ビームサーチのみ: {best_beam_match}")
        logger.info(f"一致率: {beam_match_ratio:.2f}%")
        logger.info(f"オリジナル再ランキング: {best_original_match}")
        logger.info(f"一致率: {original_match_ratio:.2f}%")
        logger.info(f"改良版再ランキング: {best_improved_match}")
        logger.info(f"一致率: {improved_match_ratio:.2f}%")
        logger.info(f"改良による差分: {result['difference']:.2f}%")
        logger.info("-" * 80)
    
    # 平均改善率を計算
    avg_original_improvement = sum(r["original_reranking"]["match_ratio"] - r["beam_search"]["match_ratio"] for r in results) / len(results) if results else 0.0
    avg_improved_improvement = sum(r["improved_reranking"]["match_ratio"] - r["beam_search"]["match_ratio"] for r in results) / len(results) if results else 0.0
    avg_difference = sum(r["difference"] for r in results) / len(results) if results else 0.0
    
    logger.info(f"オリジナルプロンプトの平均改善率: {avg_original_improvement:.2f}%")
    logger.info(f"改良プロンプトの平均改善率: {avg_improved_improvement:.2f}%")
    logger.info(f"プロンプト改良による追加改善: {avg_difference:.2f}%")
    
    # 結果を保存
    if output_dir:
        mapping_name = os.path.basename(mapping_file).split('.')[0]
        results_file = os.path.join(output_dir, f"prompt_comparison_{mapping_name}_alpha{alpha}.json")
        with open(results_file, 'w') as f:
            json.dump({
                "results": results,
                "avg_original_improvement": avg_original_improvement,
                "avg_improved_improvement": avg_improved_improvement,
                "avg_difference": avg_difference,
                "alpha": alpha
            }, f, indent=2)
        logger.info(f"結果を保存しました: {results_file}")
    
    return results, avg_original_improvement, avg_improved_improvement, avg_difference

def main():
    # コマンドライン引数のパース
    parser = argparse.ArgumentParser(description="プロンプト設計の比較テスト")
    parser.add_argument("--num-sentences", type=int, default=10, 
                       help="テストする文の数（デフォルト: 10）")
    parser.add_argument("--mapping-file", type=str,
                       default=os.path.join(SCRIPT_DIR, "mappings", "medium_compression1.json"),
                       help="使用するマッピングファイル")
    parser.add_argument("--alpha", type=float, default=0.2,
                       help="N-gramとLLMのスコア重み付け（デフォルト: 0.2）")
    parser.add_argument("--test-sentences-file", type=str,
                       default=os.path.join(SCRIPT_DIR, "enron_models", "enron_test_sentences.json"),
                       help="テスト文ファイル")
    parser.add_argument("--no-cache", action="store_true",
                       help="キャッシュを使用しない")
    args = parser.parse_args()
    
    # テスト文を読み込む
    with open(args.test_sentences_file, 'r') as f:
        test_data = json.load(f)
    
    # JSONの構造を確認
    if 'test_cases' in test_data:
        test_cases = test_data['test_cases']
    else:
        test_cases = test_data
    
    # 処理する文の数を制限
    if args.num_sentences > 0:
        test_items = test_cases[:args.num_sentences]
    else:
        test_items = test_cases
    
    # テスト文を抽出
    sentences = []
    for item in test_items:
        if isinstance(item, dict) and 'target_sentence' in item:
            sentences.append(item["target_sentence"])
        elif isinstance(item, dict) and 'text' in item:
            sentences.append(item["text"])
        else:
            sentences.append(str(item))
    
    # 結果の保存先
    output_dir = os.path.join(SCRIPT_DIR, "experiments", "prompt_comparison")
    
    # テストを実行
    logger.info(f"マッピングファイル: {args.mapping_file}")
    logger.info(f"α値: {args.alpha}")
    logger.info(f"テスト文数: {len(sentences)}")
    logger.info(f"キャッシュ使用: {not args.no_cache}")
    
    test_prompts_comparison(
        sentences, 
        args.mapping_file, 
        args.alpha, 
        output_dir, 
        use_cache=not args.no_cache
    )

if __name__ == "__main__":
    main() 