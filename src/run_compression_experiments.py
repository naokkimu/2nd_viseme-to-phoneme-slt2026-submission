import json
import os
import logging
import argparse
from beam_search_viseme import BeamSearchVisemeProcessor
from llm_reranking import LLMReranker  # 本来のLLMReranker
# from llm_reranking_mock import LLMReranker  # モック版LLMReranker
from typing import Dict, List, Tuple, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# スクリプトの場所を取得
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def calculate_compression_ratio(mapping_file: str) -> float:
    """マッピングファイルから圧縮率を計算"""
    with open(mapping_file, 'r') as f:
        mapping = json.load(f)
    
    # 全音素数（CMU辞書の音素数）
    total_phonemes = 44
    
    # グループ数を計算
    num_groups = len(mapping['consonants']) + len(mapping['vowels'])
    
    # 圧縮率を計算 (1 - グループ数/音素数)
    compression_ratio = (1 - num_groups/total_phonemes) * 100
    
    return compression_ratio

def run_experiment(mapping_file: str, test_sentences_file: str = None,
                  beam_width: int = 30, use_llm: bool = False, alpha: float = 0.5, 
                  max_sentences: Optional[int] = None) -> Tuple[float, Dict]:
    """指定されたマッピングファイルで実験を実行
    
    Args:
        mapping_file: 音素-視素マッピングファイルのパス
        test_sentences_file: テスト文ファイルのパス
        beam_width: ビームサーチの幅
        use_llm: LLM再ランキングを使用するか
        alpha: N-gramとLLMのスコア重み付けパラメータ
        max_sentences: 処理する最大文数（Noneなら全て処理）
    """
    # デフォルトのテスト文ファイルパス
    if test_sentences_file is None:
        test_sentences_file = os.path.join(SCRIPT_DIR, "enron_models", "enron_test_sentences.json")
    
    # 圧縮率を計算
    compression_ratio = calculate_compression_ratio(mapping_file)
    
    # テスト文を読み込む
    with open(test_sentences_file, 'r') as f:
        test_data_obj = json.load(f)
    
    # JSONの構造を確認し、test_casesキーがあればそれを使用
    if 'test_cases' in test_data_obj:
        test_data = test_data_obj['test_cases']
    else:
        test_data = test_data_obj  # 直接リストの場合
    
    # 処理する文数を制限（APIリクエスト削減のため）
    if max_sentences is not None and max_sentences > 0:
        logger.info(f"テスト文を{max_sentences}件に制限")
        test_data = test_data[:max_sentences]
    
    # ビームサーチプロセッサを初期化
    processor = BeamSearchVisemeProcessor(beam_width=beam_width, mapping_file=mapping_file, use_enron=True)
    
    # LLM再ランカーを初期化（use_llmがTrueの場合）
    llm_reranker = None
    if use_llm:
        llm_reranker = LLMReranker()
        logger.info("LLM再ランキングを有効化")
    
    # 結果を格納する辞書
    results = {}
    
    # 一致率の合計（平均計算用）
    total_match_ratio = 0.0
    
    # 各テスト文に対して実験
    for i, test_item in enumerate(test_data):
        # JSONの構造に応じてテキストを取得
        if isinstance(test_item, dict) and 'target_sentence' in test_item:
            original = test_item["target_sentence"]
        elif isinstance(test_item, dict) and 'text' in test_item:
            original = test_item["text"]
        else:
            original = str(test_item)  # フォールバック
            
        logger.info(f"処理中 [{i+1}/{len(test_data)}]: {original}")
        
        # ビームサーチで候補を生成
        beam_results = processor.process_sentence(original)
        
        # LLM再ランキングを適用（オプション）
        if use_llm and llm_reranker and beam_results:
            logger.info("LLMで再ランキング中...")
            # 上位5件までの候補をLLMで再ランキング（APIコスト削減のため）
            top_candidates = beam_results[:5]
            
            # LLMでの再ランキング
            reranked = llm_reranker.rerank_candidates(top_candidates)
            
            # スコアを組み合わせて最終ランキング
            final_results = llm_reranker.combine_scores(reranked, alpha)
            
            # 最終結果をビームサーチの残りの結果と結合
            # （LLMで再ランキングしなかった候補を最後に追加）
            if len(beam_results) > 5:
                for text, score in beam_results[5:]:
                    final_results.append((text, score))
        else:
            # LLMを使わない場合はビームサーチの結果をそのまま使用
            final_results = beam_results
        
        # 最終結果から最も可能性の高い候補を取得
        if final_results:
            best_match = final_results[0][0]
            best_score = final_results[0][1]
        else:
            best_match = ""
            best_score = 0.0
        
        # 単語単位の一致率を計算
        original_words = original.lower().split()
        best_match_words = best_match.lower().split()
        
        # 共通の単語数を計算
        common_words = sum(1 for w in best_match_words if w in original_words)
        
        # 一致率を計算（オリジナルの単語数に対する割合）
        if original_words:
            match_ratio = (common_words / len(original_words)) * 100
        else:
            match_ratio = 0.0
        
        total_match_ratio += match_ratio
        
        # 結果を保存
        results[original] = {
            "original": original,
            "best_match": best_match,
            "score": best_score,
            "match_ratio": match_ratio,
            "top_candidates": final_results[:5] if final_results else []
        }
        
        logger.info(f"最良の一致: {best_match}")
        logger.info(f"一致率: {match_ratio:.2f}%")
    
    # 平均一致率を計算
    avg_match_ratio = total_match_ratio / len(test_data) if test_data else 0.0
    logger.info(f"圧縮率: {compression_ratio:.2f}%, 平均一致率: {avg_match_ratio:.2f}%")
    
    return compression_ratio, {"compression_ratio": compression_ratio, "avg_match_ratio": avg_match_ratio, "results": results}

def save_results(results: Dict, mapping_name: str, use_llm: bool = False, alpha: Optional[float] = None):
    """実験結果を保存"""
    # 結果ディレクトリを作成
    results_dir = os.path.join(SCRIPT_DIR, "experiments", "compression_results")
    os.makedirs(results_dir, exist_ok=True)
    
    # 結果ファイル名を構築
    filename = f"{mapping_name}_results.json"
    if use_llm:
        llm_suffix = f"_llm_alpha_{alpha}" if alpha is not None else "_llm"
        filename = f"{mapping_name}{llm_suffix}_results.json"
    
    # 結果をJSONとして保存
    results_file = os.path.join(results_dir, filename)
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"結果を保存しました: {results_file}")

def main():
    """メイン関数"""
    # コマンドライン引数のパース
    parser = argparse.ArgumentParser(description="視素-音素変換の圧縮実験")
    parser.add_argument("--max_sentences", type=int, default=None, 
                       help="処理する最大文数（デフォルトは全て）")
    parser.add_argument("--mapping_file", type=str, default=None,
                       help="特定のマッピングファイルのみで実験（デフォルトは全て）")
    parser.add_argument("--use_llm", action="store_true", 
                       help="LLM再ランキングを使用")
    parser.add_argument("--alpha", type=float, default=0.5,
                       help="N-gramとLLMのスコア重み付け（デフォルト: 0.5）")
    parser.add_argument("--quick_test", action="store_true",
                       help="クイックテストモード（3文のみで1つのマッピング）")
    args = parser.parse_args()
    
    # クイックテストモードの場合
    if args.quick_test:
        args.max_sentences = 3
        if not args.mapping_file:
            args.mapping_file = os.path.join(SCRIPT_DIR, "mappings", "medium_compression1.json")
    
    # マッピングファイルのリスト
    if args.mapping_file:
        mapping_files = [args.mapping_file]
        logger.info(f"単一マッピングファイルでの実験: {args.mapping_file}")
    else:
        mapping_files = [
            os.path.join(SCRIPT_DIR, "mappings", "minimal_compression.json"),
            os.path.join(SCRIPT_DIR, "mappings", "medium_compression1.json"),
            os.path.join(SCRIPT_DIR, "mappings", "medium_compression2.json"),
            os.path.join(SCRIPT_DIR, "mappings", "max_compression.json"),
            os.path.join(SCRIPT_DIR, "mappings", "best_mapping.json")
        ]
    
    # 各マッピングでの実験結果
    all_results = {}
    
    # LLMを使用するかのフラグ
    use_llm = args.use_llm
    
    # alphaパラメータ
    alpha = args.alpha
    
    for mapping_file in mapping_files:
        mapping_name = os.path.basename(mapping_file).split('.')[0]
        logger.info(f"\n================ マッピング: {mapping_name} ================")
        
        # LLMなしで実験
        logger.info("LLM再ランキングなしで実験中...")
        compression_ratio, results = run_experiment(mapping_file, use_llm=False, max_sentences=args.max_sentences)
        save_results(results, mapping_name, use_llm=False)
        all_results[f"{mapping_name}"] = {
            "compression_ratio": compression_ratio,
            "avg_match_ratio": results["avg_match_ratio"]
        }
        
        # LLMありで実験（use_llmがTrueの場合）
        if use_llm:
            logger.info(f"LLM再ランキングありで実験中 (alpha={alpha})...")
            _, results_llm = run_experiment(mapping_file, use_llm=True, alpha=alpha, max_sentences=args.max_sentences)
            save_results(results_llm, mapping_name, use_llm=True, alpha=alpha)
            all_results[f"{mapping_name}_llm_alpha_{alpha}"] = {
                "compression_ratio": compression_ratio,
                "avg_match_ratio": results_llm["avg_match_ratio"]
            }
    
    # 要約結果を保存
    summary_file = os.path.join(SCRIPT_DIR, "experiments", "compression_results", "summary.json")
    with open(summary_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    logger.info(f"要約結果を保存しました: {summary_file}")
    
    # 結果を表示
    logger.info("\n================ 実験結果サマリー ================")
    for name, data in all_results.items():
        logger.info(f"{name}: 圧縮率 {data['compression_ratio']:.2f}%, 平均一致率 {data['avg_match_ratio']:.2f}%")

if __name__ == "__main__":
    main() 