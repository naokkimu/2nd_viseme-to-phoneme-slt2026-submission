import logging
import json
import argparse
import os
from beam_search_viseme import BeamSearchVisemeProcessor
from test_evaluation import VisemeEvaluator, normalize_text

# ロギングの設定
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def run_enron_test(args):
    """Enronモデルと例文を使ったテスト実行"""
    # ビームサーチプロセッサーの初期化
    processor = BeamSearchVisemeProcessor(
        beam_width=args.beam_width,
        mapping_file=args.mapping_file,
        use_enron=True,
        enron_models_dir=args.enron_models_dir
    )
    
    # テスト文の読み込み
    test_file = os.path.join(args.enron_models_dir, "enron_test_sentences.json")
    if not os.path.exists(test_file):
        logger.error(f"Test file not found: {test_file}")
        logger.info("Please run enron_processor.py first to generate test sentences.")
        return
    
    with open(test_file, 'r') as f:
        test_data = json.load(f)
    
    # 結果保存ディレクトリの作成
    results_dir = f"experiments/enron_beam{args.beam_width}_{args.mapping_file.split('/')[-1].split('.')[0]}"
    os.makedirs(results_dir, exist_ok=True)
    
    results = []
    total_sentences = min(args.num_sentences, len(test_data["test_cases"]))
    
    # 各テスト文を処理
    for i, test_case in enumerate(test_data["test_cases"][:total_sentences]):
        target_sentence = test_case["target_sentence"]
        logger.info(f"\nProcessing test sentence {i+1}/{total_sentences}: {target_sentence}")
        
        # ビームサーチで処理
        beam_results = processor.process_sentence(target_sentence)
        
        # 最良の結果を取得
        best_result = beam_results[0] if beam_results else ("", 0.0)
        
        # 結果の評価
        reference = normalize_text(target_sentence)
        hypothesis = normalize_text(best_result[0])
        
        # 簡易的な評価メトリクス
        # 実際の評価には test_evaluation.py の VisemeEvaluator クラスを使用する方が良い
        word_match = len(set(reference.split()) & set(hypothesis.split())) / len(set(reference.split()))
        
        logger.info(f"Reference: {reference}")
        logger.info(f"Hypothesis: {hypothesis}")
        logger.info(f"Word match ratio: {word_match:.4f}")
        
        # 結果の記録
        result = {
            "id": test_case["id"],
            "reference": reference,
            "hypothesis": hypothesis,
            "score": best_result[1],
            "word_match_ratio": word_match,
            "top_n": [{"text": r[0], "score": r[1]} for r in beam_results[:args.n_best]]
        }
        results.append(result)
    
    # 結果をJSONファイルに保存
    output_file = os.path.join(results_dir, "results.json")
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"\nResults saved to {output_file}")
    
    # 平均スコアの計算
    avg_word_match = sum(r["word_match_ratio"] for r in results) / len(results)
    logger.info(f"Average word match ratio: {avg_word_match:.4f}")
    
    # より詳細な評価が必要な場合は、VisemeEvaluator を使用する

def main():
    parser = argparse.ArgumentParser(description="Test beam search with Enron models")
    parser.add_argument('--beam-width', type=int, default=30,
                        help='Beam width for beam search')
    parser.add_argument('--mapping-file', type=str, default='mappings/best_mapping.json',
                        help='Path to the viseme mapping file')
    parser.add_argument('--enron-models-dir', type=str, default='enron_models',
                        help='Directory containing Enron models')
    parser.add_argument('--num-sentences', type=int, default=50,
                        help='Number of test sentences to process')
    parser.add_argument('--n-best', type=int, default=5,
                        help='Number of top results to save')
    
    args = parser.parse_args()
    run_enron_test(args)

if __name__ == "__main__":
    main() 