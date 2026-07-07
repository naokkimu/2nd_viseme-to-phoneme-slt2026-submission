import os
import logging
import json
from dotenv import load_dotenv

# テスト用の簡単なスクリプト
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_environment():
    """環境が正しく設定されていることを確認するための単純なテスト"""
    logger.info("環境テスト開始")
    
    # スクリプトの場所を取得
    script_dir = os.path.dirname(os.path.abspath(__file__))
    logger.info(f"スクリプトのディレクトリ: {script_dir}")
    
    # .envファイルの読み込み
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    logger.info(f"APIキーの設定状況: {'設定済み' if api_key else '未設定'}")
    
    # マッピングファイルの存在確認
    mapping_files = [
        "minimal_compression.json",
        "medium_compression1.json",
        "medium_compression2.json",
        "max_compression.json",
        "best_mapping.json"
    ]
    
    mappings_dir = os.path.join(script_dir, "mappings")
    logger.info(f"マッピングディレクトリ: {mappings_dir}")
    
    for mapping_file in mapping_files:
        full_path = os.path.join(mappings_dir, mapping_file)
        if os.path.exists(full_path):
            logger.info(f"マッピングファイル {mapping_file} が存在します")
        else:
            logger.warning(f"マッピングファイル {mapping_file} が見つかりません: {full_path}")
    
    # enron_modelsの確認
    enron_models_dir = os.path.join(script_dir, "enron_models")
    test_sentences_file = os.path.join(enron_models_dir, "enron_test_sentences.json")
    if os.path.exists(test_sentences_file):
        logger.info(f"テスト文ファイルが存在します: {test_sentences_file}")
    else:
        logger.warning(f"テスト文ファイルが見つかりません: {test_sentences_file}")
    
    # 実験ディレクトリの作成
    results_dir = os.path.join(script_dir, "experiments", "compression_results")
    os.makedirs(results_dir, exist_ok=True)
    logger.info(f"結果ディレクトリを確認: {results_dir}")
    
    # 単純なJSONの書き込みテスト
    test_results = {"test": "success"}
    test_file = os.path.join(results_dir, "test_results.json")
    try:
        with open(test_file, 'w') as f:
            json.dump(test_results, f)
        logger.info(f"テストファイルの書き込み成功: {test_file}")
    except Exception as e:
        logger.error(f"テストファイルの書き込みエラー: {str(e)}")
    
    logger.info("環境テスト完了")

if __name__ == "__main__":
    test_environment() 