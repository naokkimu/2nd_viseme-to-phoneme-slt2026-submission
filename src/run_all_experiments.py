#!/usr/bin/env python3
import os
import subprocess
import glob
import logging
from datetime import datetime

# ロギングの設定
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f'experiments/all_experiments_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def run_experiment(mapping_file: str, beam_width: int = 200):
    """指定されたマッピングファイルで実験を実行"""
    experiment_name = os.path.splitext(os.path.basename(mapping_file))[0]
    output_dir = f'experiments/{experiment_name}'
    
    cmd = [
        'python', 'test_evaluation.py',
        '--mapping-file', mapping_file,
        '--beam-width', str(beam_width),
        '--output-dir', output_dir
    ]
    
    logger.info(f"Running experiment with mapping: {mapping_file}")
    logger.info(f"Command: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        logger.info(f"Experiment completed successfully: {mapping_file}")
        logger.info(result.stdout)
        if result.stderr:
            logger.warning(f"Warnings/Errors:\n{result.stderr}")
    except subprocess.CalledProcessError as e:
        logger.error(f"Experiment failed for {mapping_file}")
        logger.error(f"Exit code: {e.returncode}")
        logger.error(f"Error output:\n{e.stderr}")
        return False
    except Exception as e:
        logger.error(f"Unexpected error running experiment for {mapping_file}: {str(e)}")
        return False
    
    return True

def main():
    # mappings/ディレクトリ内のすべてのJSONファイルを取得
    mapping_files = glob.glob('mappings/*.json')
    
    if not mapping_files:
        logger.error("No mapping files found in mappings/ directory")
        return
    
    logger.info(f"Found {len(mapping_files)} mapping files: {mapping_files}")
    
    # ビーム幅のリスト
    beam_widths = [15, 30, 200]
    
    # 実験の実行
    results = []
    for mapping_file in mapping_files:
        for beam_width in beam_widths:
            success = run_experiment(mapping_file, beam_width)
            results.append({
                'mapping_file': mapping_file,
                'beam_width': beam_width,
                'success': success
            })
    
    # 結果のサマリーを出力
    logger.info("\nExperiment Summary:")
    logger.info("-" * 50)
    for result in results:
        status = "SUCCESS" if result['success'] else "FAILED"
        logger.info(f"Mapping: {result['mapping_file']}")
        logger.info(f"Beam width: {result['beam_width']}")
        logger.info(f"Status: {status}")
        logger.info("-" * 50)

if __name__ == '__main__':
    main() 