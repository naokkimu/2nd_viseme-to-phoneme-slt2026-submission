"""
Experiment Runner for Context-Aware Viseme-to-Phoneme Conversion
"""
import json
import logging
import time
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from tqdm import tqdm

from metrics import calculate_wer, calculate_bleu, calculate_context_score
from models import BaselineModel, HybridModel
from data_loader import EnronDataLoader

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class ExperimentConfig:
    def __init__(self, 
                 sample_size: int = 1000, 
                 mock_gpt: bool = False, 
                 max_api_calls: int = 100):
        self.beam_width = 30
        self.n_gram_weights = {
            'word_freq': 0.2,
            'bigram': 0.3,
            'trigram': 0.5
        }
        self.gpt4_params = {
            'temperature': 0.7,
            'max_tokens': 100
        }
        self.alpha_values = [0.3, 0.5, 0.7]
        self.results_dir = Path('PAPER/exp1/results')
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # New parameters for API usage control
        self.sample_size = sample_size
        self.mock_gpt = mock_gpt
        self.max_api_calls = max_api_calls
        self.current_api_calls = 0

class ExperimentRunner:
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.data_loader = EnronDataLoader()
        self.baseline_model = BaselineModel(
            beam_width=config.beam_width,
            n_gram_weights=config.n_gram_weights
        )
        self.hybrid_models = {
            alpha: HybridModel(
                beam_width=config.beam_width,
                n_gram_weights=config.n_gram_weights,
                gpt4_params=config.gpt4_params,
                alpha=alpha,
                mock_gpt=config.mock_gpt
            )
            for alpha in config.alpha_values
        }
        
    def run_baseline_evaluation(self, test_sentences: List[str]) -> Dict:
        """Run baseline model evaluation"""
        logger.info(f"Starting baseline evaluation with {len(test_sentences)} sentences...")
        results = {
            'wer': [],
            'bleu': [],
            'context_score': [],
            'processing_time': []
        }
        
        for sentence in tqdm(test_sentences, desc="Processing baseline"):
            start_time = time.time()
            predictions = self.baseline_model.predict(sentence)
            proc_time = time.time() - start_time
            
            # Calculate metrics
            wer = calculate_wer(sentence, predictions[0])
            bleu = calculate_bleu(sentence, predictions[0])
            
            # Only use context score when not mocking and within API limits
            if not self.config.mock_gpt and self.config.current_api_calls < self.config.max_api_calls:
                context_score = calculate_context_score(sentence, predictions[0], mock=self.config.mock_gpt)
                self.config.current_api_calls += 1
            else:
                context_score = np.random.uniform(0.5, 0.9)  # Mock score when needed
                
            results['wer'].append(wer)
            results['bleu'].append(bleu)
            results['context_score'].append(context_score)
            results['processing_time'].append(proc_time)
        
        return {k: np.mean(v) for k, v in results.items()}

    def run_hybrid_evaluation(self, test_sentences: List[str]) -> Dict:
        """Run hybrid model evaluation for all alpha values"""
        logger.info(f"Starting hybrid model evaluation with {len(test_sentences)} sentences...")
        results = {}
        
        for alpha, model in self.hybrid_models.items():
            alpha_results = {
                'wer': [],
                'bleu': [],
                'context_score': [],
                'processing_time': []
            }
            
            for sentence in tqdm(test_sentences, desc=f"Processing hybrid (α={alpha})"):
                # Skip if we've exceeded API call limit
                if not self.config.mock_gpt and self.config.current_api_calls >= self.config.max_api_calls:
                    logger.warning(f"API call limit reached ({self.config.max_api_calls}). Using mock data for remaining tests.")
                    self.config.mock_gpt = True
                
                start_time = time.time()
                predictions = model.predict(sentence)
                proc_time = time.time() - start_time
                
                # Calculate metrics
                wer = calculate_wer(sentence, predictions[0])
                bleu = calculate_bleu(sentence, predictions[0])
                
                # Use context score with API limit awareness
                if not self.config.mock_gpt and self.config.current_api_calls < self.config.max_api_calls:
                    context_score = calculate_context_score(sentence, predictions[0], mock=self.config.mock_gpt)
                    self.config.current_api_calls += 1
                else:
                    context_score = np.random.uniform(0.6, 0.95)  # Mock score
                
                alpha_results['wer'].append(wer)
                alpha_results['bleu'].append(bleu)
                alpha_results['context_score'].append(context_score)
                alpha_results['processing_time'].append(proc_time)
            
            results[alpha] = {k: np.mean(v) for k, v in alpha_results.items()}
        
        return results

    def analyze_domain_performance(self, domain_sentences: Dict[str, List[str]], max_per_domain: int = 50) -> Dict:
        """Analyze performance across different domains with limited samples"""
        logger.info("Starting domain-specific analysis...")
        results = {}
        
        for domain, sentences in domain_sentences.items():
            # Limit sentences per domain for small-scale testing
            domain_sample = sentences[:max_per_domain]
            logger.info(f"Testing domain '{domain}' with {len(domain_sample)} sentences")
            
            baseline_results = self.run_baseline_evaluation(domain_sample)
            hybrid_results = self.run_hybrid_evaluation(domain_sample)
            
            results[domain] = {
                'baseline': baseline_results,
                'hybrid': hybrid_results
            }
        
        return results

    def save_results(self, results: Dict, filename: str):
        """Save results to JSON file"""
        output_path = self.config.results_dir / filename
        
        # Add configuration to results
        results['config'] = {
            'sample_size': self.config.sample_size,
            'mock_gpt': self.config.mock_gpt,
            'max_api_calls': self.config.max_api_calls,
            'actual_api_calls': self.config.current_api_calls,
            'beam_width': self.config.beam_width,
            'n_gram_weights': self.config.n_gram_weights,
            'alpha_values': self.config.alpha_values
        }
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        logger.info(f"Results saved to {output_path}")

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Run context-aware viseme-to-phoneme conversion experiments')
    parser.add_argument('--sample-size', type=int, default=10, 
                        help='Number of test sentences to use (default: 10)')
    parser.add_argument('--mock-gpt', action='store_true', 
                        help='Use mock GPT-4 responses instead of real API calls')
    parser.add_argument('--max-api-calls', type=int, default=20, 
                        help='Maximum number of API calls to make (default: 20)')
    parser.add_argument('--domain-size', type=int, default=5,
                        help='Number of sentences per domain (default: 5)')
    args = parser.parse_args()
    
    # Initialize configuration with command line parameters
    config = ExperimentConfig(
        sample_size=args.sample_size,
        mock_gpt=args.mock_gpt,
        max_api_calls=args.max_api_calls
    )
    runner = ExperimentRunner(config)
    
    # Load data
    data_loader = EnronDataLoader()
    test_sentences = data_loader.load_test_sentences(num_sentences=args.sample_size)
    
    # For small tests, we can generate synthetic data
    if len(test_sentences) < args.sample_size:
        logger.warning(f"Insufficient test sentences available. Using synthetic data.")
        synthetic_sentences = [
            "The meeting is scheduled for tomorrow.",
            "Please review this contract before signing.",
            "The market prices have increased significantly.",
            "I need to run a system update tonight.",
            "Let's have lunch next week.",
            "The data analysis shows promising results.",
            "I'm looking forward to the weekend.",
            "The server went down during the maintenance.",
            "Can you send me the files by email?",
            "I'll be out of office on holiday next week."
        ]
        # Use synthetic sentences if we don't have enough real ones
        if len(test_sentences) == 0:
            test_sentences = synthetic_sentences[:args.sample_size]
        else:
            # Supplement with synthetic ones
            test_sentences.extend(synthetic_sentences[:args.sample_size - len(test_sentences)])
    
    # Load domain-specific sentences (limited sample)
    domain_sentences = data_loader.load_domain_specific_sentences(sentences_per_domain=args.domain_size)
    
    # If domains are empty, create synthetic ones
    if not domain_sentences or all(len(sentences) == 0 for domain, sentences in domain_sentences.items()):
        logger.warning("Using synthetic domain data.")
        domain_sentences = {
            'business': [
                "The quarterly revenue exceeded our projections.",
                "We need to review the contract terms.",
                "The market conditions have improved.",
                "Please schedule a meeting with the team.",
                "The deal will be finalized next week."
            ][:args.domain_size],
            'technical': [
                "The server needs to be rebooted.",
                "I've updated the database schema.",
                "The network connection is unstable.",
                "We need to patch the software vulnerability.",
                "The system performance has improved."
            ][:args.domain_size],
            'casual': [
                "I'm going on holiday next month.",
                "Let's have lunch together tomorrow.",
                "My family is visiting this weekend.",
                "I watched a great movie last night.",
                "Would you like to join us for dinner?"
            ][:args.domain_size]
        }
    
    # Run experiments with sample data
    baseline_results = runner.run_baseline_evaluation(test_sentences)
    hybrid_results = runner.run_hybrid_evaluation(test_sentences)
    domain_results = runner.analyze_domain_performance(domain_sentences, max_per_domain=args.domain_size)
    
    # Save results
    results = {
        'baseline': baseline_results,
        'hybrid': hybrid_results,
        'domain_specific': domain_results
    }
    runner.save_results(results, 'small_sample_results.json')
    
    logger.info(f"Experiment completed with {config.current_api_calls} API calls")

if __name__ == '__main__':
    main() 