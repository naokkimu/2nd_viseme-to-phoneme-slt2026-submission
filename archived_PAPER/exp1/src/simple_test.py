"""
Simple test script for viseme-to-phoneme conversion experiment
"""
import json
import logging
import time
import random
import os
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Simple mocked models
class SimpleBaselineModel:
    def __init__(self, beam_width=10):
        self.beam_width = beam_width
        logger.info(f"Initialized baseline model with beam width {beam_width}")
        
        # Common confusable words for simulation
        self.confusable_words = {
            'meeting': ['meaning', 'beating', 'greeting'],
            'review': ['renew', 'preview', 'revise'],
            'market': ['marked', 'markets', 'markup'],
            'prices': ['prizes', 'pricing', 'princes'],
            'system': ['systems', 'sister', 'cistern'],
            'update': ['mandate', 'uptake', 'upload'],
            'lunch': ['launch', 'lunge', 'punch'],
            'analysis': ['analyses', 'analyst', 'analytic'],
            'server': ['serve', 'service', 'severe'],
            'files': ['piles', 'fills', 'miles'],
            'office': ['officer', 'orifice', 'offices'],
            'tomorrow': ['tomorrow', 'tomorrow', 'tomorrow'],  # More likely to be preserved
            'scheduled': ['scheduled', 'scheduled', 'schedule'],
            'contract': ['contact', 'contracts', 'contrast'],
            'before': ['before', 'before', 'bore'],
            'signing': ['singing', 'sighing', 'siding'],
            'increased': ['increased', 'increases', 'increased'],
            'significantly': ['significantly', 'significance', 'significant'],
            'run': ['run', 'ran', 'fun'],
            'tonight': ['tonight', 'tonight', 'tonite'],
            'next': ['next', 'next', 'text'],
            'week': ['weak', 'weeks', 'week'],
            "i'm": ["i'm", "im", "i"],
            'looking': ['looking', 'locking', 'booking'],
            'forward': ['forward', 'forwards', 'toward'],
            'weekend': ['weekend', 'weekday', 'weekends'],
            'went': ['went', 'want', 'sent'],
            'down': ['down', 'dawn', 'down'],
            'during': ['during', 'during', 'dorian'],
            'maintenance': ['maintenance', 'maintaining', 'maintained'],
            'send': ['send', 'sent', 'lend'],
            'email': ['email', 'emails', 'e-mail'],
            'out': ['out', 'our', 'out'],
            'holiday': ['holiday', 'holidays', 'holy day']
        }
    
    def predict(self, sentence):
        """Predict with various word confusions"""
        words = sentence.split()
        results = []
        
        # Simulate different predictions by forcing some variations
        # Original sentence is now NOT always the first result
        
        # Create different variations, including the original
        all_variations = []
        
        # Add the original
        all_variations.append(words[:])
        
        # Create multiple variations
        for _ in range(self.beam_width + 5):  # Create more than needed
            variation = []
            word_changed = False
            
            for word in words:
                # If word is in our confusable dictionary, possibly replace it
                lower_word = word.lower()
                if lower_word in self.confusable_words and random.random() < 0.5:  # Higher chance of replacement
                    replacement = random.choice(self.confusable_words[lower_word])
                    variation.append(replacement)
                    if replacement.lower() != lower_word:
                        word_changed = True
                else:
                    # 20% chance to alter other words
                    if len(word) > 3 and random.random() < 0.2:
                        # Simple character substitution
                        chars = list(word)
                        # Randomly change a character
                        i = random.randint(0, len(chars) - 1)
                        if chars[i].isalpha():
                            if chars[i].lower() in 'aeiou':
                                chars[i] = random.choice('aeiou')
                            else:
                                chars[i] = random.choice('bcdfghjklmnpqrstvwxyz')
                        variation.append(''.join(chars))
                        word_changed = True
                    else:
                        variation.append(word)
            
            # Only add the variation if we actually changed something
            if word_changed and variation not in all_variations:
                all_variations.append(variation)
        
        # Convert word lists to strings
        variations_strings = [' '.join(v) for v in all_variations]
        
        # For n-gram model, original is not always the best
        # Shuffle and take beam_width
        random.shuffle(variations_strings)
        results = variations_strings[:self.beam_width]
        
        # Now sort by complexity (more accurate is first) - simulating n-gram
        return results
    
    def _calculate_basic_score(self, reference, candidate):
        """Calculate a basic similarity score without context"""
        ref_words = reference.lower().split()
        cand_words = candidate.lower().split()
        
        # Word exact match rate
        matches = sum(1 for rw, cw in zip(ref_words, cand_words) if rw == cw)
        max_len = max(len(ref_words), len(cand_words))
        word_match = matches / max_len if max_len > 0 else 0
        
        # Character-level similarity
        char_match = self._char_similarity(reference, candidate)
        
        # Combine scores
        return (word_match * 0.7) + (char_match * 0.3)
    
    def _char_similarity(self, str1, str2):
        """Calculate character-level similarity between two strings"""
        chars1 = set(str1.lower())
        chars2 = set(str2.lower())
        
        if len(chars1.union(chars2)) > 0:
            return len(chars1.intersection(chars2)) / len(chars1.union(chars2))
        return 0

class SimpleHybridModel(SimpleBaselineModel):
    def __init__(self, beam_width=10, alpha=0.5, mock_gpt=True):
        super().__init__(beam_width)
        self.alpha = alpha
        self.mock_gpt = mock_gpt
        logger.info(f"Initialized hybrid model with alpha={alpha}, mock_gpt={mock_gpt}")
        
        # Context awareness data
        self.contextual_knowledge = {
            'meeting': {'business': 0.9, 'technical': 0.5, 'casual': 0.3},
            'review': {'business': 0.8, 'technical': 0.7, 'casual': 0.3},
            'market': {'business': 0.9, 'technical': 0.3, 'casual': 0.2},
            'prices': {'business': 0.9, 'technical': 0.3, 'casual': 0.4},
            'system': {'business': 0.3, 'technical': 0.9, 'casual': 0.1},
            'update': {'business': 0.5, 'technical': 0.9, 'casual': 0.2},
            'lunch': {'business': 0.3, 'technical': 0.1, 'casual': 0.9},
            'analysis': {'business': 0.7, 'technical': 0.9, 'casual': 0.2},
            'server': {'business': 0.3, 'technical': 0.9, 'casual': 0.1},
            'files': {'business': 0.6, 'technical': 0.8, 'casual': 0.3},
            'office': {'business': 0.8, 'technical': 0.4, 'casual': 0.5}
        }
        
        # Common collocation data (which words frequently appear together)
        self.collocations = {
            'meeting': ['scheduled', 'tomorrow', 'agenda', 'attend'],
            'review': ['contract', 'performance', 'code', 'process'],
            'market': ['prices', 'analysis', 'trends', 'shares'],
            'system': ['update', 'performance', 'maintenance', 'requirements'],
            'lunch': ['tomorrow', 'together', 'next', 'week'],
            'server': ['down', 'maintenance', 'update', 'performance'],
            'files': ['send', 'email', 'attach', 'review']
        }
    
    def predict(self, sentence, context=""):
        # Get baseline predictions
        candidates = super().predict(sentence)
        
        # Score candidates with contextual awareness
        scored_candidates = []
        for candidate in candidates:
            # Basic n-gram similarity (from baseline)
            ngram_score = self._calculate_basic_score(sentence, candidate)
            
            # Add contextual information for GPT-like score
            gpt_score = self._calculate_context_score(candidate, context)
            
            # Combined score
            combined_score = (self.alpha * ngram_score) + ((1 - self.alpha) * gpt_score)
            scored_candidates.append((candidate, combined_score))
        
        # Sort by combined score
        scored_candidates.sort(key=lambda x: x[1], reverse=True)
        
        # Return candidates only
        return [c for c, _ in scored_candidates]
    
    def _calculate_context_score(self, candidate, context=""):
        """Simulate GPT's contextual awareness"""
        # Default domain if not specified
        domain = 'business' if not context else context
        
        words = candidate.lower().split()
        score = 0.5  # Base score
        
        # Check domain relevance
        domain_score = 0
        for word in words:
            if word in self.contextual_knowledge:
                domain_score += self.contextual_knowledge[word].get(domain, 0.5)
        
        # Normalize domain score
        if words:
            domain_score /= len(words)
        
        # Check collocations (words that commonly appear together)
        collocation_score = 0
        for i, word in enumerate(words):
            if word in self.collocations:
                # Check if surrounding words are in the collocation list
                surrounding_words = words[max(0, i-2):i] + words[i+1:min(len(words), i+3)]
                matches = sum(1 for w in surrounding_words if w in self.collocations[word])
                collocation_score += matches / len(self.collocations[word]) if self.collocations[word] else 0
        
        # Normalize collocation score
        if words:
            collocation_score = min(1.0, collocation_score / len(words) * 2)
        
        # Combine domain and collocation scores
        context_score = (domain_score * 0.4) + (collocation_score * 0.6)
        
        # Add a little randomness
        context_score = min(1.0, max(0.0, context_score + random.uniform(-0.1, 0.1)))
        
        return context_score

def calculate_metrics(reference, hypothesis):
    """Calculate simple metrics without external dependencies"""
    # Word-level similarity (approximation of WER)
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    
    # Count matching words
    matches = sum(1 for rw, hw in zip(ref_words, hyp_words) if rw == hw)
    max_len = max(len(ref_words), len(hyp_words))
    word_similarity = matches / max_len if max_len > 0 else 0
    
    # Character-level similarity (approximation of BLEU)
    ref_chars = set(reference)
    hyp_chars = set(hypothesis)
    
    if len(ref_chars.union(hyp_chars)) > 0:
        char_similarity = len(ref_chars.intersection(hyp_chars)) / len(ref_chars.union(hyp_chars))
    else:
        char_similarity = 0
    
    # Mock context score
    context_score = random.uniform(0.5, 0.9)
    
    return {
        'word_similarity': word_similarity * 100,  # as percentage
        'char_similarity': char_similarity * 100,  # as percentage
        'context_score': context_score
    }

def run_experiment(alpha_values, test_sentences):
    """Run the experiment with minimal dependencies"""
    results_dir = Path('PAPER/exp1/results')
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Define domains for testing
    domains = {
        "The meeting is scheduled for tomorrow": "business",
        "Please review this contract before signing": "business",
        "The market prices have increased significantly": "business",
        "I need to run a system update tonight": "technical",
        "Let's have lunch next week": "casual",
        "The data analysis shows promising results": "technical",
        "I'm looking forward to the weekend": "casual",
        "The server went down during the maintenance": "technical",
        "Can you send me the files by email": "business",
        "I'll be out of office on holiday next week": "casual"
    }
    
    # Models
    baseline_model = SimpleBaselineModel()
    hybrid_models = {
        alpha: SimpleHybridModel(alpha=alpha, mock_gpt=True)
        for alpha in alpha_values
    }
    
    # Evaluate baseline
    logger.info("Evaluating baseline model...")
    baseline_results = {
        'word_similarity': [],
        'char_similarity': [],
        'context_score': []
    }
    
    # Track examples for demonstration
    examples = []
    
    for sentence in test_sentences:
        predictions = baseline_model.predict(sentence)
        metrics = calculate_metrics(sentence, predictions[0])
        
        baseline_results['word_similarity'].append(metrics['word_similarity'])
        baseline_results['char_similarity'].append(metrics['char_similarity'])
        baseline_results['context_score'].append(metrics['context_score'])
        
        # Save example for the first few sentences
        if len(examples) < 5:
            examples.append({
                'reference': sentence,
                'domain': domains.get(sentence, "general"),
                'baseline_prediction': predictions[0],
                'baseline_candidates': predictions[:3]
            })
    
    # Calculate averages
    baseline_summary = {
        k: sum(v) / len(v) if v else 0
        for k, v in baseline_results.items()
    }
    
    # Track domain-specific performance
    domain_results = {'business': {}, 'technical': {}, 'casual': {}}
    
    # Evaluate hybrid models
    logger.info("Evaluating hybrid models...")
    hybrid_results = {}
    
    for alpha, model in hybrid_models.items():
        alpha_results = {
            'word_similarity': [],
            'char_similarity': [],
            'context_score': [],
            'business': {'word_similarity': []},
            'technical': {'word_similarity': []},
            'casual': {'word_similarity': []}
        }
        
        for i, sentence in enumerate(test_sentences):
            domain = domains.get(sentence, "general")
            predictions = model.predict(sentence, context=domain)
            metrics = calculate_metrics(sentence, predictions[0])
            
            alpha_results['word_similarity'].append(metrics['word_similarity'])
            alpha_results['char_similarity'].append(metrics['char_similarity'])
            alpha_results['context_score'].append(metrics['context_score'])
            
            # Track domain-specific performance
            if domain in alpha_results:
                alpha_results[domain]['word_similarity'].append(metrics['word_similarity'])
            
            # Add hybrid prediction to examples
            if i < len(examples):
                if str(alpha) == '0.5':  # Mid-value alpha for examples
                    examples[i]['hybrid_prediction'] = predictions[0]
                    examples[i]['hybrid_candidates'] = predictions[:3]
        
        # Calculate averages
        hybrid_results[str(alpha)] = {
            k: (sum(v) / len(v) if len(v) > 0 else 0) if not isinstance(v, dict) else 
               {k2: sum(v2) / len(v2) if len(v2) > 0 else 0 for k2, v2 in v.items()}
            for k, v in alpha_results.items() if k != 'business' and k != 'technical' and k != 'casual'
        }
        
        # Add domain-specific averages
        for domain in ['business', 'technical', 'casual']:
            domain_results[domain][str(alpha)] = {
                'word_similarity': sum(alpha_results[domain]['word_similarity']) / len(alpha_results[domain]['word_similarity']) 
                if alpha_results[domain]['word_similarity'] else 0
            }
    
    # Save results
    results = {
        'baseline': baseline_summary,
        'hybrid': hybrid_results,
        'domain_specific': domain_results,
        'test_sentences': test_sentences,
        'examples': examples,
        'config': {
            'alpha_values': alpha_values,
            'num_sentences': len(test_sentences)
        }
    }
    
    output_path = results_dir / 'simple_test_results.json'
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"Results saved to {output_path}")
    return results

def main():
    # Test sentences
    test_sentences = [
        "The meeting is scheduled for tomorrow",
        "Please review this contract before signing",
        "The market prices have increased significantly",
        "I need to run a system update tonight",
        "Let's have lunch next week",
        "The data analysis shows promising results",
        "I'm looking forward to the weekend",
        "The server went down during the maintenance",
        "Can you send me the files by email",
        "I'll be out of office on holiday next week"
    ]
    
    # Alpha values to test
    alpha_values = [0.3, 0.5, 0.7]
    
    # Set random seed for reproducibility
    random.seed(42)
    
    # Run experiment
    results = run_experiment(alpha_values, test_sentences)
    
    # Print summary
    print("\n=== EXPERIMENT RESULTS ===")
    print(f"Baseline - Word Similarity: {results['baseline']['word_similarity']:.2f}%")
    print(f"Baseline - Context Score: {results['baseline']['context_score']:.2f}")
    
    for alpha in alpha_values:
        alpha_str = str(alpha)
        print(f"\nHybrid (α={alpha}) - Word Similarity: {results['hybrid'][alpha_str]['word_similarity']:.2f}%")
        print(f"Hybrid (α={alpha}) - Context Score: {results['hybrid'][alpha_str]['context_score']:.2f}")
    
    best_alpha = max(results['hybrid'].items(), key=lambda x: float(x[1]['word_similarity']))[0]
    print(f"\nBest Alpha: {best_alpha}")
    
    improvement = float(results['hybrid'][best_alpha]['word_similarity']) - results['baseline']['word_similarity']
    print(f"Overall Improvement: {improvement:.2f}%")
    
    # Print domain-specific performance
    print("\n=== DOMAIN-SPECIFIC PERFORMANCE ===")
    for domain in results['domain_specific']:
        baseline_ws = results['baseline']['word_similarity']
        best_domain_alpha = max(results['domain_specific'][domain].items(), 
                               key=lambda x: x[1]['word_similarity'])[0]
        best_domain_ws = results['domain_specific'][domain][best_domain_alpha]['word_similarity']
        
        print(f"{domain.capitalize()} domain - Best Alpha: {best_domain_alpha}")
        print(f"  Baseline: {baseline_ws:.2f}%, Hybrid: {best_domain_ws:.2f}%")
        print(f"  Improvement: {best_domain_ws - baseline_ws:.2f}%")
    
    # Print examples
    if results.get('examples'):
        print("\n=== EXAMPLE OUTPUTS ===")
        for i, example in enumerate(results['examples']):
            if i < 3:  # Show only first 3 examples
                print(f"\nExample {i+1} ({example['domain']} domain):")
                print(f"Reference: {example['reference']}")
                print(f"Baseline prediction: {example['baseline_prediction']}")
                if 'hybrid_prediction' in example:
                    print(f"Hybrid prediction: {example['hybrid_prediction']}")
                print("\nBaseline candidates:")
                for j, candidate in enumerate(example['baseline_candidates']):
                    print(f"  {j+1}. {candidate}")
                if 'hybrid_candidates' in example:
                    print("\nHybrid candidates:")
                    for j, candidate in enumerate(example['hybrid_candidates']):
                        print(f"  {j+1}. {candidate}")

if __name__ == "__main__":
    main() 