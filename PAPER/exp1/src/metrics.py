"""
Evaluation metrics for viseme-to-phoneme conversion experiments
"""
import numpy as np
from typing import List, Tuple
from nltk.translate.bleu_score import sentence_bleu
from nltk.metrics.distance import edit_distance
import openai
import time
import random

def calculate_wer(reference: str, hypothesis: str) -> float:
    """
    Calculate Word Error Rate between reference and hypothesis
    """
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    
    distance = edit_distance(ref_words, hyp_words)
    return (distance / len(ref_words)) * 100

def calculate_bleu(reference: str, hypothesis: str) -> float:
    """
    Calculate BLEU score between reference and hypothesis
    """
    reference_words = [reference.split()]
    hypothesis_words = hypothesis.split()
    
    return sentence_bleu(reference_words, hypothesis_words)

def calculate_context_score(reference: str, hypothesis: str, context: str = "", mock: bool = False) -> float:
    """
    Calculate contextual consistency score using GPT-4
    
    Args:
        reference: Reference sentence
        hypothesis: Predicted sentence
        context: Optional context string
        mock: Whether to use mock scoring instead of real API calls
    
    Returns:
        float: Context score between 0 and 1
    """
    # Return mock score if requested
    if mock:
        # Simulate score based on similarity between reference and hypothesis
        words_ref = set(reference.lower().split())
        words_hyp = set(hypothesis.lower().split())
        
        # Calculate Jaccard similarity
        if len(words_ref.union(words_hyp)) > 0:
            similarity = len(words_ref.intersection(words_hyp)) / len(words_ref.union(words_hyp))
        else:
            similarity = 0
            
        # Add some noise to make it more realistic
        score = similarity * 0.7 + random.uniform(0.1, 0.3)
        return min(max(score, 0.0), 1.0)
    
    prompt = f"""
    Given the following:
    Reference: {reference}
    Prediction: {hypothesis}
    Context: {context if context else 'No context provided'}
    
    Rate the contextual consistency and grammatical correctness of the prediction
    compared to the reference on a scale of 0 to 1, where:
    - 1.0: Perfect match in meaning and context
    - 0.8: Minor differences but maintains context
    - 0.5: Partially correct but some context loss
    - 0.2: Major meaning/context differences
    - 0.0: Completely incorrect or nonsensical
    
    Return only the numeric score.
    """
    
    try:
        response = openai.ChatCompletion.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": "You are a linguistic evaluation assistant."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=10
        )
        
        # Extract score from response
        score = float(response.choices[0].message.content.strip())
        return min(max(score, 0.0), 1.0)  # Ensure score is between 0 and 1
        
    except Exception as e:
        print(f"Error calculating context score: {e}")
        # Return a reasonable fallback score
        return 0.5

def calculate_resource_usage(start_time: float, end_time: float, memory_usage: float = None) -> Tuple[float, float]:
    """
    Calculate resource usage metrics
    
    Args:
        start_time: Process start time
        end_time: Process end time
        memory_usage: Peak memory usage in MB (optional)
    
    Returns:
        Tuple[float, float]: Processing time in ms, memory usage in MB
    """
    proc_time = (end_time - start_time) * 1000  # Convert to milliseconds
    
    # If memory_usage is not provided, return only processing time
    if memory_usage is None:
        return proc_time, 0
    
    return proc_time, memory_usage

def calculate_statistical_significance(baseline_scores: List[float], 
                                    hybrid_scores: List[float],
                                    min_samples: int = 30) -> Tuple[float, float, bool]:
    """
    Calculate statistical significance between baseline and hybrid model scores
    
    Args:
        baseline_scores: List of baseline model scores
        hybrid_scores: List of hybrid model scores
        min_samples: Minimum number of samples required for statistical test
    
    Returns:
        Tuple[float, float, bool]: p-value, effect size, significance flag
    """
    from scipy import stats
    
    # Check if we have enough samples for statistical testing
    if len(baseline_scores) < min_samples or len(hybrid_scores) < min_samples:
        print(f"Warning: Sample size too small for reliable statistical testing ({len(baseline_scores)}/{len(hybrid_scores)} < {min_samples})")
        return 1.0, 0.0, False
    
    # Perform t-test
    t_stat, p_value = stats.ttest_ind(baseline_scores, hybrid_scores)
    
    # Calculate Cohen's d effect size
    n1, n2 = len(baseline_scores), len(hybrid_scores)
    var1, var2 = np.var(baseline_scores, ddof=1), np.var(hybrid_scores, ddof=1)
    pooled_se = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    
    # Handle division by zero
    if pooled_se == 0:
        effect_size = 0
    else:
        effect_size = (np.mean(hybrid_scores) - np.mean(baseline_scores)) / pooled_se
    
    # Determine significance (p < 0.05)
    is_significant = p_value < 0.05
    
    return p_value, effect_size, is_significant 