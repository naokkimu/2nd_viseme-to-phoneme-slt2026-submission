"""
Plot experiment results to visualize the performance comparison.
"""
import json
import os
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Set style
plt.style.use('seaborn-v0_8-whitegrid')


def load_results(results_file='PAPER/exp1/results/simple_test_results.json'):
    """Load the experiment results from JSON file."""
    with open(results_file, 'r') as f:
        results = json.load(f)
    return results


def plot_overall_performance(results, output_dir='PAPER/exp1/figures'):
    """Plot overall performance comparison."""
    # Create output directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Extract data
    models = ['Baseline']
    wer_values = [100 - results['baseline']['word_similarity']]
    bleu_values = [results['baseline']['word_similarity']]
    context_values = [results['baseline']['context_score']]
    
    for alpha in sorted(results['hybrid'].keys(), key=float):
        models.append(f'Hybrid (α={alpha})')
        wer_values.append(100 - results['hybrid'][alpha]['word_similarity'])
        bleu_values.append(results['hybrid'][alpha]['word_similarity'])
        context_values.append(results['hybrid'][alpha]['context_score'])
    
    # Create figure for WER
    plt.figure(figsize=(10, 6))
    bars = plt.bar(models, wer_values, color='skyblue')
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                 f'{height:.2f}%', ha='center', va='bottom', fontweight='bold')
    
    plt.title('Word Error Rate (WER) Comparison', fontsize=16)
    plt.ylabel('WER (%)', fontsize=14)
    plt.xticks(rotation=45, ha='right', fontsize=12)
    plt.ylim(0, max(wer_values) * 1.2)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'wer_comparison.png'), dpi=300)
    
    # Create figure for BLEU Score
    plt.figure(figsize=(10, 6))
    bars = plt.bar(models, bleu_values, color='lightgreen')
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                 f'{height:.2f}%', ha='center', va='bottom', fontweight='bold')
    
    plt.title('Word Match Rate Comparison', fontsize=16)
    plt.ylabel('Word Match Rate (%)', fontsize=14)
    plt.xticks(rotation=45, ha='right', fontsize=12)
    plt.ylim(0, 105)  # Maximum value is 100%
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'word_match_comparison.png'), dpi=300)


def plot_domain_performance(results, output_dir='PAPER/exp1/figures'):
    """Plot domain-specific performance."""
    if 'domain_specific' not in results:
        print("No domain-specific results found.")
        return
    
    domains = results['domain_specific'].keys()
    baseline_wer = 100 - results['baseline']['word_similarity']
    
    domain_data = {}
    for domain in domains:
        domain_data[domain] = {'alphas': [], 'wer': []}
        for alpha in sorted(results['domain_specific'][domain].keys(), key=float):
            domain_data[domain]['alphas'].append(f'α={alpha}')
            domain_wer = 100 - results['domain_specific'][domain][alpha]['word_similarity']
            domain_data[domain]['wer'].append(domain_wer)
    
    # Plot domain-specific performance
    plt.figure(figsize=(12, 7))
    
    # Set width of bars
    bar_width = 0.2
    r = np.arange(len(domain_data[list(domains)[0]]['alphas']))
    
    # Create bars
    for i, domain in enumerate(domains):
        bars = plt.bar(r + i*bar_width, domain_data[domain]['wer'], width=bar_width, 
                      label=domain.capitalize(), alpha=0.7)
        
        # Add baseline reference line
        plt.axhline(y=baseline_wer, color='red', linestyle='--', 
                   label=f'Baseline ({baseline_wer:.2f}%)' if i == 0 else "")
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{height:.1f}%', ha='center', va='bottom', fontsize=9)
    
    # Add labels and legend
    plt.xlabel('Alpha Value', fontsize=14)
    plt.ylabel('WER (%)', fontsize=14)
    plt.title('WER by Domain and Alpha Value', fontsize=16)
    plt.xticks(r + bar_width, domain_data[list(domains)[0]]['alphas'], fontsize=12)
    plt.legend()
    plt.ylim(0, baseline_wer * 1.2)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'domain_wer_comparison.png'), dpi=300)


def plot_alpha_impact(results, output_dir='PAPER/exp1/figures'):
    """Plot the impact of alpha values on performance metrics."""
    # Extract alphas and metrics
    alphas = sorted([float(a) for a in results['hybrid'].keys()])
    wer_values = [100 - results['hybrid'][str(a)]['word_similarity'] for a in alphas]
    context_values = [results['hybrid'][str(a)]['context_score'] for a in alphas]
    
    # Create figure
    plt.figure(figsize=(10, 6))
    
    # Plot WER
    plt.plot(alphas, wer_values, 'o-', color='blue', linewidth=2, label='WER (%)')
    
    # Add second y-axis for context score
    ax2 = plt.twinx()
    ax2.plot(alphas, context_values, 's-', color='green', linewidth=2, label='Context Score')
    
    # Add baseline reference
    baseline_wer = 100 - results['baseline']['word_similarity']
    plt.axhline(y=baseline_wer, color='red', linestyle='--', label=f'Baseline WER ({baseline_wer:.2f}%)')
    
    # Add labels
    plt.xlabel('Alpha Value (α)', fontsize=14)
    plt.ylabel('WER (%)', fontsize=14)
    ax2.set_ylabel('Context Score', fontsize=14)
    plt.title('Effect of Alpha Value on Model Performance', fontsize=16)
    
    # Add legend
    lines1, labels1 = plt.gca().get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'alpha_impact.png'), dpi=300)


def plot_examples(results, output_dir='PAPER/exp1/figures'):
    """Visualize some example predictions."""
    if 'examples' not in results or not results['examples']:
        print("No examples found in results.")
        return
    
    # Take first 3 examples
    examples = results['examples'][:3]
    
    # Create a visualization of the examples
    plt.figure(figsize=(15, 10))
    
    for i, example in enumerate(examples):
        plt.subplot(3, 1, i+1)
        
        # Get data
        reference = example['reference']
        baseline = example['baseline_prediction']
        hybrid = example.get('hybrid_prediction', '')
        
        # Calculate match percentages
        ref_words = reference.split()
        baseline_match = sum(1 for rw, bw in zip(ref_words, baseline.split()) 
                            if rw.lower() == bw.lower()) / len(ref_words) * 100
        
        hybrid_match = 0
        if hybrid:
            hybrid_match = sum(1 for rw, hw in zip(ref_words, hybrid.split())
                              if rw.lower() == hw.lower()) / len(ref_words) * 100
        
        # Create horizontal bar chart
        labels = ['Reference', 'Baseline', 'Hybrid']
        match_values = [100, baseline_match, hybrid_match]
        colors = ['lightgray', 'salmon', 'lightgreen']
        
        bars = plt.barh(labels, match_values, color=colors)
        
        # Add text for the example sentences
        texts = [reference, baseline, hybrid]
        for j, (bar, text) in enumerate(zip(bars, texts)):
            plt.text(5, j, text, va='center', fontsize=10)
            plt.text(bar.get_width() + 1, j, f'{match_values[j]:.1f}%', 
                    va='center', fontweight='bold')
        
        plt.xlim(0, 110)
        plt.title(f'Example {i+1} - {example.get("domain", "").capitalize()} Domain')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'example_predictions.png'), dpi=300)


def main():
    """Main function to create all plots."""
    results = load_results()
    
    plot_overall_performance(results)
    plot_domain_performance(results)
    plot_alpha_impact(results)
    plot_examples(results)
    
    print("All plots have been generated in PAPER/exp1/figures/")


if __name__ == '__main__':
    main() 