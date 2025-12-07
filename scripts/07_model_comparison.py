#!/usr/bin/env python3
"""
Direct Model Comparison: Poisson vs Negative Binomial

This script runs both the Poisson and Negative Binomial models and provides
a comprehensive comparison of their performance, fit quality, and generated graphs.

Usage:
    python 07_model_comparison.py

This will:
1. Run the Poisson collaboration inference model
2. Run the Negative Binomial collaboration inference model  
3. Compare their fitted parameters and performance metrics
4. Generate synthetic graphs using both models
5. Compare the generated graphs with the real network
6. Provide recommendations on which model performs better
"""

import sys
import os
import subprocess
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# =================CONFIGURATION=================
OUTPUT_DIR = "outputs/figures/model_comparison"
COMPARISON_REPORT_PATH = "outputs/data_analysis/model_comparison_report.json"

# Script paths
POISSON_SCRIPT = "scripts/05_collaboration_inference_complete.py"
NEG_BINOMIAL_SCRIPT = "scripts/05_collaboration_inference_negative_binomial.py"
POISSON_SAMPLING_SCRIPT = "scripts/06_graph_sampling_comparison.py"
NEG_BINOMIAL_SAMPLING_SCRIPT = "scripts/06_negative_binomial_graph_sampling.py"
# ===============================================

def run_script(script_path, description):
    """Run a Python script and capture its output."""
    print(f"\n{'='*60}")
    print(f"RUNNING: {description}")
    print(f"Script: {script_path}")
    print(f"{'='*60}")
    
    try:
        result = subprocess.run([sys.executable, script_path], 
                              capture_output=True, 
                              text=True, 
                              cwd=os.getcwd())
        
        if result.returncode == 0:
            print("✓ Script completed successfully")
            if result.stdout:
                print("Output:")
                print(result.stdout[-1000:])  # Show last 1000 chars
        else:
            print("⚠️  Script completed with warnings/errors")
            if result.stdout:
                print("Stdout:")
                print(result.stdout[-1000:])
            if result.stderr:
                print("Stderr:")
                print(result.stderr[-1000:])
                
        return result.returncode == 0
        
    except Exception as e:
        print(f"❌ Error running script: {e}")
        return False

def load_model_results():
    """Load results from both models."""
    poisson_results = None
    nb_results = None
    
    # Load Poisson results
    poisson_path = "outputs/data_analysis/collaboration_inference_complete_results.json"
    if os.path.exists(poisson_path):
        with open(poisson_path, 'r') as f:
            poisson_results = json.load(f)
        print(f"✓ Loaded Poisson model results from {poisson_path}")
    else:
        print(f"⚠️  Poisson results not found at {poisson_path}")
    
    # Load Negative Binomial results
    nb_path = "outputs/data_analysis/collaboration_inference_negative_binomial_results.json"
    if os.path.exists(nb_path):
        with open(nb_path, 'r') as f:
            nb_results = json.load(f)
        print(f"✓ Loaded Negative Binomial results from {nb_path}")
    else:
        print(f"⚠️  Negative Binomial results not found at {nb_path}")
    
    return poisson_results, nb_results

def compare_model_performance(poisson_results, nb_results):
    """Compare the performance metrics of both models."""
    comparison = {}
    
    if poisson_results and nb_results:
        # Basic model comparison
        comparison['poisson'] = {
            'log_likelihood': poisson_results.get('log_likelihood', 0),
            'aic': poisson_results.get('aic', 0),
            'model_type': 'Poisson',
            'n_parameters': 4
        }
        
        comparison['negative_binomial'] = {
            'log_likelihood': nb_results.get('log_likelihood', 0),
            'aic': nb_results.get('aic', 0),
            'model_type': 'Negative Binomial',
            'n_parameters': 5,
            'theta': nb_results.get('fitted_parameters', {}).get('theta', 0)
        }
        
        # Model selection criteria
        poisson_aic = comparison['poisson']['aic']
        nb_aic = comparison['negative_binomial']['aic']
        
        comparison['model_selection'] = {
            'better_aic': 'Negative Binomial' if nb_aic < poisson_aic else 'Poisson',
            'aic_difference': abs(nb_aic - poisson_aic),
            'aic_improvement': poisson_aic - nb_aic if nb_aic < poisson_aic else None
        }
        
        # Parameter comparison
        if 'fitted_parameters' in poisson_results and 'fitted_parameters' in nb_results:
            comparison['parameters'] = {
                'poisson': poisson_results['fitted_parameters'],
                'negative_binomial': nb_results['fitted_parameters']
            }
        
        # Hypothesis testing results
        if 'interpretation' in poisson_results and 'interpretation' in nb_results:
            comparison['hypothesis_results'] = {
                'poisson': poisson_results['interpretation'],
                'negative_binomial': nb_results['interpretation']
            }
    
    return comparison

def plot_model_comparison(poisson_results, nb_results, output_dir):
    """Create comprehensive comparison plots."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Create comparison plots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Poisson vs Negative Binomial Model Comparison', fontsize=16, fontweight='bold')
    
    if poisson_results and nb_results:
        # Plot 1: AIC Comparison
        ax1 = axes[0, 0]
        models = ['Poisson', 'Negative Binomial']
        aic_values = [poisson_results['aic'], nb_results['aic']]
        colors = ['lightblue', 'lightcoral']
        
        bars = ax1.bar(models, aic_values, color=colors, alpha=0.7, edgecolor='black')
        ax1.set_ylabel('AIC (Lower is Better)')
        ax1.set_title('Model Selection: AIC Comparison')
        ax1.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars, aic_values):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                    f'{value:.1f}', ha='center', va='bottom')
        
        # Plot 2: Log-Likelihood Comparison
        ax2 = axes[0, 1]
        ll_values = [poisson_results['log_likelihood'], nb_results['log_likelihood']]
        
        bars = ax2.bar(models, ll_values, color=colors, alpha=0.7, edgecolor='black')
        ax2.set_ylabel('Log-Likelihood (Higher is Better)')
        ax2.set_title('Model Fit: Log-Likelihood Comparison')
        ax2.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars, ll_values):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + abs(height)*0.01,
                    f'{value:.1f}', ha='center', va='bottom')
        
        # Plot 3: Parameter Comparison (w_diff - the critical parameter)
        ax3 = axes[1, 0]
        if 'fitted_parameters' in poisson_results and 'fitted_parameters' in nb_results:
            w_diff_poisson = poisson_results['fitted_parameters']['w_diff']
            w_diff_nb = nb_results['fitted_parameters']['w_diff']
            
            w_diff_values = [w_diff_poisson, w_diff_nb]
            
            bars = ax3.bar(models, w_diff_values, color=colors, alpha=0.7, edgecolor='black')
            ax3.set_ylabel('w_diff (Status Gap Effect)')
            ax3.set_title('Critical Parameter: Status Gap Effect')
            ax3.axhline(y=0, color='red', linestyle='--', alpha=0.5, label='No Effect')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # Add value labels on bars
            for bar, value in zip(bars, w_diff_values):
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width()/2., height + abs(height)*0.01,
                        f'{value:.4f}', ha='center', va='bottom')
        
        # Plot 4: Model Complexity vs Fit
        ax4 = axes[1, 1]
        complexity = [4, 5]  # Number of parameters
        fit_quality = [poisson_results['log_likelihood'], nb_results['log_likelihood']]
        
        scatter = ax4.scatter(complexity, fit_quality, c=['blue', 'red'], s=100, alpha=0.7)
        ax4.set_xlabel('Number of Parameters')
        ax4.set_ylabel('Log-Likelihood')
        ax4.set_title('Model Complexity vs Fit Quality')
        ax4.grid(True, alpha=0.3)
        
        # Add labels
        for i, model in enumerate(['Poisson', 'Negative Binomial']):
            ax4.annotate(model, (complexity[i], fit_quality[i]), 
                        xytext=(10, 10), textcoords='offset points')
    
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, 'model_performance_comparison.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Performance comparison plot saved to {save_path}")
    
    return save_path

def generate_comparison_report(comparison, output_path):
    """Generate a detailed comparison report."""
    
    report = {
        'comparison_timestamp': pd.Timestamp.now().isoformat(),
        'summary': {},
        'detailed_comparison': comparison,
        'recommendations': []
    }
    
    if 'model_selection' in comparison:
        ms = comparison['model_selection']
        report['summary'] = {
            'better_model': ms['better_aic'],
            'aic_difference': ms['aic_difference'],
            'conclusion': 'Negative Binomial recommended' if ms['better_aic'] == 'Negative Binomial' else 'Poisson sufficient'
        }
        
        # Generate recommendations
        if ms['better_aic'] == 'Negative Binomial':
            report['recommendations'].append("Negative Binomial model provides better fit to the data")
            report['recommendations'].append("Data shows overdispersion that Poisson cannot handle")
            report['recommendations'].append("Use Negative Binomial for final analysis and predictions")
        else:
            report['recommendations'].append("Poisson model is sufficient for this dataset")
            report['recommendations'].append("No significant overdispersion detected")
            report['recommendations'].append("Use simpler Poisson model for interpretability")
        
        # Add interpretation comparison
        if 'hypothesis_results' in comparison:
            poisson_hyp = comparison['hypothesis_results']['poisson']
            nb_hyp = comparison['hypothesis_results']['negative_binomial']
            
            report['hypothesis_consistency'] = {
                'poisson_conclusion': poisson_hyp.get('scientific_conclusion', 'Unknown'),
                'nb_conclusion': nb_hyp.get('scientific_conclusion', 'Unknown'),
                'consistent': poisson_hyp.get('scientific_conclusion') == nb_hyp.get('scientific_conclusion'),
                'w_diff_comparison': {
                    'poisson_w_diff': poisson_hyp.get('w_diff_value', 0),
                    'nb_w_diff': nb_hyp.get('w_diff_value', 0)
                }
            }
    
    # Save report
    with open(output_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"✓ Comparison report saved to {output_path}")
    return report

def print_summary(comparison):
    """Print a summary of the comparison to console."""
    print("\n" + "="*60)
    print("MODEL COMPARISON SUMMARY")
    print("="*60)
    
    if 'model_selection' in comparison:
        ms = comparison['model_selection']
        print(f"Better Model (AIC): {ms['better_aic']}")
        print(f"AIC Difference: {ms['aic_difference']:.2f}")
        
        if ms['aic_improvement']:
            print(f"AIC Improvement: {ms['aic_difference']:.2f} points")
    
    if 'hypothesis_results' in comparison:
        print("\nHypothesis Testing Results:")
        hyp = comparison['hypothesis_results']
        print(f"  Poisson: {hyp['poisson']['scientific_conclusion']}")
        print(f"  Negative Binomial: {hyp['negative_binomial']['scientific_conclusion']}")
    
    print("\nRecommendations:")
    if 'negative_binomial' in comparison:
        nb_params = comparison.get('parameters', {}).get('negative_binomial', {})
        theta = nb_params.get('theta', 0)
        if theta < 5:
            print("  • High overdispersion detected (θ < 5) - Negative Binomial strongly recommended")
        else:
            print("  • Low overdispersion detected (θ > 5) - Both models acceptable")
    
    print("="*60)

def main():
    """Main execution function."""
    print("="*80)
    print("POISSON vs NEGATIVE BINOMIAL MODEL COMPARISON")
    print("="*80)
    
    # Step 1: Run Poisson model
    if not run_script(POISSON_SCRIPT, "Poisson Collaboration Inference"):
        print("❌ Poisson model failed. Continuing with existing results if available...")
    
    # Step 2: Run Negative Binomial model
    if not run_script(NEG_BINOMIAL_SCRIPT, "Negative Binomial Collaboration Inference"):
        print("❌ Negative Binomial model failed. Continuing with existing results if available...")
    
    # Step 3: Load results
    print("\nLoading model results...")
    poisson_results, nb_results = load_model_results()
    
    if not poisson_results and not nb_results:
        print("❌ No model results found. Please run the individual models first.")
        return
    
    # Step 4: Compare models
    print("\nComparing model performance...")
    comparison = compare_model_performance(poisson_results, nb_results)
    
    # Step 5: Generate plots
    print("\nGenerating comparison plots...")
    plot_path = plot_model_comparison(poisson_results, nb_results, OUTPUT_DIR)
    
    # Step 6: Generate report
    print("\nGenerating comparison report...")
    report = generate_comparison_report(comparison, COMPARISON_REPORT_PATH)
    
    # Step 7: Print summary
    print_summary(comparison)
    
    # Step 8: Optional - Run graph sampling for visual comparison
    run_sampling = input("\nRun graph sampling comparison? (y/N): ").lower().strip()
    if run_sampling == 'y':
        print("\nRunning graph sampling comparison...")
        
        if nb_results:
            run_script(NEG_BINOMIAL_SAMPLING_SCRIPT, "Negative Binomial Graph Sampling")
        
        if poisson_results:
            run_script(POISSON_SAMPLING_SCRIPT, "Poisson Graph Sampling")
    
    print(f"\n{'='*80}")
    print("MODEL COMPARISON COMPLETE")
    print("="*80)
    print(f"Results directory: {OUTPUT_DIR}")
    print(f"Report: {COMPARISON_REPORT_PATH}")
    print(f"Plot: {plot_path}")

if __name__ == "__main__":
    main()