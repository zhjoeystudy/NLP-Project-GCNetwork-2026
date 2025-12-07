#!/usr/bin/env python3
"""
Analyze Predicted Weights from Complete Collaboration Model

This script examines the predicted collaboration rates (λ) for all author pairs
and analyzes the distribution of expected vs. observed weights.
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import combinations
import os

def load_fitted_model():
    """Load the fitted model parameters."""
    with open('outputs/data_analysis/collaboration_inference_complete_results.json', 'r') as f:
        results = json.load(f)
    
    params = results['fitted_parameters']
    return {
        'alpha': params['alpha'],
        'beta': params['beta'],
        'w_sum': params['w_sum'],
        'w_diff': params['w_diff']
    }

def load_data():
    """Load required data files."""
    
    # Load embeddings
    with open('data/processed/embeddings/bayesian_author_embeddings.json', 'r', encoding='utf-8') as f:
        embeddings_data = json.load(f)
    
    embeddings = {}
    for author_name, data in embeddings_data.items():
        embeddings[author_name] = np.array(data['posterior_mean'])
    
    # Load collaborations
    collaborations = pd.read_csv('data/processed/graphs/collaborations.csv')
    
    # Load metadata
    with open('data/processed/authors_metadata_summary.json', 'r', encoding='utf-8') as f:
        metadata = json.load(f)
    
    authors_metadata = metadata['authors_metadata']
    ri_dict = {}
    for author_name, data in authors_metadata.items():
        normalized_name = author_name.replace(' ', '_')
        ri_dict[normalized_name] = data.get('research_influence', 0.0)
        ri_dict[author_name] = data.get('research_influence', 0.0)
    
    return embeddings, collaborations, ri_dict

def calculate_distance_stats(embeddings, ri_dict):
    """Calculate distance statistics for normalization."""
    
    all_distances = []
    all_pairs = []
    
    for author_i, author_j in combinations(list(embeddings.keys()), 2):
        if author_i not in ri_dict or author_j not in ri_dict:
            continue
            
        z_i = embeddings[author_i]
        z_j = embeddings[author_j]
        
        raw_distance = np.linalg.norm(z_i - z_j)
        all_distances.append(raw_distance)
        all_pairs.append((author_i, author_j))
    
    dist_mean = np.mean(all_distances)
    dist_std = np.std(all_distances)
    
    return all_distances, all_pairs, dist_mean, dist_std

def predict_weights(params, embeddings, ri_dict, dist_mean, dist_std, all_pairs):
    """Calculate predicted collaboration rates for all pairs."""
    
    predictions = []
    
    for author_i, author_j in all_pairs:
        if author_i not in embeddings or author_j not in embeddings:
            continue
        if author_i not in ri_dict or author_j not in ri_dict:
            continue
        
        z_i = embeddings[author_i]
        z_j = embeddings[author_j]
        ri_i = ri_dict[author_i]
        ri_j = ri_dict[author_j]
        
        raw_distance = np.linalg.norm(z_i - z_j)
        d_ij = (raw_distance - dist_mean) / dist_std
        
        sum_ri = ri_i + ri_j
        diff_ri = abs(ri_i - ri_j)
        
        # Calculate predicted λ
        lambda_ij = np.exp(params['alpha'] - params['beta'] * d_ij + 
                          params['w_sum'] * sum_ri + 
                          params['w_diff'] * diff_ri)
        
        predictions.append({
            'author_i': author_i,
            'author_j': author_j,
            'predicted_lambda': lambda_ij,
            'raw_distance': raw_distance,
            'ri_i': ri_i,
            'ri_j': ri_j
        })
    
    return predictions

def analyze_predictions(predictions, collaborations):
    """Analyze predicted weights vs. observed weights."""
    
    df_pred = pd.DataFrame(predictions)
    
    # Get observed collaborations dictionary
    observed_collabs = {}
    for _, edge in collaborations.iterrows():
        source, target = edge['Source'], edge['Target']
        weight = edge['Weight']
        observed_collabs[(source, target)] = weight
        observed_collabs[(target, source)] = weight
    
    # Add observed weight column
    df_pred['observed_weight'] = df_pred.apply(
        lambda row: observed_collabs.get((row['author_i'], row['author_j']), 0), axis=1
    )
    df_pred['has_observed_collaboration'] = df_pred['observed_weight'] > 0
    
    print("="*60)
    print("PREDICTED WEIGHTS ANALYSIS")
    print("="*60)
    
    print(f"Total pairs analyzed: {len(df_pred):,}")
    print(f"Total predicted λ sum: {df_pred['predicted_lambda'].sum():.2f}")
    print(f"Expected edges (sum of λ): {df_pred['predicted_lambda'].sum():.1f}")
    print(f"Observed collaborations: {len(df_pred[df_pred['has_observed_collaboration']]):,}")
    
    # Weight distribution analysis
    print(f"\nPredicted λ Distribution:")
    print(f"  Min: {df_pred['predicted_lambda'].min():.6f}")
    print(f"  25th percentile: {df_pred['predicted_lambda'].quantile(0.25):.6f}")
    print(f"  Median: {df_pred['predicted_lambda'].median():.6f}")
    print(f"  75th percentile: {df_pred['predicted_lambda'].quantile(0.75):.6f}")
    print(f"  95th percentile: {df_pred['predicted_lambda'].quantile(0.95):.6f}")
    print(f"  Max: {df_pred['predicted_lambda'].max():.6f}")
    
    # Count pairs with λ > threshold
    thresholds = [0.001, 0.01, 0.1, 0.5, 1.0]
    print(f"\nPairs with λ > threshold:")
    for thresh in thresholds:
        count = len(df_pred[df_pred['predicted_lambda'] > thresh])
        print(f"  λ > {thresh:5.3f}: {count:4d} pairs ({count/len(df_pred)*100:.1f}%)")
    
    # Top predictions
    print(f"\nTop 10 Predicted Collaborations (highest λ):")
    top_predictions = df_pred.nlargest(10, 'predicted_lambda')
    for i, row in top_predictions.iterrows():
        obs_weight = row['observed_weight']
        status = f"[OBSERVED: {obs_weight}]" if obs_weight > 0 else "[NOT OBSERVED]"
        print(f"  {row['author_i']} ↔ {row['author_j']}")
        print(f"    λ = {row['predicted_lambda']:.4f}, Distance = {row['raw_distance']:.2f} {status}")
    
    # Observed collaborations analysis
    print(f"\nObserved Collaborations Analysis:")
    observed = df_pred[df_pred['has_observed_collaboration']]
    if len(observed) > 0:
        print(f"  Number of observed pairs: {len(observed)}")
        print(f"  Average observed weight: {observed['observed_weight'].mean():.2f}")
        print(f"  Observed weight range: {observed['observed_weight'].min()}-{observed['observed_weight'].max()}")
        print(f"  Average predicted λ for observed: {observed['predicted_lambda'].mean():.4f}")
        print(f"  Correlation (obs_weight vs λ): {observed['observed_weight'].corr(observed['predicted_lambda']):.3f}")
    
    return df_pred

def create_visualization(df_pred):
    """Create visualizations of predicted vs. observed weights."""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Histogram of predicted λ values
    axes[0, 0].hist(df_pred['predicted_lambda'], bins=50, alpha=0.7, edgecolor='black')
    axes[0, 0].set_xlabel('Predicted λ')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Distribution of Predicted Collaboration Rates (λ)')
    axes[0, 0].set_yscale('log')
    
    # 2. Log-scale histogram
    log_lambdas = np.log10(df_pred['predicted_lambda'] + 1e-10)
    axes[0, 1].hist(log_lambdas, bins=50, alpha=0.7, edgecolor='black')
    axes[0, 1].set_xlabel('log₁₀(λ)')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Log-Scale Distribution of Predicted λ')
    
    # 3. Predicted λ vs Raw Distance
    axes[1, 0].scatter(df_pred['raw_distance'], df_pred['predicted_lambda'], alpha=0.6)
    axes[1, 0].set_xlabel('Raw Distance')
    axes[1, 0].set_ylabel('Predicted λ')
    axes[1, 0].set_title('Predicted λ vs. Author Distance')
    axes[1, 0].set_yscale('log')
    
    # 4. Comparison of observed vs predicted for observed collaborations
    observed = df_pred[df_pred['has_observed_collaboration']]
    if len(observed) > 0:
        axes[1, 1].scatter(observed['observed_weight'], observed['predicted_lambda'], alpha=0.7)
        axes[1, 1].set_xlabel('Observed Weight')
        axes[1, 1].set_ylabel('Predicted λ')
        axes[1, 1].set_title('Observed Weight vs. Predicted λ\n(for Observed Collaborations)')
        axes[1, 1].set_yscale('log')
        
        # Add diagonal line
        max_val = max(observed['observed_weight'].max(), observed['predicted_lambda'].max())
        axes[1, 1].plot([0, max_val], [0, max_val], 'r--', alpha=0.5, label='Perfect Prediction')
        axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig('outputs/figures/collaboration_model_validation.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ Visualization saved: outputs/figures/collaboration_model_validation.png")
    
    return fig

def main():
    """Main execution function."""
    
    print("Loading fitted model parameters...")
    params = load_fitted_model()
    print(f"Parameters: α={params['alpha']:.3f}, β={params['beta']:.3f}, w_sum={params['w_sum']:.3f}, w_diff={params['w_diff']:.3f}")
    
    print("\nLoading data...")
    embeddings, collaborations, ri_dict = load_data()
    
    print("Calculating distance statistics...")
    all_distances, all_pairs, dist_mean, dist_std = calculate_distance_stats(embeddings, ri_dict)
    print(f"Distance stats: mean={dist_mean:.4f}, std={dist_std:.4f}")
    
    print("Predicting weights for all pairs...")
    predictions = predict_weights(params, embeddings, ri_dict, dist_mean, dist_std, all_pairs)
    
    print("Analyzing predictions...")
    df_pred = analyze_predictions(predictions, collaborations)
    
    print("\nCreating visualizations...")
    create_visualization(df_pred)
    
    # Save detailed results
    df_pred.to_csv('outputs/data_analysis/predicted_weights_analysis.csv', index=False)
    print(f"✓ Detailed results saved: outputs/data_analysis/predicted_weights_analysis.csv")

if __name__ == "__main__":
    main()