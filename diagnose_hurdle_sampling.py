#!/usr/bin/env python3
"""
Diagnostic script to analyze hurdle model sampling behavior.
This will help identify why we're not getting enough isolated nodes.
"""

import json
import numpy as np
import pandas as pd
from scipy.special import expit
from itertools import combinations
import matplotlib.pyplot as plt
from pathlib import Path

def load_hurdle_data():
    """Load hurdle model data and parameters."""
    # Load fitted model
    with open("outputs/data_analysis/hurdle_model_results.json", 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    alpha1 = results['fitted_parameters']['stage1_binary_logistic']['alpha1']
    beta1 = results['fitted_parameters']['stage1_binary_logistic']['beta1']
    dist_mean = results['model_statistics']['distance_mean']
    dist_std = results['model_statistics']['distance_std']
    
    # Load embeddings
    with open("data/processed/embeddings/bayesian_author_embeddings.json", 'r', encoding='utf-8') as f:
        embeddings_data = json.load(f)
    
    embeddings = {}
    for author_name, data in embeddings_data.items():
        embeddings[author_name] = np.array(data['posterior_mean'])
    
    return alpha1, beta1, dist_mean, dist_std, embeddings

def analyze_probability_distribution(alpha1, beta1, dist_mean, dist_std, embeddings):
    """Analyze the distribution of collaboration probabilities."""
    
    authors = list(embeddings.keys())
    probabilities = []
    distances = []
    
    print(f"Analyzing {len(authors)} authors ({len(authors)*(len(authors)-1)//2} possible pairs)")
    
    # Calculate probabilities for all pairs
    for i, author_i in enumerate(authors):
        for author_j in authors[i+1:]:
            # Calculate distance
            dist = np.linalg.norm(embeddings[author_i] - embeddings[author_j])
            dist_scaled = (dist - dist_mean) / dist_std
            
            # Calculate collaboration probability
            prob_exist = expit(alpha1 - beta1 * dist_scaled)
            
            probabilities.append(prob_exist)
            distances.append(dist)
    
    probabilities = np.array(probabilities)
    distances = np.array(distances)
    
    # Analysis
    print(f"\nProbability Distribution Analysis:")
    print(f"Mean probability: {np.mean(probabilities):.6f}")
    print(f"Median probability: {np.median(probabilities):.6f}")
    print(f"Min probability: {np.min(probabilities):.6f}")
    print(f"Max probability: {np.max(probabilities):.6f}")
    print(f"Std probability: {np.std(probabilities):.6f}")
    
    print(f"\nPercentiles:")
    for p in [1, 5, 10, 25, 50, 75, 90, 95, 99]:
        print(f"  {p}th percentile: {np.percentile(probabilities, p):.6f}")
    
    # Count expected isolated nodes
    print(f"\nExpected Outcomes (based on {len(authors)} authors):")
    
    # Simulate multiple times to see expected distribution
    n_simulations = 100
    isolated_counts = []
    total_edges_list = []
    
    for sim in range(n_simulations):
        edges = 0
        isolated_authors = set(authors)
        
        for prob in probabilities:
            if np.random.random() <= prob:
                edges += 1
        
        total_edges_list.append(edges)
    
    print(f"Expected edges per network: {np.mean(total_edges_list):.1f} ± {np.std(total_edges_list):.1f}")
    
    return probabilities, distances

def simulate_isolated_nodes(alpha1, beta1, dist_mean, dist_std, embeddings, n_simulations=10):
    """Simulate networks and count isolated nodes."""
    
    authors = list(embeddings.keys())
    isolated_counts = []
    degree_counts = []
    
    for sim in range(n_simulations):
        # Track degrees for each author
        degrees = {author: 0 for author in authors}
        
        for i, author_i in enumerate(authors):
            for author_j in authors[i+1:]:
                # Calculate distance and probability
                dist = np.linalg.norm(embeddings[author_i] - embeddings[author_j])
                dist_scaled = (dist - dist_mean) / dist_std
                prob_exist = expit(alpha1 - beta1 * dist_scaled)
                
                # Bernoulli trial
                if np.random.random() <= prob_exist:
                    degrees[author_i] += 1
                    degrees[author_j] += 1
        
        # Count isolated nodes (degree = 0)
        isolated_count = sum(1 for degree in degrees.values() if degree == 0)
        isolated_counts.append(isolated_count)
        degree_counts.append(list(degrees.values()))
    
    print(f"\nIsolated Nodes Analysis ({n_simulations} simulations):")
    print(f"Mean isolated nodes: {np.mean(isolated_counts):.1f} ± {np.std(isolated_counts):.1f}")
    print(f"Isolated node percentage: {np.mean(isolated_counts)/len(authors)*100:.1f}%")
    
    # Degree distribution
    all_degrees = [degree for sim_degrees in degree_counts for degree in sim_degrees]
    unique_degrees, counts = np.unique(all_degrees, return_counts=True)
    
    print(f"\nDegree Distribution:")
    for degree, count in zip(unique_degrees, counts):
        percentage = count / len(all_degrees) * 100
        print(f"  Degree {degree}: {count} authors ({percentage:.1f}%)")
    
    return isolated_counts, degree_counts

def create_visualization(probabilities, distances):
    """Create diagnostic visualizations."""
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 1. Probability distribution
    axes[0,0].hist(probabilities, bins=50, alpha=0.7, edgecolor='black')
    axes[0,0].set_xlabel('Collaboration Probability')
    axes[0,0].set_ylabel('Frequency')
    axes[0,0].set_title('Distribution of Collaboration Probabilities')
    axes[0,0].grid(True, alpha=0.3)
    
    # 2. Distance vs Probability
    axes[0,1].scatter(distances, probabilities, alpha=0.5, s=1)
    axes[0,1].set_xlabel('Distance')
    axes[0,1].set_ylabel('Collaboration Probability')
    axes[0,1].set_title('Distance vs Collaboration Probability')
    axes[0,1].grid(True, alpha=0.3)
    
    # 3. Log-scale probability distribution
    axes[1,0].hist(np.log10(probabilities + 1e-10), bins=50, alpha=0.7, edgecolor='black')
    axes[1,0].set_xlabel('Log10(Collaboration Probability)')
    axes[1,0].set_ylabel('Frequency')
    axes[1,0].set_title('Log-scale Probability Distribution')
    axes[1,0].grid(True, alpha=0.3)
    
    # 4. Cumulative probability
    sorted_probs = np.sort(probabilities)
    cumulative = np.arange(1, len(sorted_probs) + 1) / len(sorted_probs)
    axes[1,1].plot(sorted_probs, cumulative)
    axes[1,1].set_xlabel('Collaboration Probability')
    axes[1,1].set_ylabel('Cumulative Proportion')
    axes[1,1].set_title('Cumulative Distribution of Probabilities')
    axes[1,1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('outputs/figures/hurdle_sampling_diagnostic.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Diagnostic plots saved to outputs/figures/hurdle_sampling_diagnostic.png")

def main():
    """Main diagnostic function."""
    print("Hurdle Model Sampling Diagnostic")
    print("=" * 50)
    
    # Load data
    alpha1, beta1, dist_mean, dist_std, embeddings = load_hurdle_data()
    
    print(f"Model parameters:")
    print(f"  α₁ = {alpha1:.4f}")
    print(f"  β₁ = {beta1:.4f}")
    print(f"  Distance mean = {dist_mean:.4f}")
    print(f"  Distance std = {dist_std:.4f}")
    
    # Analyze probability distribution
    probabilities, distances = analyze_probability_distribution(alpha1, beta1, dist_mean, dist_std, embeddings)
    
    # Simulate isolated nodes
    isolated_counts, degree_counts = simulate_isolated_nodes(alpha1, beta1, dist_mean, dist_std, embeddings)
    
    # Create visualizations
    create_visualization(probabilities, distances)
    
    print(f"\n" + "=" * 50)
    print("DIAGNOSTIC COMPLETE")
    print("=" * 50)

if __name__ == "__main__":
    main()