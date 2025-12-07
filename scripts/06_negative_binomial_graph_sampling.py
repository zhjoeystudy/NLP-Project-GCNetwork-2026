#!/usr/bin/env python3
"""
Negative Binomial Graph Sampling and Comparison Script

This script implements graph sampling using the Negative Binomial model
for comparison with the existing Poisson model sampling.

This allows direct comparison of the two approaches in terms of:
1. Model fit quality
2. Generated graph characteristics  
3. Ability to reproduce real network properties
"""

import json
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import combinations
from tqdm import tqdm
import os
from pathlib import Path

# =================CONFIGURATION=================
REAL_GRAPH_PATH = "data/processed/graphs/faculty_network.graphml"
NEG_BINOMIAL_MODEL_PARAMS_PATH = "outputs/data_analysis/collaboration_inference_negative_binomial_results.json"
POISSON_MODEL_PARAMS_PATH = "outputs/data_analysis/collaboration_inference_complete_results.json"
EMBEDDINGS_PATH = "data/processed/embeddings/bayesian_author_embeddings.json"
FEATURES_PATH = "data/processed/influence_analysis.json"
OUTPUT_DIR = "outputs/figures/negative_binomial_comparison"
# ===============================================

def load_data():
    """Load real graph, model params, and author features."""
    print("Loading data...")
    G_real = nx.read_graphml(REAL_GRAPH_PATH)
    
    # Load Negative Binomial model results
    with open(NEG_BINOMIAL_MODEL_PARAMS_PATH, 'r') as f:
        nb_results = json.load(f)
        nb_coeffs = {
            'alpha': nb_results['fitted_parameters']['alpha'],
            'beta': nb_results['fitted_parameters']['beta'], 
            'w_sum': nb_results['fitted_parameters']['w_sum'],
            'w_diff': nb_results['fitted_parameters']['w_diff'],
            'theta': nb_results['fitted_parameters']['theta']
        }
    
    # Load Poisson model results for comparison
    try:
        with open(POISSON_MODEL_PARAMS_PATH, 'r') as f:
            poisson_results = json.load(f)
            poisson_coeffs = {
                'alpha': poisson_results['fitted_parameters']['alpha'],
                'beta': poisson_results['fitted_parameters']['beta'], 
                'w_sum': poisson_results['fitted_parameters']['w_sum'],
                'w_diff': poisson_results['fitted_parameters']['w_diff']
            }
    except FileNotFoundError:
        print("⚠️  Poisson model results not found. Skipping comparison.")
        poisson_coeffs = None

    with open(EMBEDDINGS_PATH, 'r') as f:
        embeddings = json.load(f)

    with open(FEATURES_PATH, 'r') as f:
        influence_data = json.load(f)

    return G_real, nb_coeffs, poisson_coeffs, embeddings, influence_data

def calculate_distance_statistics(authors, embeddings):
    """Calculate distance statistics for standardization."""
    distances = []
    
    for u, v in combinations(authors, 2):
        if u in embeddings and v in embeddings:
            z_u = np.array(embeddings[u]['posterior_mean'])
            z_v = np.array(embeddings[v]['posterior_mean'])
            dist = np.linalg.norm(z_u - z_v)
            distances.append(dist)
    
    if len(distances) == 0:
        return 8.3733, 2.1847  # Fallback to complete model stats
    
    return np.mean(distances), np.std(distances)

def extract_influence_scores(authors, influence_data):
    """Extract influence scores for all authors."""
    ri_map = {}
    
    # First, try to get from author_details (contains all authors)
    if 'author_details' in influence_data:
        for author in authors:
            if author in influence_data['author_details']:
                # Handle both 'score' and 'influence_score' keys
                author_details = influence_data['author_details'][author]
                ri_map[author] = author_details.get('score', author_details.get('influence_score', 0.0))
            else:
                ri_map[author] = 0.0
    else:
        # Fallback: search in top_influential_authors list
        for author in authors:
            # Find author in top influential authors list
            for author_data in influence_data.get('top_influential_authors', []):
                if author_data['name'] == author:
                    ri_map[author] = author_data['influence_score']
                    break
            else:
                ri_map[author] = 0.0  # Default low influence

    return ri_map

def sample_synthetic_graph_negative_binomial(authors, coeffs, embeddings, ri_map, dist_mean, dist_std):
    """
    Generate ONE synthetic graph using Negative Binomial model.
    
    Args:
        authors: List of author names
        coeffs: Dictionary with fitted parameters including 'theta'
        embeddings: Author embedding dictionary
        ri_map: Research influence scores dictionary
        dist_mean, dist_std: Distance normalization parameters
        
    Returns:
        NetworkX graph with sampled edges and weights
    """
    G_sim = nx.Graph()
    G_sim.add_nodes_from(authors)
    
    alpha = coeffs['alpha']
    beta = coeffs['beta']
    w_sum = coeffs['w_sum']
    w_diff = coeffs['w_diff']
    theta = coeffs['theta']

    # Pre-fetch data for speed
    z_map = {}
    for author in authors:
        if author in embeddings:
            z_map[author] = np.array(embeddings[author]['posterior_mean'])

    # Iterate over all unique pairs
    for u, v in combinations(authors, 2):
        if u not in z_map or v not in z_map: continue
        
        # 1. Calculate Raw Distance
        raw_dist = np.linalg.norm(z_map[u] - z_map[v])
        
        # 2. Standardize Distance (Z-score)
        d_ij = (raw_dist - dist_mean) / dist_std
        
        # 3. Calculate Influence Terms
        ri_u = ri_map.get(u, 0)
        ri_v = ri_map.get(v, 0)
        
        # 4. Compute Rate (Mu) - Same formula as before
        exponent = alpha - beta * d_ij + w_sum * (ri_u + ri_v) + w_diff * abs(ri_u - ri_v)
        mu_ij = np.exp(exponent)
        
        # 5. Sample from Negative Binomial Distribution
        # Numpy parameterization: n=theta (dispersion), p = theta/(theta + mu)
        p = theta / (theta + mu_ij)
        
        # Sample weight
        weight = np.random.negative_binomial(theta, p)
        
        if weight > 0:
            G_sim.add_edge(u, v, weight=weight)
            
    return G_sim

def sample_synthetic_graph_poisson(authors, coeffs, embeddings, ri_map, dist_mean, dist_std):
    """
    Generate ONE synthetic graph using Poisson model (for comparison).
    
    Args:
        authors: List of author names
        coeffs: Dictionary with fitted Poisson parameters
        embeddings: Author embedding dictionary
        ri_map: Research influence scores dictionary
        dist_mean, dist_std: Distance normalization parameters
        
    Returns:
        NetworkX graph with sampled edges and weights
    """
    G_sim = nx.Graph()
    G_sim.add_nodes_from(authors)
    
    alpha = coeffs['alpha']
    beta = coeffs['beta']
    w_sum = coeffs['w_sum']
    w_diff = coeffs['w_diff']

    # Pre-fetch data for speed
    z_map = {}
    for author in authors:
        if author in embeddings:
            z_map[author] = np.array(embeddings[author]['posterior_mean'])

    # Iterate over all unique pairs
    for u, v in combinations(authors, 2):
        if u not in z_map or v not in z_map: continue
        
        # 1. Calculate Raw Distance
        raw_dist = np.linalg.norm(z_map[u] - z_map[v])
        
        # 2. Standardize Distance (Z-score)
        d_ij = (raw_dist - dist_mean) / dist_std
        
        # 3. Calculate Influence Terms
        ri_u = ri_map.get(u, 0)
        ri_v = ri_map.get(v, 0)
        
        # 4. Compute Rate (Lambda)
        exponent = alpha - beta * d_ij + w_sum * (ri_u + ri_v) + w_diff * abs(ri_u - ri_v)
        lambda_ij = np.exp(exponent)
        
        # 5. Sample from Poisson Distribution
        weight = np.random.poisson(lambda_ij)
        
        if weight > 0:
            G_sim.add_edge(u, v, weight=weight)
            
    return G_sim

def compare_graphs(G_real, G_sims_nb, G_sims_poisson=None):
    """Compare topological metrics across real and synthetic graphs."""
    # Calculate real metrics
    real_metrics = {
        'edges': G_real.number_of_edges(),
        'density': nx.density(G_real),
        'avg_clustering': nx.average_clustering(G_real),
        'avg_path_length': nx.average_shortest_path_length(G_real) if nx.is_connected(G_real) else float('inf'),
        'transitivity': nx.transitivity(G_real),
        'assortativity': nx.degree_assortativity_coefficient(G_real),
        'avg_degree': np.mean([d for n, d in G_real.degree()])
    }
    
    # Calculate Negative Binomial synthetic metrics
    print(f"Analyzing {len(G_sims_nb)} Negative Binomial synthetic graphs...")
    nb_sim_metrics = []
    
    for G in G_sims_nb:
        # Calculate path length only if graph is connected
        avg_path_length = float('inf')
        try:
            if nx.is_connected(G) and G.number_of_edges() > 0:
                avg_path_length = nx.average_shortest_path_length(G)
        except:
            avg_path_length = float('inf')
            
        graph_metrics = {
            'edges': G.number_of_edges(),
            'density': nx.density(G),
            'avg_clustering': nx.average_clustering(G),
            'avg_path_length': avg_path_length,
            'transitivity': nx.transitivity(G),
            'assortativity': nx.degree_assortativity_coefficient(G),
            'avg_degree': np.mean([d for n, d in G.degree()]) if len(G) > 0 else 0
        }
        nb_sim_metrics.append(graph_metrics)
    
    # Calculate Poisson synthetic metrics if available
    poisson_sim_metrics = []
    if G_sims_poisson is not None:
        print(f"Analyzing {len(G_sims_poisson)} Poisson synthetic graphs...")
        
        for G in G_sims_poisson:
            # Calculate path length only if graph is connected
            avg_path_length = float('inf')
            try:
                if nx.is_connected(G) and G.number_of_edges() > 0:
                    avg_path_length = nx.average_shortest_path_length(G)
            except:
                avg_path_length = float('inf')
                
            graph_metrics = {
                'edges': G.number_of_edges(),
                'density': nx.density(G),
                'avg_clustering': nx.average_clustering(G),
                'avg_path_length': avg_path_length,
                'transitivity': nx.transitivity(G),
                'assortativity': nx.degree_assortativity_coefficient(G),
                'avg_degree': np.mean([d for n, d in G.degree()]) if len(G) > 0 else 0
            }
            poisson_sim_metrics.append(graph_metrics)
        
    return real_metrics, nb_sim_metrics, poisson_sim_metrics

def plot_model_comparison(G_real, real_metrics, nb_sim_metrics, poisson_sim_metrics, output_dir):
    """Generate comprehensive comparison plots between models."""
    import os
    import matplotlib.pyplot as plt
    import seaborn as sns
    import pandas as pd
    import numpy as np

    os.makedirs(output_dir, exist_ok=True)
    
    plt.style.use('default')
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Negative Binomial vs Poisson Model Comparison', fontsize=16, fontweight='bold')
    
    # Metric names and labels
    metric_names = ['Number of Edges', 'Average Clustering', 'Average Path Length', 'Density', 'Transitivity', 'Assortativity']
    metric_keys = ['edges', 'avg_clustering', 'avg_path_length', 'density', 'transitivity', 'assortativity']
    
    # Extract data for plotting (filter out inf values)
    nb_data = {}
    poisson_data = {}
    
    for key in metric_keys:
        # Negative Binomial data
        nb_values = []
        for metrics in nb_sim_metrics:
            val = metrics[key]
            if val != float('inf') and not np.isnan(val):
                nb_values.append(val)
        nb_data[key] = nb_values
        
        # Poisson data
        if poisson_sim_metrics:
            poisson_values = []
            for metrics in poisson_sim_metrics:
                val = metrics[key]
                if val != float('inf') and not np.isnan(val):
                    poisson_values.append(val)
            poisson_data[key] = poisson_values
    
    for i, (name, key) in enumerate(zip(metric_names, metric_keys)):
        row, col = i // 3, i % 3
        ax = axes[row, col]
        
        # Real metric as horizontal line
        real_value = real_metrics[key]
        if real_value == float('inf') or np.isnan(real_value):
            ax.axhline(y=0, color='red', linestyle='--', alpha=0.7, label='Real (disconnected)')
            real_value = 0
        else:
            ax.axhline(y=real_value, color='red', linestyle='--', alpha=0.7, label='Real Graph')
        
        # Plot distributions
        if len(nb_data[key]) > 0:
            ax.hist(nb_data[key], bins=15, alpha=0.6, label='Negative Binomial', color='blue', density=True)
        
        if poisson_sim_metrics and len(poisson_data[key]) > 0:
            ax.hist(poisson_data[key], bins=15, alpha=0.6, label='Poisson', color='green', density=True)
        
        ax.set_title(f'{name}')
        ax.set_ylabel('Density')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, 'model_comparison.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Comparison plot saved to {save_path}")
    
    return save_path

def generate_summary_report(real_metrics, nb_sim_metrics, poisson_sim_metrics, nb_coeffs, output_dir):
    """Generate a detailed summary report comparing the models."""
    report_path = os.path.join(output_dir, 'model_comparison_report.md')
    
    with open(report_path, 'w') as f:
        f.write("# Negative Binomial vs Poisson Model Comparison Report\n\n")
        
        f.write("## Model Parameters\n\n")
        f.write("### Negative Binomial Model\n")
        for param, value in nb_coeffs.items():
            f.write(f"- {param}: {value:.4f}\n")
        
        if poisson_sim_metrics:
            f.write("\n### Poisson Model (from previous analysis)\n")
            f.write("- Parameters available in separate file\n")
        
        f.write("\n## Real Graph Metrics\n\n")
        for metric, value in real_metrics.items():
            f.write(f"- {metric}: {value:.4f}\n")
        
        f.write("\n## Negative Binomial Synthetic Graphs\n\n")
        nb_means = {}
        nb_stds = {}
        for key in nb_sim_metrics[0].keys():
            values = [m[key] for m in nb_sim_metrics if m[key] != float('inf') and not np.isnan(m[key])]
            if values:
                nb_means[key] = np.mean(values)
                nb_stds[key] = np.std(values)
                f.write(f"- {key}: {np.mean(values):.4f} ± {np.std(values):.4f}\n")
        
        if poisson_sim_metrics:
            f.write("\n## Poisson Synthetic Graphs\n\n")
            poisson_means = {}
            poisson_stds = {}
            for key in poisson_sim_metrics[0].keys():
                values = [m[key] for m in poisson_sim_metrics if m[key] != float('inf') and not np.isnan(m[key])]
                if values:
                    poisson_means[key] = np.mean(values)
                    poisson_stds[key] = np.std(values)
                    f.write(f"- {key}: {np.mean(values):.4f} ± {np.std(values):.4f}\n")
            
            f.write("\n## Model Comparison Summary\n\n")
            f.write("| Metric | Real | Negative Binomial | Poisson | Better Fit |\n")
            f.write("|--------|------|-------------------|---------|------------|\n")
            
            for key in nb_means.keys():
                real_val = real_metrics.get(key, 0)
                nb_mean = nb_means.get(key, 0)
                poisson_mean = poisson_means.get(key, 0)
                
                nb_error = abs(nb_mean - real_val)
                poisson_error = abs(poisson_mean - real_val)
                
                better = "Negative Binomial" if nb_error < poisson_error else "Poisson" if poisson_error < nb_error else "Tie"
                
                f.write(f"| {key} | {real_val:.4f} | {nb_mean:.4f} ± {nb_stds.get(key, 0):.4f} | {poisson_mean:.4f} ± {poisson_stds.get(key, 0):.4f} | {better} |\n")
    
    print(f"✓ Summary report saved to {report_path}")
    return report_path

def main():
    """Main execution function."""
    print("="*60)
    print("NEGATIVE BINOMIAL vs POISSON MODEL COMPARISON")
    print("="*60)
    
    # Load data
    G_real, nb_coeffs, poisson_coeffs, embeddings, influence_data = load_data()
    
    # Get author list
    authors = list(embeddings.keys())
    print(f"Processing {len(authors)} authors...")
    
    # Calculate distance statistics
    dist_mean, dist_std = calculate_distance_statistics(authors, embeddings)
    print(f"Distance normalization: μ = {dist_mean:.4f}, σ = {dist_std:.4f}")
    
    # Extract influence scores
    ri_map = extract_influence_scores(authors, influence_data)
    print(f"Extracted influence scores for {len(ri_map)} authors")
    
    # Generate synthetic graphs
    print("\nGenerating Negative Binomial synthetic graphs...")
    n_sims = 50  # Number of synthetic graphs to generate
    G_sims_nb = []
    
    for i in tqdm(range(n_sims), desc="Negative Binomial"):
        G_sim = sample_synthetic_graph_negative_binomial(authors, nb_coeffs, embeddings, ri_map, dist_mean, dist_std)
        G_sims_nb.append(G_sim)
    
    # Generate Poisson synthetic graphs for comparison
    G_sims_poisson = None
    if poisson_coeffs is not None:
        print("\nGenerating Poisson synthetic graphs for comparison...")
        G_sims_poisson = []
        
        for i in tqdm(range(n_sims), desc="Poisson"):
            G_sim = sample_synthetic_graph_poisson(authors, poisson_coeffs, embeddings, ri_map, dist_mean, dist_std)
            G_sims_poisson.append(G_sim)
    
    # Compare graphs
    print("\nComparing graph metrics...")
    real_metrics, nb_sim_metrics, poisson_sim_metrics = compare_graphs(G_real, G_sims_nb, G_sims_poisson)
    
    # Generate plots
    print("\nGenerating comparison plots...")
    plot_path = plot_model_comparison(G_real, real_metrics, nb_sim_metrics, poisson_sim_metrics, OUTPUT_DIR)
    
    # Generate summary report
    report_path = generate_summary_report(real_metrics, nb_sim_metrics, poisson_sim_metrics, nb_coeffs, OUTPUT_DIR)
    
    print(f"\n{'='*60}")
    print("COMPARISON COMPLETE")
    print("="*60)
    print(f"Results saved to: {OUTPUT_DIR}")
    print(f"Plot: {plot_path}")
    print(f"Report: {report_path}")

if __name__ == "__main__":
    main()