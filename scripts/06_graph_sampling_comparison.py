import json
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import combinations
from tqdm import tqdm
import os

# =================CONFIGURATION=================
REAL_GRAPH_PATH = "data/processed/graphs/faculty_network.graphml"
MODEL_PARAMS_PATH = "outputs/data_analysis/collaboration_inference_complete_results.json"
EMBEDDINGS_PATH = "data/processed/embeddings/bayesian_author_embeddings.json"
FEATURES_PATH = "data/processed/influence_analysis.json"
OUTPUT_DIR = "outputs/figures/comparative_analysis"
# ===============================================

def load_data():
    """Load real graph, model params, and author features."""
    print("Loading data...")
    G_real = nx.read_graphml(REAL_GRAPH_PATH)
    
    with open(MODEL_PARAMS_PATH, 'r') as f:
        results = json.load(f)
        # Extract the fitted coefficients
        coeffs = {
            'alpha': results['fitted_parameters']['alpha'],
            'beta': results['fitted_parameters']['beta'], 
            'w_sum': results['fitted_parameters']['w_sum'],
            'w_diff': results['fitted_parameters']['w_diff']
        }

    with open(EMBEDDINGS_PATH, 'r') as f:
        embeddings = json.load(f)

    with open(FEATURES_PATH, 'r') as f:
        influence_data = json.load(f)

    return G_real, coeffs, embeddings, influence_data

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

def sample_synthetic_graph(authors, coeffs, embeddings, influence_data, dist_mean, dist_std):
    """
    Generates ONE synthetic graph based on the fitted complete model.
    Uses standardized distances as in the corrected model.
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
    
    # Extract influence scores from the influence analysis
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
        
        # 4. Compute Rate (Lambda) - Same formula as complete model
        exponent = alpha - beta * d_ij + w_sum * (ri_u + ri_v) + w_diff * abs(ri_u - ri_v)
        lambda_ij = np.exp(exponent)
        
        # 5. Sample Weight
        weight = np.random.poisson(lambda_ij)
        
        if weight > 0:
            G_sim.add_edge(u, v, weight=weight)
            
    return G_sim

def compare_graphs(G_real, G_sims):
    """Compare topological metrics."""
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
    
    # Calculate synthetic metrics
    print(f"Analyzing {len(G_sims)} synthetic graphs...")
    sim_metrics = []
    
    for G in G_sims:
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
        sim_metrics.append(graph_metrics)
        
    return real_metrics, sim_metrics

def plot_comparison(G_real, real_metrics, sim_metrics, output_dir, synthetic_graphs):
    """Generate comparison plots."""
    import os
    import matplotlib.pyplot as plt
    import seaborn as sns
    import pandas as pd
    import numpy as np
    from itertools import combinations
    
    os.makedirs(output_dir, exist_ok=True)
    
    plt.style.use('default')
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Posterior Predictive Check: Real vs Synthetic Graph Comparison', fontsize=16, fontweight='bold')
    
    # Metric names and labels
    metric_names = ['Number of Edges', 'Average Clustering', 'Average Path Length', 'Density', 'Transitivity', 'Assortativity']
    metric_keys = ['edges', 'avg_clustering', 'avg_path_length', 'density', 'transitivity', 'assortativity']
    
    # Extract data for plotting (filter out inf values)
    sim_data = {}
    for key in metric_keys:
        values = []
        for metrics in sim_metrics:
            val = metrics[key]
            if val != float('inf') and not np.isnan(val):
                values.append(val)
        sim_data[key] = values
    
    for i, (name, key) in enumerate(zip(metric_names, metric_keys)):
        row, col = i // 3, i % 3
        ax = axes[row, col]
        
        # Real metric as horizontal line
        real_value = real_metrics[key]
        if real_value == float('inf') or np.isnan(real_value):
            real_value = 0  # Set to 0 for plotting purposes
        
        # Box plot for synthetic metrics
        if len(sim_data[key]) > 0:
            ax.boxplot(sim_data[key], positions=[1], widths=0.3, patch_artist=True, 
                      boxprops=dict(facecolor='lightblue', alpha=0.7),
                      medianprops=dict(color='red', linewidth=2))
            ax.axhline(y=real_value, color='black', linestyle='-', linewidth=2, label='Real Graph')
        else:
            # No valid synthetic data
            ax.text(0.5, 0.5, 'No valid\nsynthetic data', ha='center', va='center', 
                   transform=ax.transAxes, fontsize=12, color='red')
            ax.axhline(y=real_value, color='black', linestyle='-', linewidth=2, label='Real Graph')
        
        ax.set_title(name)
        ax.set_xticks([])
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add statistics text
        if len(sim_data[key]) > 0:
            mean_sim = np.mean(sim_data[key])
            std_sim = np.std(sim_data[key])
            z_score = (real_value - mean_sim) / std_sim if std_sim > 0 else 0
            
            stats_text = f'Real: {real_value:.3f}\nSim: {mean_sim:.3f}±{std_sim:.3f}\nZ-score: {z_score:.2f}'
            ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
                   verticalalignment='top', fontsize=9, 
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    
    # Save plot
    plot_path = os.path.join(output_dir, 'posterior_predictive_check.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Comparison plot saved to: {plot_path}")
    
    plt.show()
    
    # Calculate edge weight distribution analysis
    print("\nAnalyzing edge weight distributions...")
    
    # Get real edge weights
    real_weights = [d['weight'] for u, v, d in G_real.edges(data=True)]
    real_weights = np.array(real_weights) if real_weights else np.array([0])
    
    # Get synthetic edge weights
    all_synthetic_weights = []
    for G_sim in synthetic_graphs:
        weights = [d['weight'] for u, v, d in G_sim.edges(data=True)]
        all_synthetic_weights.extend(weights)
    
    synthetic_weights = np.array(all_synthetic_weights) if all_synthetic_weights else np.array([0])
    
    # Plot weight distributions
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Real weights histogram
    ax1.hist(real_weights, bins=20, alpha=0.7, color='black', edgecolor='black', label='Real Graph')
    ax1.set_title('Real Graph Edge Weight Distribution')
    ax1.set_xlabel('Edge Weight')
    ax1.set_ylabel('Frequency')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Synthetic weights histogram
    ax2.hist(synthetic_weights, bins=20, alpha=0.7, color='blue', edgecolor='blue', label='Synthetic (All Graphs)')
    ax2.set_title('Synthetic Graphs Edge Weight Distribution')
    ax2.set_xlabel('Edge Weight')
    ax2.set_ylabel('Frequency')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save weight analysis plot
    weight_plot_path = os.path.join(output_dir, 'edge_weight_analysis.png')
    plt.savefig(weight_plot_path, dpi=300, bbox_inches='tight')
    print(f"Weight analysis plot saved to: {weight_plot_path}")
    
    plt.show()
    
    # Generate summary report
    summary_report = []
    summary_report.append("="*60)
    summary_report.append("POSTERIOR PREDICTIVE CHECK SUMMARY")
    summary_report.append("="*60)
    summary_report.append(f"Real Graph: {G_real.number_of_nodes()} nodes, {G_real.number_of_edges()} edges")
    summary_report.append(f"Real Graph Total Weight: {np.sum(real_weights):.1f}")
    summary_report.append(f"Synthetic Graphs Total Weight: {np.mean([np.sum([d['weight'] for u, v, d in G.edges(data=True)]) for G in synthetic_graphs]):.1f} ± {np.std([np.sum([d['weight'] for u, v, d in G.edges(data=True)]) for G in synthetic_graphs]):.1f}")
    summary_report.append("")
    
    for name, key in zip(metric_names, metric_keys):
        real_value = real_metrics[key]
        if len(sim_metrics) > 0:
            sim_values = [metrics[key] for metrics in sim_metrics if metrics[key] != float('inf') and not np.isnan(metrics[key])]
            
            if len(sim_values) > 0:
                mean_sim = np.mean(sim_values)
                std_sim = np.std(sim_values)
                z_score = (real_value - mean_sim) / std_sim if std_sim > 0 else 0
                
                # Interpretation
                if abs(z_score) < 2:
                    interpretation = "GOOD (within 2 sigma)"
                elif abs(z_score) < 3:
                    interpretation = "ACCEPTABLE (within 3 sigma)"
                else:
                    interpretation = "POOR (outside 3 sigma)"
                    
                summary_report.append(f"{name:20s}: Real={real_value:8.3f}, Sim={mean_sim:8.3f}±{std_sim:6.3f}, Z={z_score:6.2f} [{interpretation}]")
            else:
                summary_report.append(f"{name:20s}: Real={real_value:8.3f}, Sim=No valid data")
        else:
            summary_report.append(f"{name:20s}: Real={real_value:8.3f}, Sim=No data")
    
    # Weight distribution comparison
    summary_report.append("")
    summary_report.append("EDGE WEIGHT ANALYSIS:")
    summary_report.append(f"Real Graph: mean={np.mean(real_weights):.3f}, std={np.std(real_weights):.3f}, max={np.max(real_weights)}")
    summary_report.append(f"Synthetic: mean={np.mean(synthetic_weights):.3f}, std={np.std(synthetic_weights):.3f}, max={np.max(synthetic_weights)}")
    
    if len(real_weights) > 0 and len(synthetic_weights) > 0:
        weight_z_score = (np.mean(real_weights) - np.mean(synthetic_weights)) / np.std(synthetic_weights) if np.std(synthetic_weights) > 0 else 0
        summary_report.append(f"Weight Z-score: {weight_z_score:.2f}")
    
    summary_report.append("")
    summary_report.append("OVERALL MODEL ASSESSMENT:")
    
    # Count how many metrics are good/acceptable/poor
    z_scores = []
    for name, key in zip(metric_names, metric_keys):
        if len(sim_metrics) > 0:
            sim_values = [metrics[key] for metrics in sim_metrics if metrics[key] != float('inf') and not np.isnan(metrics[key])]
            real_value = real_metrics[key]
            
            if len(sim_values) > 0:
                mean_sim = np.mean(sim_values)
                std_sim = np.std(sim_values)
                z_score = (real_value - mean_sim) / std_sim if std_sim > 0 else 0
                z_scores.append(abs(z_score))
    
    good_count = sum(1 for z in z_scores if z < 2)
    acceptable_count = sum(1 for z in z_scores if 2 <= z < 3)
    poor_count = len(z_scores) - good_count - acceptable_count
    
    summary_report.append(f"  GOOD (within 2 sigma):      {good_count}/{len(metric_names)} metrics")
    summary_report.append(f"  ACCEPTABLE (2-3 sigma):     {acceptable_count}/{len(metric_names)} metrics")
    summary_report.append(f"  POOR (outside 3 sigma):     {poor_count}/{len(metric_names)} metrics")
    
    if poor_count == 0:
        overall_assessment = "EXCELLENT - Model captures graph structure well"
    elif poor_count <= 2:
        overall_assessment = "GOOD - Model captures most aspects well"
    elif poor_count <= 4:
        overall_assessment = "ACCEPTABLE - Model needs refinement"
    else:
        overall_assessment = "POOR - Model requires major revision"
    
    summary_report.append(f"\nOVERALL ASSESSMENT: {overall_assessment}")
    
    # Print summary
    print("\n" + "\n".join(summary_report))
    
    # Save summary to file
    summary_path = os.path.join(output_dir, 'ppc_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("\n".join(summary_report))
    
    print(f"\nSummary report saved to: {summary_path}")
    
    return summary_report

def analyze_model_fit(real_metrics, sim_metrics):
    """Analyze how well the model fits the real data."""
    print("\n" + "="*60)
    print("MODEL FIT ANALYSIS")
    print("="*60)
    
    for metric_name, real_val in real_metrics.items():
        # Extract sim values for this metric from the list of dictionaries
        sim_vals = [metrics[metric_name] for metrics in sim_metrics 
                   if metrics[metric_name] != float('inf') and not np.isnan(metrics[metric_name])]
        
        if len(sim_vals) > 0:
            sim_mean = np.mean(sim_vals)
            sim_std = np.std(sim_vals)
            
            # Calculate z-score of real value in simulated distribution
            z_score = (real_val - sim_mean) / sim_std if sim_std > 0 else 0
            
            print(f"\n{metric_name.upper().replace('_', ' ')}:")
            print(f"  Real:     {real_val:.4f}")
            print(f"  Sim Mean: {sim_mean:.4f} ± {sim_std:.4f}")
            print(f"  Z-score:  {z_score:.2f}")
            
            # Interpretation
            if abs(z_score) < 1:
                interpretation = "GOOD FIT - Real value within 1 SD of simulated"
            elif abs(z_score) < 2:
                interpretation = "MODERATE FIT - Real value within 2 SD of simulated"
            else:
                interpretation = "POOR FIT - Real value > 2 SD from simulated"
                
            print(f"  Status:   {interpretation}")
        else:
            print(f"\n{metric_name.upper().replace('_', ' ')}:")
            print(f"  Real:     {real_val:.4f}")
            print(f"  Sim:      No valid data")
            print(f"  Status:   Cannot assess - no valid simulated data")
    
    # Overall assessment
    print(f"\n{'='*60}")
    print("OVERALL ASSESSMENT")
    print("="*60)
    
    # Count metrics with good fit
    good_fits = 0
    total_metrics = len(real_metrics)
    valid_metrics = 0
    
    for metric_name, real_val in real_metrics.items():
        sim_vals = [metrics[metric_name] for metrics in sim_metrics 
                   if metrics[metric_name] != float('inf') and not np.isnan(metrics[metric_name])]
        
        if len(sim_vals) > 0:
            valid_metrics += 1
            sim_mean = np.mean(sim_vals)
            sim_std = np.std(sim_vals)
            z_score = (real_val - sim_mean) / sim_std if sim_std > 0 else float('inf')
            
            if abs(z_score) < 1:
                good_fits += 1
    
    print(f"Metrics with good fit: {good_fits}/{valid_metrics} (out of {total_metrics} total)")
    
    if good_fits == valid_metrics and valid_metrics > 0:
        print("VERDICT: EXCELLENT - Model captures all major structural patterns")
    elif good_fits >= max(1, valid_metrics * 0.7):
        print("VERDICT: GOOD - Model captures most structural patterns")
    elif good_fits >= max(1, valid_metrics * 0.3):
        print("VERDICT: FAIR - Model captures some patterns but needs improvement")
    else:
        print("VERDICT: POOR - Model fails to capture key structural patterns")

def main():
    """Main execution function."""
    print("Starting Posterior Predictive Check...")
    
    # Load data
    G_real, coeffs, embeddings, influence_data = load_data()
    authors = list(G_real.nodes())
    
    print(f"Real graph: {len(authors)} authors, {G_real.number_of_edges()} edges")
    print(f"Model parameters: α={coeffs['alpha']:.3f}, β={coeffs['beta']:.3f}, w_sum={coeffs['w_sum']:.3f}, w_diff={coeffs['w_diff']:.3f}")
    
    # Calculate distance statistics for standardization
    print("Calculating distance statistics for standardization...")
    dist_mean, dist_std = calculate_distance_statistics(authors, embeddings)
    print(f"Distance stats: mean={dist_mean:.4f}, std={dist_std:.4f}")
    
    print(f"\nSimulating graphs for {len(authors)} authors...")
    synthetic_graphs = []
    
    # Generate synthetic graphs
    for i in tqdm(range(50), desc="Generating synthetic graphs"):
        np.random.seed(i)  # For reproducibility
        G_sim = sample_synthetic_graph(authors, coeffs, embeddings, influence_data, dist_mean, dist_std)
        synthetic_graphs.append(G_sim)
    
    # Compare graphs
    real_m, sim_m = compare_graphs(G_real, synthetic_graphs)
    
    # Plot comparisons
    plot_comparison(G_real, real_m, sim_m, OUTPUT_DIR, synthetic_graphs)
    
    # Analyze model fit
    analyze_model_fit(real_m, sim_m)
    
    print(f"\nAnalysis complete! Results saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    global G_sims  # For plot_comparison function
    G_sims = []  # Will be populated in main
    main()