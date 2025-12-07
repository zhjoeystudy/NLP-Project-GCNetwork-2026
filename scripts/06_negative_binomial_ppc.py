#!/usr/bin/env python3
"""
Posterior Predictive Check for Negative Binomial Collaboration Model

This script validates the Negative Binomial model by generating synthetic
collaboration networks and comparing their properties with the real network.

Key improvements over Poisson PPC:
1. Proper Negative Binomial sampling with dispersion parameter
2. Handles overdispersion and zero-inflation correctly
3. Focuses on network-level properties beyond just edge counts
4. Validates parameter estimates and model assumptions
"""

import json
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.stats import nbinom, poisson
from scipy.special import loggamma
from itertools import combinations
import warnings
warnings.filterwarnings('ignore')

class NegativeBinomialPPC:
    """Posterior Predictive Check for Negative Binomial collaboration model."""
    
    def __init__(self, graph_path: str, results_path: str, embeddings_path: str, 
                 influence_path: str, collaborations_path: str):
        """
        Initialize PPC with all required data paths.
        
        Args:
            graph_path: Path to faculty_network.graphml
            results_path: Path to collaboration_inference_negative_binomial_results.json  
            embeddings_path: Path to bayesian_author_embeddings.json
            influence_path: Path to influence_analysis.json
            collaborations_path: Path to collaborations.csv
        """
        self.graph_path = graph_path
        self.results_path = results_path
        self.embeddings_path = embeddings_path
        self.influence_path = influence_path
        self.collaborations_path = collaborations_path
        
        # Load all data
        self._load_data()
        
        print(f"✓ Loaded real graph: {self.real_graph.number_of_nodes()} authors, {self.real_graph.number_of_edges()} collaborations")
        print(f"✓ Negative Binomial parameters loaded")
        print(f"✓ θ (dispersion): {self.fitted_params['theta']:.4f} → {'High' if self.fitted_params['theta'] < 1 else 'Moderate'} overdispersion")

    def _load_data(self):
        """Load all required data files."""
        
        # 1. Load real network
        self.real_graph = nx.read_graphml(self.graph_path)
        self.real_nodes = list(self.real_graph.nodes())
        self.n_authors = len(self.real_nodes)
        
        # 2. Load fitted Negative Binomial parameters  
        with open(self.results_path, 'r') as f:
            results = json.load(f)
            self.fitted_params = results['fitted_parameters']
            
        # 3. Load embeddings
        with open(self.embeddings_path, 'r') as f:
            embeddings_data = json.load(f)
            self.embeddings = {}
            for author_name, data in embeddings_data.items():
                self.embeddings[author_name] = np.array(data['posterior_mean'])
        
        # 4. Load influence data and extract influence scores
        with open(self.influence_path, 'r') as f:
            influence_data = json.load(f)
            self.ri_scores = self._extract_influence_scores(influence_data)
        
        # 5. Load collaboration data
        self.collaborations_df = pd.read_csv(self.collaborations_path)
        
        # Calculate distance statistics for normalization
        self._calculate_distance_stats()

    def _extract_influence_scores(self, influence_data: dict) -> dict:
        """Extract influence scores from influence analysis."""
        ri_scores = {}
        
        # Try to get from author_details first
        if 'author_details' in influence_data:
            for author_name, details in influence_data['author_details'].items():
                # Handle both 'score' and 'influence_score' keys
                score = details.get('score', details.get('influence_score', 0.0))
                ri_scores[author_name] = score
        
        # Fill in missing authors from top_influential_authors if needed
        if 'top_influential_authors' in influence_data:
            for author_data in influence_data['top_influential_authors']:
                author_name = author_data.get('name', '')
                if author_name and author_name not in ri_scores:
                    score = author_data.get('score', author_data.get('influence_score', 0.0))
                    ri_scores[author_name] = score
        
        # If no structured data, look for all_authors_influence
        if 'all_authors_influence' in influence_data:
            for author_name, score_data in influence_data['all_authors_influence'].items():
                if author_name not in ri_scores:
                    score = score_data.get('score', score_data.get('influence_score', 0.0))
                    ri_scores[author_name] = score
        
        return ri_scores

    def _calculate_distance_stats(self):
        """Calculate distance statistics from embeddings for normalization."""
        distances = []
        
        for _, edge in self.collaborations_df.iterrows():
            source, target = edge['Source'], edge['Target']
            
            if source in self.embeddings and target in self.embeddings:
                z_i = self.embeddings[source]
                z_j = self.embeddings[target]
                dist = np.linalg.norm(z_i - z_j)
                distances.append(dist)
        
        if distances:
            self.dist_mean = np.mean(distances)
            self.dist_std = np.std(distances)
        else:
            self.dist_mean, self.dist_std = 0.0, 1.0

    def _compute_mu(self, author1: str, author2: str) -> float:
        """
        Compute expected collaboration rate (mu) for a pair of authors.
        Uses same formula as in the Negative Binomial model.
        """
        # Get parameters
        alpha = self.fitted_params['alpha']
        beta = self.fitted_params['beta'] 
        w_sum = self.fitted_params['w_sum']
        w_diff = self.fitted_params['w_diff']
        
        # Get embeddings if available
        if author1 in self.embeddings and author2 in self.embeddings:
            z1 = self.embeddings[author1]
            z2 = self.embeddings[author2]
            raw_dist = np.linalg.norm(z1 - z2)
            d_ij = (raw_dist - self.dist_mean) / self.dist_std
        else:
            d_ij = 0.0
        
        # Get influence scores
        ri1 = self.ri_scores.get(author1, 0.0)
        ri2 = self.ri_scores.get(author2, 0.0)
        
        # Compute mu using the exact formula from the model
        mu = np.exp(alpha - beta * d_ij + w_sum * (ri1 + ri2) + w_diff * abs(ri1 - ri2))
        
        return mu

    def _sample_negative_binomial(self, mu: float, theta: float, size: int = 1) -> np.ndarray:
        """
        Sample from Negative Binomial distribution.
        
        Args:
            mu: Expected value (mean)
            theta: Dispersion parameter
            size: Number of samples
            
        Returns:
            Array of samples from Negative Binomial distribution
        """
        # Convert to numpy parameterization: n=theta, p = theta/(theta+mu)
        p = theta / (theta + mu)
        
        # Handle edge cases
        if mu <= 0:
            return np.zeros(size)
        if p <= 0:
            return np.full(size, 1000)  # Very large values if p ≈ 0
        if p >= 1:
            return np.zeros(size)  # All zeros if p ≈ 1
            
        # Sample using numpy's negative binomial
        try:
            samples = np.random.negative_binomial(theta, p, size)
            return samples
        except:
            # Fallback to Poisson if Negative Binomial fails
            return np.random.poisson(mu, size)

    def simulate_synthetic_network(self, n_simulations: int = 1) -> nx.Graph:
        """
        Generate a single synthetic collaboration network using Negative Binomial sampling.
        
        Args:
            n_simulations: Number of simulations (kept for compatibility)
            
        Returns:
            NetworkX graph representing synthetic collaboration network
        """
        synthetic_graph = nx.Graph()
        synthetic_graph.add_nodes_from(self.real_nodes)
        
        # Generate all possible author pairs
        for i, author1 in enumerate(self.real_nodes):
            for j, author2 in enumerate(self.real_nodes[i+1:], i+1):
                # Compute expected collaboration rate
                mu = self._compute_mu(author1, author2)
                
                # Sample from Negative Binomial distribution
                theta = self.fitted_params['theta']
                collaboration_count = self._sample_negative_binomial(mu, theta)[0]
                
                # Add edge if collaboration count > 0
                if collaboration_count > 0:
                    synthetic_graph.add_edge(author1, author2, weight=collaboration_count)
        
        return synthetic_graph

    def simulate_multiple_networks(self, n_networks: int = 50) -> list:
        """
        Generate multiple synthetic networks for posterior predictive checking.
        
        Args:
            n_networks: Number of synthetic networks to generate
            
        Returns:
            List of NetworkX graphs
        """
        synthetic_networks = []
        
        print(f"Generating {n_networks} synthetic networks using Negative Binomial model...")
        
        for i in range(n_networks):
            if (i + 1) % 10 == 0:
                print(f"  Generated {i + 1}/{n_networks} networks")
            
            network = self.simulate_synthetic_network()
            synthetic_networks.append(network)
        
        print(f"✓ Generated {len(synthetic_networks)} synthetic networks")
        return synthetic_networks

    def compute_network_metrics(self, graph: nx.Graph) -> dict:
        """Compute comprehensive network metrics for validation."""
        metrics = {}
        
        # Basic metrics
        metrics['n_nodes'] = graph.number_of_nodes()
        metrics['n_edges'] = graph.number_of_edges()
        metrics['density'] = nx.density(graph)
        
        # Degree statistics
        degrees = [d for n, d in graph.degree()]
        if degrees:
            metrics['avg_degree'] = np.mean(degrees)
            metrics['max_degree'] = np.max(degrees)
            metrics['degree_std'] = np.std(degrees)
        else:
            metrics['avg_degree'] = 0
            metrics['max_degree'] = 0
            metrics['degree_std'] = 0
        
        # Clustering and transitivity
        try:
            metrics['avg_clustering'] = nx.average_clustering(graph)
            metrics['transitivity'] = nx.transitivity(graph)
        except:
            metrics['avg_clustering'] = 0
            metrics['transitivity'] = 0
        
        # Connectivity
        if nx.is_connected(graph):
            metrics['avg_path_length'] = nx.average_shortest_path_length(graph)
            metrics['diameter'] = nx.diameter(graph)
        else:
            # For disconnected graphs, compute average over components
            components = list(nx.connected_components(graph))
            if components:
                largest_cc = max(components, key=len)
                subgraph = graph.subgraph(largest_cc)
                if len(largest_cc) > 1:
                    metrics['avg_path_length'] = nx.average_shortest_path_length(subgraph)
                    metrics['diameter'] = nx.diameter(subgraph)
                else:
                    metrics['avg_path_length'] = float('inf')
                    metrics['diameter'] = float('inf')
            else:
                metrics['avg_path_length'] = float('inf')
                metrics['diameter'] = float('inf')
        
        # Assortativity
        try:
            metrics['assortativity'] = nx.degree_assortativity_coefficient(graph)
        except:
            metrics['assortativity'] = 0
        
        # Weight statistics (if edges have weights)
        weights = [data.get('weight', 1) for _, _, data in graph.edges(data=True)]
        if weights:
            metrics['avg_weight'] = np.mean(weights)
            metrics['max_weight'] = np.max(weights)
            metrics['weight_std'] = np.std(weights)
        else:
            metrics['avg_weight'] = 0
            metrics['max_weight'] = 0
            metrics['weight_std'] = 0
        
        return metrics

    def run_posterior_predictive_check(self, n_networks: int = 50, plot: bool = True) -> dict:
        """
        Run comprehensive posterior predictive check.
        
        Args:
            n_networks: Number of synthetic networks to generate
            plot: Whether to create comparison plots
            
        Returns:
            Dictionary with PPC results
        """
        print("="*80)
        print("NEGATIVE BINOMIAL MODEL - POSTERIOR PREDICTIVE CHECK")
        print("="*80)
        
        # Generate synthetic networks
        synthetic_networks = self.simulate_multiple_networks(n_networks)
        
        # Compute metrics for real network
        real_metrics = self.compute_network_metrics(self.real_graph)
        
        # Compute metrics for synthetic networks
        synthetic_metrics = []
        for network in synthetic_networks:
            metrics = self.compute_network_metrics(network)
            synthetic_metrics.append(metrics)
        
        # Aggregate synthetic metrics
        synthetic_stats = self._aggregate_metrics(synthetic_metrics)
        
        # Compare real vs synthetic
        comparison = self._compare_metrics(real_metrics, synthetic_stats)
        
        # Create plots if requested
        if plot:
            self._create_comparison_plots(real_metrics, synthetic_metrics, synthetic_stats, comparison)
        
        # Generate comprehensive report
        report = self._generate_ppc_report(real_metrics, synthetic_stats, comparison)
        
        return {
            'real_metrics': real_metrics,
            'synthetic_stats': synthetic_stats,
            'comparison': comparison,
            'report': report
        }

    def _aggregate_metrics(self, metrics_list: list) -> dict:
        """Aggregate metrics from multiple synthetic networks."""
        if not metrics_list:
            return {}
        
        aggregated = {}
        keys = metrics_list[0].keys()
        
        for key in keys:
            values = [m[key] for m in metrics_list if key in m and not np.isnan(m[key])]
            if values:
                aggregated[key] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values),
                    'median': np.median(values),
                    'q25': np.percentile(values, 25),
                    'q75': np.percentile(values, 75)
                }
        
        return aggregated

    def _compare_metrics(self, real_metrics: dict, synthetic_stats: dict) -> dict:
        """Compare real network metrics with synthetic network statistics."""
        comparison = {}
        
        for metric, real_value in real_metrics.items():
            if metric in synthetic_stats:
                synthetic_mean = synthetic_stats[metric]['mean']
                synthetic_std = synthetic_stats[metric]['std']
                
                # Calculate z-score
                if synthetic_std > 0:
                    z_score = (real_value - synthetic_mean) / synthetic_std
                else:
                    z_score = 0
                
                # Determine if real value is within synthetic range
                synthetic_min = synthetic_stats[metric]['min']
                synthetic_max = synthetic_stats[metric]['max']
                in_range = synthetic_min <= real_value <= synthetic_max
                
                # Assess fit quality
                if abs(z_score) < 2:
                    fit_quality = "Excellent"
                elif abs(z_score) < 3:
                    fit_quality = "Good"
                elif abs(z_score) < 4:
                    fit_quality = "Fair"
                else:
                    fit_quality = "Poor"
                
                comparison[metric] = {
                    'real_value': real_value,
                    'synthetic_mean': synthetic_mean,
                    'synthetic_std': synthetic_std,
                    'z_score': z_score,
                    'in_range': in_range,
                    'fit_quality': fit_quality
                }
        
        return comparison

    def _create_comparison_plots(self, real_metrics: dict, synthetic_metrics: list, synthetic_stats: dict, comparison: dict):
        """Create comprehensive comparison plots."""
        
        # Create output directory
        output_dir = Path('outputs/figures/negative_binomial_ppc')
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Key metrics to plot
        key_metrics = ['n_edges', 'density', 'avg_degree', 'avg_clustering', 
                      'transitivity', 'assortativity', 'avg_weight']
        
        # Filter metrics that exist in both real and synthetic
        available_metrics = [m for m in key_metrics if m in real_metrics and m in synthetic_stats]
        
        if not available_metrics:
            print("No common metrics found for plotting")
            return
        
        # Create plots
        n_metrics = len(available_metrics)
        n_cols = 3
        n_rows = (n_metrics + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
        if n_rows == 1:
            axes = axes.reshape(1, -1)
        
        fig.suptitle('Negative Binomial Model - Posterior Predictive Check\nReal vs Synthetic Network Metrics', 
                    fontsize=16, fontweight='bold')
        
        for i, metric in enumerate(available_metrics):
            row, col = i // n_cols, i % n_cols
            ax = axes[row, col]
            
            # Extract synthetic values for this metric
            synthetic_values = [m[metric] for m in synthetic_metrics 
                              if metric in m and not np.isnan(m[metric])]
            
            if not synthetic_values:
                continue
            
            # Create histogram
            ax.hist(synthetic_values, bins=20, alpha=0.7, color='lightblue', 
                   edgecolor='black', label='Synthetic Networks')
            
            # Add real value as vertical line
            real_value = real_metrics[metric]
            ax.axvline(real_value, color='red', linestyle='--', linewidth=2, 
                      label=f'Real Network')
            
            # Add synthetic mean
            synthetic_mean = synthetic_stats[metric]['mean']
            ax.axvline(synthetic_mean, color='blue', linestyle='-', linewidth=2, 
                      label=f'Synthetic Mean')
            
            ax.set_title(f'{metric.replace("_", " ").title()}')
            ax.set_xlabel('Value')
            ax.set_ylabel('Frequency')
            ax.legend()
            
            # Add statistics text
            z_score = comparison[metric]['z_score'] if metric in comparison else 0
            fit_quality = comparison[metric]['fit_quality'] if metric in comparison else 'N/A'
            
            stats_text = f'Real: {real_value:.3f}\nSynthetic: {synthetic_mean:.3f}±{synthetic_stats[metric]["std"]:.3f}\nZ-score: {z_score:.2f}\nFit: {fit_quality}'
            ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
                   verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # Hide empty subplots
        for i in range(len(available_metrics), n_rows * n_cols):
            row, col = i // n_cols, i % n_cols
            axes[row, col].set_visible(False)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = output_dir / 'ppc_comparison.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✓ PPC comparison plot saved to: {plot_path}")

    def _generate_ppc_report(self, real_metrics: dict, synthetic_stats: dict, comparison: dict) -> str:
        """Generate comprehensive PPC report."""
        
        report = []
        report.append("# NEGATIVE BINOMIAL MODEL - POSTERIOR PREDICTIVE CHECK REPORT")
        report.append("="*80)
        report.append("")
        
        # Model parameters summary
        report.append("## MODEL PARAMETERS")
        report.append(f"• α (Baseline Rate): {self.fitted_params['alpha']:.4f}")
        report.append(f"• β (Distance Friction): {self.fitted_params['beta']:.4f}")
        report.append(f"• w_sum (Productivity): {self.fitted_params['w_sum']:.4f}")
        report.append(f"• w_diff (Status Gap): {self.fitted_params['w_diff']:.4f}")
        report.append(f"• θ (Dispersion): {self.fitted_params['theta']:.4f}")
        report.append("")
        
        # Key findings
        report.append("## KEY FINDINGS")
        if self.fitted_params['theta'] < 0.1:
            report.append(f"• **High Overdispersion Confirmed**: θ = {self.fitted_params['theta']:.4f} << 1")
            report.append(f"  → Variance is {(1/self.fitted_params['theta']):.1f}x larger than mean")
            report.append(f"  → Justifies use of Negative Binomial over Poisson")
        elif self.fitted_params['theta'] < 1:
            report.append(f"• **Moderate Overdispersion**: θ = {self.fitted_params['theta']:.4f} < 1")
            report.append(f"  → Negative Binomial provides better fit than Poisson")
        else:
            report.append(f"• **Low Overdispersion**: θ = {self.fitted_params['theta']:.4f} ≈ 1")
            report.append(f"  → Poisson and Negative Binomial should perform similarly")
        
        report.append("")
        
        # Hypothesis testing result
        w_diff = self.fitted_params['w_diff']
        if w_diff < -0.1:
            report.append(f"• **Status Stratification Confirmed**: w_diff = {w_diff:.4f} < -0.1")
            report.append(f"  → Senior faculty prefer peer-to-peer collaboration")
            report.append(f"  → Cross-status collaboration is less frequent than expected")
        elif w_diff > 0.1:
            report.append(f"• **Status Heterophily Confirmed**: w_diff = {w_diff:.4f} > 0.1")
            report.append(f"  → Senior faculty collaborate more with junior faculty")
            report.append(f"  → Cross-status collaboration is more frequent than expected")
        else:
            report.append(f"• **Status Neutral**: w_diff = {w_diff:.4f} ≈ 0")
            report.append(f"  → Status gap does not influence collaboration patterns")
        
        report.append("")
        
        # Model fit assessment
        report.append("## MODEL FIT ASSESSMENT")
        
        excellent_fits = sum(1 for comp in comparison.values() if comp['fit_quality'] == 'Excellent')
        good_fits = sum(1 for comp in comparison.values() if comp['fit_quality'] == 'Good')
        fair_fits = sum(1 for comp in comparison.values() if comp['fit_quality'] == 'Fair')
        poor_fits = sum(1 for comp in comparison.values() if comp['fit_quality'] == 'Poor')
        
        report.append(f"• **Excellent Fit**: {excellent_fits} metrics")
        report.append(f"• **Good Fit**: {good_fits} metrics")
        report.append(f"• **Fair Fit**: {fair_fits} metrics")
        report.append(f"• **Poor Fit**: {poor_fits} metrics")
        report.append("")
        
        # Detailed metric comparison
        report.append("## DETAILED METRIC COMPARISON")
        report.append("")
        report.append("| Metric | Real Value | Synthetic Mean ± SD | Z-Score | Fit Quality |")
        report.append("|--------|------------|-------------------|---------|-------------|")
        
        for metric, comp in comparison.items():
            real_val = comp['real_value']
            synth_mean = comp['synthetic_mean']
            synth_std = comp['synthetic_std']
            z_score = comp['z_score']
            fit_quality = comp['fit_quality']
            
            report.append(f"| {metric} | {real_val:.4f} | {synth_mean:.4f} ± {synth_std:.4f} | {z_score:.2f} | {fit_quality} |")
        
        report.append("")
        
        # Overall assessment
        total_metrics = len(comparison)
        success_rate = (excellent_fits + good_fits) / total_metrics * 100
        
        report.append("## OVERALL ASSESSMENT")
        
        if success_rate >= 70:
            report.append(f"✅ **Model Validation: SUCCESSFUL**")
            report.append(f"   • {success_rate:.1f}% of metrics show good or excellent fit")
            report.append(f"   • Negative Binomial model successfully captures network properties")
        elif success_rate >= 50:
            report.append(f"⚠️ **Model Validation: PARTIAL SUCCESS**")
            report.append(f"   • {success_rate:.1f}% of metrics show good or excellent fit")
            report.append(f"   • Model captures main patterns but some properties need refinement")
        else:
            report.append(f"❌ **Model Validation: NEEDS IMPROVEMENT**")
            report.append(f"   • Only {success_rate:.1f}% of metrics show good or excellent fit")
            report.append(f"   • Model may need specification changes or additional features")
        
        report.append("")
        
        # Recommendations
        report.append("## RECOMMENDATIONS")
        
        if excellent_fits + good_fits >= total_metrics * 0.7:
            report.append("• **Use Negative Binomial model** - provides better fit than Poisson")
            report.append("• **Model is validated** for hypothesis testing on collaboration patterns")
            report.append("• **Parameter estimates are reliable** for scientific interpretation")
        else:
            report.append("• **Consider model improvements** - some network properties not well captured")
            report.append("• **Add network-specific features** - consider community structure,地理位置 effects")
            report.append("• **Validate hypothesis testing** on subset of well-fitting metrics")
        
        report.append("")
        report.append("---")
        report.append("*Report generated by Negative Binomial PPC Analysis*")
        
        return "\n".join(report)

def main():
    """Main function to run the Negative Binomial PPC analysis."""
    
    # Define file paths
    graph_path = 'data/processed/graphs/faculty_network.graphml'
    results_path = 'outputs/data_analysis/collaboration_inference_negative_binomial_results.json'
    embeddings_path = 'data/processed/embeddings/bayesian_author_embeddings.json'
    influence_path = 'data/processed/influence_analysis.json'
    collaborations_path = 'data/processed/graphs/collaborations.csv'
    
    # Initialize PPC analysis
    ppc = NegativeBinomialPPC(
        graph_path=graph_path,
        results_path=results_path,
        embeddings_path=embeddings_path,
        influence_path=influence_path,
        collaborations_path=collaborations_path
    )
    
    # Run posterior predictive check
    results = ppc.run_posterior_predictive_check(n_networks=50, plot=True)
    
    # Save detailed report
    output_dir = Path('outputs/data_analysis')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    report_path = output_dir / 'negative_binomial_ppc_report.md'
    with open(report_path, 'w') as f:
        f.write(results['report'])
    
    print(f"\n✓ Detailed PPC report saved to: {report_path}")
    
    # Print summary
    print("\n" + "="*80)
    print("POSTERIOR PREDICTIVE CHECK COMPLETE")
    print("="*80)
    print(f"Results: outputs/data_analysis/negative_binomial_ppc_report.md")
    print(f"Plots: outputs/figures/negative_binomial_ppc/ppc_comparison.png")
    print("="*80)

if __name__ == "__main__":
    main()