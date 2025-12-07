#!/usr/bin/env python3
"""
Raw Posterior Predictive Check - Uses fitted parameters directly without baseline correction.
This tests how well the native fitted model predicts the collaboration network.
"""

import json
import os
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from scipy.stats import poisson
from typing import Dict, List, Tuple

class RawPPC:
    """Raw Posterior Predictive Check using fitted parameters directly."""
    
    def __init__(self, 
                 graph_path: str,
                 results_path: str,
                 embeddings_path: str,
                 influence_path: str,
                 collaborations_path: str):
        """
        Initialize Raw PPC analysis.
        
        Args:
            graph_path: Path to faculty network GraphML
            results_path: Path to collaboration inference results JSON
            embeddings_path: Path to author embeddings JSON
            influence_path: Path to influence analysis JSON
            collaborations_path: Path to collaborations CSV
        """
        
        # Load fitted parameters
        print("Loading fitted model parameters...")
        with open(results_path, 'r') as f:
            results = json.load(f)
            self.fitted_params = results['model_results']['params']
        
        print(f"✓ Loaded fitted parameters:")
        print(f"  Alpha: {self.fitted_params['alpha']:.4f}")
        print(f"  Beta: {self.fitted_params['beta']:.4f}")
        print(f"  w_sum: {self.fitted_params['w_sum']:.4f}")
        print(f"  w_diff: {self.fitted_params['w_diff']:.4f}")
        
        # Load author embeddings
        print("Loading author embeddings...")
        with open(embeddings_path, 'r') as f:
            embeddings_data = json.load(f)
            self.embeddings = {}
            for author_name, data in embeddings_data.items():
                self.embeddings[author_name] = np.array(data['posterior_mean'])
        
        # Compute distance statistics
        self._compute_distance_stats()
        
        # Load influence scores
        print("Loading influence scores...")
        with open(influence_path, 'r') as f:
            influence_data = json.load(f)
            self.ri_scores = influence_data.get('ri_scores', {})
        
        # Load real network
        print("Loading real network...")
        self.real_graph = nx.read_graphml(graph_path)
        self.real_nodes = list(self.real_graph.nodes())
        self.n_authors = len(self.real_nodes)
        
        # Load collaborations
        print("Loading collaborations...")
        self.collaborations_df = pd.read_csv(collaborations_path)
        
        print(f"✓ Network loaded: {self.n_authors} authors, {self.real_graph.number_of_edges()} edges")
    
    def _compute_distance_stats(self):
        """Compute distance statistics from embeddings."""
        distances = []
        
        for i, author1 in enumerate(self.embeddings.keys()):
            for j, author2 in enumerate(list(self.embeddings.keys())[i+1:], i+1):
                if author1 in self.embeddings and author2 in self.embeddings:
                    z1 = self.embeddings[author1]
                    z2 = self.embeddings[author2]
                    dist = np.linalg.norm(z1 - z2)
                    distances.append(dist)
        
        self.dist_mean = np.mean(distances)
        self.dist_std = np.std(distances) if len(distances) > 1 else 1.0
        
        print(f"✓ Distance stats: mean={self.dist_mean:.4f}, std={self.dist_std:.4f}")
    
    def _compute_lambda(self, author1: str, author2: str) -> float:
        """
        Compute raw collaboration rate (lambda) using fitted parameters directly.
        NO baseline correction applied.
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
            # Use average distance if embeddings not available
            d_ij = 0.0
        
        # Get influence scores
        ri1 = self.ri_scores.get(author1, 0.0)
        ri2 = self.ri_scores.get(author2, 0.0)
        
        # Compute raw lambda (NO correction)
        lambda_val = np.exp(alpha - beta * d_ij + w_sum * (ri1 + ri2) + w_diff * abs(ri1 - ri2))
        
        return lambda_val

    def simulate_raw_network(self, n_simulations: int = 50) -> List[nx.Graph]:
        """
        Simulate networks using RAW fitted parameters.
        NO baseline correction - tests native model predictions.
        """
        print(f"Simulating {n_simulations} RAW networks...")
        
        simulated_graphs = []
        author_list = self.real_nodes
        
        for sim in range(n_simulations):
            if (sim + 1) % 10 == 0:
                print(f"  Generated {sim + 1}/{n_simulations} networks")
            
            G_sim = nx.Graph()
            G_sim.add_nodes_from(author_list)
            
            # For each possible pair, simulate collaboration using RAW parameters
            for i, author1 in enumerate(author_list):
                for j, author2 in enumerate(author_list[i+1:], i+1):
                    
                    # Get RAW lambda (no correction)
                    lambda_val = self._compute_lambda(author1, author2)
                    
                    # Sample number of collaborations from Poisson
                    collaborations = min(poisson.rvs(mu=lambda_val), 100)
                    
                    if collaborations > 0:
                        G_sim.add_edge(author1, author2, weight=collaborations)
            
            simulated_graphs.append(G_sim)
        
        print(f"✓ Generated {len(simulated_graphs)} RAW networks")
        return simulated_graphs

    def compute_network_metrics(self, graph: nx.Graph) -> Dict[str, float]:
        """Compute key network metrics."""
        if graph.number_of_edges() == 0:
            return {
                'density': 0.0,
                'avg_clustering': 0.0,
                'avg_degree': 0.0,
                'n_edges': 0
            }
        
        return {
            'density': nx.density(graph),
            'avg_clustering': nx.average_clustering(graph),
            'avg_degree': np.mean([d for n, d in graph.degree()]),
            'n_edges': graph.number_of_edges()
        }

    def run_raw_ppc_analysis(self, n_simulations: int = 50) -> Dict:
        """
        Run RAW PPC analysis using fitted parameters directly.
        """
        print("\n" + "="*60)
        print("RAW POSTERIOR PREDICTIVE CHECK (NO CORRECTION)")
        print("="*60)
        
        # Get real network metrics
        real_metrics = self.compute_network_metrics(self.real_graph)
        print(f"Real network metrics:")
        print(f"  Density: {real_metrics['density']:.4f}")
        print(f"  Avg Clustering: {real_metrics['avg_clustering']:.4f}")  
        print(f"  Avg Degree: {real_metrics['avg_degree']:.4f}")
        print(f"  Edges: {real_metrics['n_edges']}")
        
        # Simulate RAW networks
        simulated_graphs = self.simulate_raw_network(n_simulations)
        
        # Compute metrics for all simulated networks
        simulated_metrics = []
        for G_sim in simulated_graphs:
            metrics = self.compute_network_metrics(G_sim)
            simulated_metrics.append(metrics)
        
        # Calculate statistics
        metrics_stats = {}
        for metric_name in real_metrics.keys():
            values = [m[metric_name] for m in simulated_metrics]
            metrics_stats[metric_name] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values),
                'real_value': real_metrics[metric_name],
                'z_score': (real_metrics[metric_name] - np.mean(values)) / np.std(values) if np.std(values) > 0 else 0
            }
        
        # Generate plots
        self._create_raw_ppc_plots(real_metrics, simulated_metrics)
        
        # Create detailed report
        report = self._generate_raw_ppc_report(metrics_stats)
        
        return {
            'real_metrics': real_metrics,
            'simulated_stats': metrics_stats,
            'simulated_metrics': simulated_metrics,
            'report': report
        }

    def _create_raw_ppc_plots(self, real_metrics: Dict, simulated_metrics: List[Dict]):
        """Create RAW PPC visualization plots."""
        
        os.makedirs('outputs/figures/raw_ppc', exist_ok=True)
        
        # Create comprehensive plot
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Raw Posterior Predictive Check Results (NO Correction)', fontsize=16, fontweight='bold')
        
        metrics_to_plot = ['density', 'avg_clustering', 'avg_degree', 'n_edges']
        titles = ['Network Density', 'Average Clustering', 'Average Degree', 'Number of Edges']
        
        for i, (metric, title) in enumerate(zip(metrics_to_plot, titles)):
            row, col = i // 2, i % 2
            ax = axes[row, col]
            
            # Get values
            real_val = real_metrics[metric]
            sim_values = [m[metric] for m in simulated_metrics]
            
            # Create histogram
            ax.hist(sim_values, bins=20, alpha=0.7, color='lightcoral', 
                   edgecolor='black', label='Simulated')
            ax.axvline(real_val, color='red', linestyle='--', linewidth=2, 
                      label=f'Real: {real_val:.4f}')
            
            # Add statistics
            mean_val = np.mean(sim_values)
            ax.axvline(mean_val, color='green', linestyle=':', linewidth=2,
                      label=f'Sim Mean: {mean_val:.4f}')
            
            ax.set_xlabel(title)
            ax.set_ylabel('Frequency')
            ax.set_title(f'{title} Distribution')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('outputs/figures/raw_ppc/raw_metrics_distribution.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✓ Saved RAW PPC plots to outputs/figures/raw_ppc/")

    def _generate_raw_ppc_report(self, metrics_stats: Dict) -> str:
        """Generate detailed RAW PPC assessment report."""
        
        report = []
        report.append("="*60)
        report.append("RAW POSTERIOR PREDICTIVE CHECK REPORT")
        report.append("="*60)
        report.append("")
        
        report.append("MODEL PARAMETERS (RAW - NO CORRECTION):")
        report.append(f"  Alpha: {self.fitted_params['alpha']:.4f}")
        report.append(f"  Beta (Distance): {self.fitted_params['beta']:.4f}")
        report.append(f"  w_sum (Productivity): {self.fitted_params['w_sum']:.4f}")
        report.append(f"  w_diff (Status Gap): {self.fitted_params['w_diff']:.4f}")
        report.append("")
        report.append("Note: Using fitted parameters directly without baseline correction")
        report.append("")
        
        good_fit_count = 0
        total_metrics = 0
        
        for metric_name, stats in metrics_stats.items():
            total_metrics += 1
            real_val = stats['real_value']
            sim_mean = stats['mean']
            sim_std = stats['std']
            z_score = stats['z_score']
            
            # Assess fit (|z_score| < 2 is good)
            fit_status = "GOOD" if abs(z_score) < 2 else "POOR"
            if fit_status == "GOOD":
                good_fit_count += 1
            
            report.append(f"{metric_name.upper()}:")
            report.append(f"  Real Value:    {real_val:.4f}")
            report.append(f"  Sim Mean:      {sim_mean:.4f} ± {sim_std:.4f}")
            report.append(f"  Z-score:       {z_score:.4f}")
            report.append(f"  Status:        {fit_status}")
            report.append("")
        
        # Overall assessment
        report.append("="*60)
        report.append("OVERALL ASSESSMENT")
        report.append("="*60)
        report.append(f"Metrics with good fit: {good_fit_count}/{total_metrics}")
        
        if good_fit_count == total_metrics:
            verdict = "EXCELLENT - Native model captures all key patterns"
        elif good_fit_count >= total_metrics * 0.75:
            verdict = "GOOD - Native model captures most patterns"
        elif good_fit_count >= total_metrics * 0.5:
            verdict = "MODERATE - Native model captures some patterns"
        else:
            verdict = "POOR - Native model fails to capture key structural patterns"
        
        report.append(f"VERDICT: {verdict}")
        report.append("")
        report.append("RAW MODEL ANALYSIS:")
        report.append("• Uses fitted parameters directly without post-hoc corrections")
        report.append("• Tests native model predictive performance")
        report.append("• Shows how well the model estimates collaboration rates")
        
        return "\n".join(report)

def main():
    """Main execution function."""
    
    # Initialize RAW PPC
    ppc = RawPPC(
        graph_path='data/processed/graphs/faculty_network.graphml',
        results_path='outputs/data_analysis/collaboration_inference_complete_results.json',
        embeddings_path='data/processed/embeddings/bayesian_author_embeddings.json',
        influence_path='data/processed/influence_analysis.json',
        collaborations_path='data/processed/graphs/collaborations.csv'
    )
    
    # Run RAW PPC analysis
    results = ppc.run_raw_ppc_analysis(n_simulations=50)
    
    # Print report
    print("\n" + results['report'])
    
    # Save results
    os.makedirs('outputs/figures/raw_ppc', exist_ok=True)
    
    with open('outputs/figures/raw_ppc/raw_ppc_report.txt', 'w') as f:
        f.write(results['report'])
    
    print("✓ Analysis complete! Results saved to outputs/figures/raw_ppc/")

if __name__ == "__main__":
    main()