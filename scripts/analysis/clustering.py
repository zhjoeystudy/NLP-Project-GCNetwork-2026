#!/usr/bin/env python3
"""
Community Detection and Clustering Analysis Module

This module applies multiple community detection algorithms to faculty collaboration
networks and compares their performance to identify the best clustering approach.
"""

import json
import os
import sys
from pathlib import Path
from collections import defaultdict
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans
from scipy.cluster.hierarchy import linkage, fcluster
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

try:
    from config import get_config
except ImportError:
    print("Warning: config module not found. Using default paths.")
    get_config = lambda: None


class CommunityDetector:
    """Apply and compare multiple community detection algorithms."""
    
    def __init__(self, graph=None, config=None):
        """
        Initialize the community detector.
        
        Args:
            graph (nx.Graph): The network graph to analyze
            config: Configuration object
        """
        self.config = config or get_config()
        self.graph = graph
        self.algorithms = {}
        self.results = {}
        
    def detect_communities_louvain(self, resolution=1.0):
        """
        Detect communities using the Louvain algorithm.
        
        Args:
            resolution (float): Resolution parameter for modularity optimization
            
        Returns:
            dict: Node to community mapping
        """
        try:
            import community as community_louvain
        except ImportError:
            print("python-louvain package not installed. Using NetworkX implementation.")
            return self._louvain_networkx(resolution)
        
        # Convert to format expected by python-louvain
        partition = community_louvain.best_partition(self.graph, resolution=resolution)
        return partition
    
    def _louvain_networkx(self, resolution=1.0):
        """
        Louvain algorithm using NetworkX (fallback implementation).
        
        Args:
            resolution (float): Resolution parameter
            
        Returns:
            dict: Node to community mapping
        """
        # Use greedy modularity maximization as fallback
        communities = nx.community.greedy_modularity_communities(
            self.graph, resolution=resolution
        )
        
        partition = {}
        for i, community in enumerate(communities):
            for node in community:
                partition[node] = i
        
        return partition
    
    def detect_communities_leiden(self, resolution=1.0):
        """
        Detect communities using the Leiden algorithm.
        
        Args:
            resolution (float): Resolution parameter
            
        Returns:
            dict: Node to community mapping
        """
        try:
            from cdlib import algorithms
            import networkx as nx
            
            # Convert to format expected by cdlib
            coms = algorithms.leiden(self.graph, resolution=partition)
            
            # Convert to node-community mapping
            partition = {}
            for i, community in enumerate(coms.communities):
                for node in community:
                    partition[node] = i
            
            return partition
            
        except ImportError:
            print("cdlib package not installed. Falling back to greedy modularity.")
            return self._louvain_networkx(resolution)
    
    def detect_communities_girvan_newman(self, n_communities=None):
        """
        Detect communities using the Girvan-Newman algorithm.
        
        Args:
            n_communities (int): Number of communities to extract
            
        Returns:
            dict: Node to community mapping
        """
        communities = nx.community.girvan_newman(self.graph)
        
        if n_communities is None:
            # Use the partition with highest modularity
            best_partition = None
            best_modularity = -1
            best_communities = None
            
            for i, communities_set in enumerate(communities):
                if i > 10:  # Limit iterations
                    break
                    
                # Convert to partition format
                partition = {}
                for j, community in enumerate(communities_set):
                    for node in community:
                        partition[node] = j
                
                # Calculate modularity
                modularity = nx.community.modularity(self.graph, communities_set)
                
                if modularity > best_modularity:
                    best_modularity = modularity
                    best_partition = partition
                    best_communities = communities_set
            
            return best_partition
        else:
            # Extract specific number of communities
            for i, communities_set in enumerate(communities):
                if i >= n_communities - 1:
                    break
            
            partition = {}
            for j, community in enumerate(communities_set):
                for node in community:
                    partition[node] = j
            
            return partition
    
    def detect_communities_label_propagation(self):
        """
        Detect communities using label propagation algorithm.
        
        Returns:
            dict: Node to community mapping
        """
        communities = list(nx.community.label_propagation_communities(self.graph))
        
        partition = {}
        for i, community in enumerate(communities):
            for node in community:
                partition[node] = i
        
        return partition
    
    def detect_communities_spectral_clustering(self, n_clusters=None):
        """
        Detect communities using spectral clustering on the graph Laplacian.
        
        Args:
            n_clusters (int): Number of clusters (if None, estimated automatically)
            
        Returns:
            dict: Node to community mapping
        """
        nodes = list(self.graph.nodes())
        n_nodes = len(nodes)
        
        if n_clusters is None:
            # Estimate number of clusters using eigengap heuristic
            L = nx.normalized_laplacian_matrix(self.graph).toarray()
            eigenvalues = np.linalg.eigvals(L)
            eigenvalues = np.sort(eigenvalues)
            
            # Find largest eigengap
            eigengaps = eigenvalues[1:] - eigenvalues[:-1]
            n_clusters = np.argmax(eigengaps[:min(10, len(eigengaps))]) + 2
        
        # Create affinity matrix
        A = nx.adjacency_matrix(self.graph).toarray()
        
        # Apply spectral clustering
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        labels = kmeans.fit_predict(A)
        
        # Convert to partition format
        partition = {}
        for i, node in enumerate(nodes):
            partition[node] = labels[i]
        
        return partition
    
    def apply_all_algorithms(self, algorithms=None):
        """
        Apply multiple community detection algorithms.
        
        Args:
            algorithms (list): List of algorithm names to apply
            
        Returns:
            dict: Results from all algorithms
        """
        if algorithms is None:
            algorithms = ['louvain', 'girvan_newman', 'label_propagation', 'spectral']
        
        self.results = {}
        
        for alg_name in tqdm(algorithms, desc="Applying algorithms"):
            try:
                print(f"Applying {alg_name}...")
                
                if alg_name == 'louvain':
                    partition = self.detect_communities_louvain()
                    self.algorithms[alg_name] = 'python-louvain' if self._check_louvain_installed() else 'networkx'
                
                elif alg_name == 'girvan_newman':
                    partition = self.detect_communities_girvan_newman()
                    self.algorithms[alg_name] = 'networkx'
                
                elif alg_name == 'label_propagation':
                    partition = self.detect_communities_label_propagation()
                    self.algorithms[alg_name] = 'networkx'
                
                elif alg_name == 'spectral':
                    partition = self.detect_communities_spectral_clustering()
                    self.algorithms[alg_name] = 'sklearn'
                
                else:
                    print(f"Unknown algorithm: {alg_name}")
                    continue
                
                # Calculate quality metrics
                metrics = self.calculate_clustering_metrics(partition)
                metrics['algorithm'] = alg_name
                metrics['implementation'] = self.algorithms.get(alg_name, 'unknown')
                
                self.results[alg_name] = {
                    'partition': partition,
                    'metrics': metrics
                }
                
                print(f"  {alg_name}: {metrics['num_communities']} communities, "
                      f"modularity: {metrics['modularity']:.4f}")
                
            except Exception as e:
                print(f"Error applying {alg_name}: {e}")
                continue
        
        return self.results
    
    def _check_louvain_installed(self):
        """Check if python-louvain package is installed."""
        try:
            import community
            return True
        except ImportError:
            return False
    
    def calculate_clustering_metrics(self, partition):
        """
        Calculate comprehensive clustering quality metrics.
        
        Args:
            partition (dict): Node to community mapping
            
        Returns:
            dict: Quality metrics
        """
        # Convert partition to community sets
        communities = defaultdict(set)
        for node, community_id in partition.items():
            communities[community_id].add(node)
        
        community_sets = list(communities.values())
        
        metrics = {
            'num_communities': len(community_sets),
            'modularity': nx.community.modularity(self.graph, community_sets),
            'coverage': self.calculate_coverage(self.graph, community_sets),
            'performance': self.calculate_performance(self.graph, community_sets)
        }
        
        # Calculate silhouette score if possible
        try:
            if len(community_sets) > 1:
                metrics['silhouette_score'] = self.calculate_silhouette_score(partition)
            else:
                metrics['silhouette_score'] = -1
        except Exception:
            metrics['silhouette_score'] = -1
        
        # Community size statistics
        community_sizes = [len(community) for community in community_sets]
        metrics['avg_community_size'] = np.mean(community_sizes)
        metrics['min_community_size'] = min(community_sizes)
        metrics['max_community_size'] = max(community_sizes)
        metrics['std_community_size'] = np.std(community_sizes)
        
        # Network partition metrics
        metrics['intra_community_edges'] = self.count_intra_community_edges(self.graph, community_sets)
        metrics['inter_community_edges'] = self.count_inter_community_edges(self.graph, community_sets)
        metrics['partition_density'] = metrics['intra_community_edges'] / (
            metrics['intra_community_edges'] + metrics['inter_community_edges']
        )
        
        return metrics
    
    def calculate_coverage(self, graph, communities):
        """Calculate the coverage of a partition."""
        intra_edges = sum(len(list(nx.edge_boundary(graph, community))) 
                         for community in communities)
        total_edges = graph.number_of_edges()
        return 1 - (intra_edges / total_edges) if total_edges > 0 else 0
    
    def calculate_performance(self, graph, communities):
        """Calculate the performance of a partition."""
        total_nodes = graph.number_of_nodes()
        intra_edges = sum(len(list(nx.edge_boundary(graph, community))) 
                         for community in communities)
        return (intra_edges + total_nodes**2 - sum(len(c)**2 for c in communities)) / total_nodes**2
    
    def calculate_silhouette_score(self, partition):
        """Calculate silhouette score for clustering."""
        if len(set(partition.values())) <= 1:
            return -1
        
        # Create node to index mapping
        nodes = list(self.graph.nodes())
        node_to_idx = {node: i for i, node in enumerate(nodes)}
        
        # Create feature matrix (using adjacency information)
        n_nodes = len(nodes)
        features = np.zeros((n_nodes, n_nodes))
        
        for i, node1 in enumerate(nodes):
            for j, node2 in enumerate(nodes):
                if i != j:
                    features[i, j] = 1 if self.graph.has_edge(node1, node2) else 0
        
        # Create labels
        labels = [partition[node] for node in nodes]
        
        # Calculate silhouette score
        try:
            score = silhouette_score(features, labels, metric='precomputed')
            return score
        except Exception:
            return -1
    
    def count_intra_community_edges(self, graph, communities):
        """Count edges within communities."""
        intra_edges = 0
        for community in communities:
            subgraph = graph.subgraph(community)
            intra_edges += subgraph.number_of_edges()
        return intra_edges
    
    def count_inter_community_edges(self, graph, communities):
        """Count edges between communities."""
        return self.count_intra_community_edges(graph, communities)
    
    def compare_algorithms(self):
        """
        Compare the performance of different algorithms.
        
        Returns:
            pd.DataFrame: Comparison results
        """
        if not self.results:
            raise ValueError("No results available. Run apply_all_algorithms() first.")
        
        comparison_data = []
        
        for alg_name, result in self.results.items():
            metrics = result['metrics'].copy()
            metrics['algorithm'] = alg_name
            metrics['implementation'] = result.get('implementation', 'unknown')
            comparison_data.append(metrics)
        
        df = pd.DataFrame(comparison_data)
        df = df.sort_values('modularity', ascending=False)
        
        return df
    
    def get_best_algorithm(self, metric='modularity'):
        """
        Get the best performing algorithm based on a metric.
        
        Args:
            metric (str): Metric to use for comparison
            
        Returns:
            tuple: (algorithm_name, results_dict)
        """
        if not self.results:
            raise ValueError("No results available. Run apply_all_algorithms() first.")
        
        best_alg = None
        best_score = -1
        best_results = None
        
        for alg_name, result in self.results.items():
            score = result['metrics'].get(metric, -1)
            if score > best_score:
                best_score = score
                best_alg = alg_name
                best_results = result
        
        return best_alg, best_results
    
    def analyze_community_characteristics(self, partition):
        """
        Analyze characteristics of detected communities.
        
        Args:
            partition (dict): Node to community mapping
            
        Returns:
            dict: Community characteristics
        """
        communities = defaultdict(set)
        for node, community_id in partition.items():
            communities[community_id].add(node)
        
        characteristics = {}
        
        for comm_id, community in communities.items():
            subgraph = self.graph.subgraph(community)
            
            # Basic statistics
            characteristics[comm_id] = {
                'size': len(community),
                'density': nx.density(subgraph),
                'avg_clustering': nx.average_clustering(subgraph),
                'nodes': list(community)
            }
            
            # Top nodes by degree within community
            degrees = subgraph.degree()
            top_nodes = sorted(degrees, key=lambda x: x[1], reverse=True)[:5]
            characteristics[comm_id]['top_nodes'] = [
                {'node': node, 'degree': degree}
                for node, degree in top_nodes
            ]
            
            # Cohort distribution
            cohorts = [self.graph.nodes[node]['cohort'] for node in community]
            characteristics[comm_id]['cohort_distribution'] = dict(pd.Series(cohorts).value_counts())
            
            # Citation statistics
            citations = [self.graph.nodes[node].get('citations', 0) for node in community]
            characteristics[comm_id]['citation_stats'] = {
                'total': sum(citations),
                'avg': np.mean(citations),
                'max': max(citations) if citations else 0
            }
        
        return characteristics
    
    def save_results(self, output_dir='data/processed/graphs'):
        """
        Save clustering results to files.
        
        Args:
            output_dir (str): Directory to save results
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Save algorithm comparison
        comparison_df = self.compare_algorithms()
        comparison_path = os.path.join(output_dir, 'clustering_comparison.csv')
        comparison_df.to_csv(comparison_path, index=False)
        
        # Save detailed results
        for alg_name, result in self.results.items():
            # Save partition
            partition_path = os.path.join(output_dir, f'communities_{alg_name}.json')
            with open(partition_path, 'w') as f:
                json.dump(result['partition'], f, indent=2)
            
            # Save metrics
            metrics_path = os.path.join(output_dir, f'metrics_{alg_name}.json')
            with open(metrics_path, 'w') as f:
                json.dump(result['metrics'], f, indent=2)
        
        print(f"Results saved to {output_dir}")


def main():
    """Main function to run community detection analysis."""
    print("Faculty Collaboration Network - Community Detection Analysis")
    print("=" * 70)
    
    try:
        # Load or build the network
        network_path = 'data/processed/graphs/collaboration_network.graphml'
        
        if os.path.exists(network_path):
            print("Loading existing network...")
            graph = nx.read_graphml(network_path)
        else:
            print("Building network from scratch...")
            from scripts.analysis.build_network import CollaborationNetworkBuilder
            
            builder = CollaborationNetworkBuilder()
            graph = builder.build_network(
                collaboration_threshold=0.3,
                min_papers_per_author=3
            )
        
        print(f"Network loaded: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
        
        # Initialize community detector
        detector = CommunityDetector(graph)
        
        # Apply all algorithms
        print("\nApplying community detection algorithms...")
        results = detector.apply_all_algorithms()
        
        # Compare algorithms
        print("\nAlgorithm Comparison:")
        print("-" * 50)
        comparison_df = detector.compare_algorithms()
        print(comparison_df[['algorithm', 'num_communities', 'modularity', 'coverage', 'performance']].to_string(index=False))
        
        # Get best algorithm
        best_alg, best_result = detector.get_best_algorithm()
        print(f"\nBest algorithm: {best_alg}")
        print(f"  Modularity: {best_result['metrics']['modularity']:.4f}")
        print(f"  Communities: {best_result['metrics']['num_communities']}")
        
        # Analyze community characteristics
        print("\nAnalyzing community characteristics...")
        characteristics = detector.analyze_community_characteristics(best_result['partition'])
        
        print("\nCommunity Summary:")
        print("-" * 30)
        for comm_id, char in characteristics.items():
            print(f"Community {comm_id}: {char['size']} members, "
                  f"density: {char['density']:.3f}")
            if char['cohort_distribution']:
                cohorts = ', '.join([f"{k}: {v}" for k, v in char['cohort_distribution'].items()])
                print(f"  Cohorts: {cohorts}")
        
        # Save results
        detector.save_results()
        
        print("\nCommunity detection analysis complete!")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()