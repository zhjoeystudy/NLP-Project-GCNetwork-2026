#!/usr/bin/env python3
"""
Network Building Module for Faculty Collaboration Analysis

This module builds collaboration networks from Semantic Scholar data by analyzing
co-authorship relationships across different cohorts.
"""

import json
import os
import sys
from pathlib import Path
from collections import defaultdict, Counter
import networkx as nx
import numpy as np
from tqdm import tqdm

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

try:
    from config import get_config
except ImportError:
    print("Warning: config module not found. Using default paths.")
    get_config = lambda: None


class CollaborationNetworkBuilder:
    """Build and analyze faculty collaboration networks."""
    
    def __init__(self, data_path=None, config=None):
        """
        Initialize the network builder.
        
        Args:
            data_path (str): Path to the data directory
            config: Configuration object
        """
        self.config = config or get_config()
        self.data_path = data_path or (self.config.DATA_PATHS['raw'] if self.config else 'data/raw/s2/S2')
        self.graph = nx.Graph()
        self.author_stats = {}
        self.cohort_data = {}
        
    def load_cohort_data(self, cohort_name):
        """
        Load all author data for a specific cohort.
        
        Args:
            cohort_name (str): Name of the cohort (e.g., '2006Cohert')
            
        Returns:
            dict: Dictionary of author data for the cohort
        """
        cohort_path = Path(self.data_path) / cohort_name
        if not cohort_path.exists():
            raise FileNotFoundError(f"Cohort path not found: {cohort_path}")
        
        author_data = {}
        json_files = list(cohort_path.glob("*.json"))
        
        print(f"Loading {len(json_files)} authors from {cohort_name}...")
        
        for json_file in tqdm(json_files, desc=f"Loading {cohort_name}"):
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    
                # Extract author information
                if 'author_data' in data and data['author_data']:
                    author_info = data['author_data']
                    author_id = author_info.get('authorId')
                    if author_id:
                        author_data[author_id] = {
                            'name': author_info.get('name', ''),
                            'papers': author_info.get('papers', []),
                            'affiliations': author_info.get('affiliations', []),
                            'citation_count': sum(paper.get('citationCount', 0) 
                                                for paper in author_info.get('papers', [])),
                            'paper_count': len(author_info.get('papers', [])),
                            'cohort': cohort_name,
                            'filename': json_file.stem
                        }
                        
            except Exception as e:
                print(f"Error loading {json_file}: {e}")
                continue
                
        return author_data
    
    def build_collaboration_edges(self, author_data):
        """
        Build collaboration edges from co-authorship data.
        
        Args:
            author_data (dict): Author data dictionary
            
        Returns:
            list: List of edges with weights
        """
        edges = []
        collaboration_counts = defaultdict(int)
        
        print("Building collaboration edges...")
        
        for author_id, info in tqdm(author_data.items(), desc="Processing authors"):
            papers = info.get('papers', [])
            
            # For each paper, find all co-authors
            for paper in papers:
                authors = paper.get('authors', [])
                author_ids = [a.get('authorId') for a in authors if a.get('authorId')]
                
                # Create edges between all pairs of co-authors
                for i, author1 in enumerate(author_ids):
                    for j, author2 in enumerate(author_ids[i+1:], i+1):
                        if author1 and author2:
                            # Use tuple with consistent ordering
                            edge = tuple(sorted([author1, author2]))
                            collaboration_counts[edge] += 1
        
        # Convert to list of edges with weights
        for (author1, author2), count in collaboration_counts.items():
            edges.append((author1, author2, count))
            
        return edges
    
    def filter_authors_by_min_papers(self, author_data, min_papers=3):
        """
        Filter authors based on minimum paper count.
        
        Args:
            author_data (dict): Author data dictionary
            min_papers (int): Minimum number of papers required
            
        Returns:
            dict: Filtered author data
        """
        filtered_data = {
            author_id: info for author_id, info in author_data.items()
            if info.get('paper_count', 0) >= min_papers
        }
        
        removed_count = len(author_data) - len(filtered_data)
        print(f"Filtered {removed_count} authors with less than {min_papers} papers")
        print(f"Remaining authors: {len(filtered_data)}")
        
        return filtered_data
    
    def build_network(self, collaboration_threshold=0.3, min_papers_per_author=3):
        """
        Build the complete collaboration network.
        
        Args:
            collaboration_threshold (float): Minimum collaboration strength for edge
            min_papers_per_author (int): Minimum papers per author
            
        Returns:
            nx.Graph: The collaboration network
        """
        print("Building collaboration network...")
        
        # Load data from all cohorts
        all_author_data = {}
        cohort_names = ['2006Cohert', '2016Cohert', 'PresentCohert']
        
        for cohort in cohort_names:
            try:
                cohort_data = self.load_cohort_data(cohort)
                self.cohort_data[cohort] = cohort_data
                all_author_data.update(cohort_data)
            except FileNotFoundError:
                print(f"Warning: {cohort} not found, skipping...")
                continue
        
        if not all_author_data:
            raise ValueError("No author data found")
        
        # Filter authors by minimum papers
        filtered_data = self.filter_authors_by_min_papers(
            all_author_data, min_papers_per_author
        )
        
        # Build collaboration edges
        edges = self.build_collaboration_edges(filtered_data)
        
        # Create NetworkX graph
        self.graph = nx.Graph()
        
        # Add nodes with attributes
        for author_id, info in filtered_data.items():
            self.graph.add_node(
                author_id,
                name=info['name'],
                papers=info['paper_count'],
                citations=info['citation_count'],
                cohort=info['cohort'],
                affiliation=info.get('affiliations', [])
            )
        
        # Add edges with weights
        for author1, author2, collaboration_count in edges:
            if author1 in self.graph and author2 in self.graph:
                # Calculate collaboration strength (normalized collaboration count)
                max_collaborations = max(
                    self.graph.nodes[author1]['papers'],
                    self.graph.nodes[author2]['papers']
                )
                strength = collaboration_count / max_collaborations
                
                if strength >= collaboration_threshold:
                    self.graph.add_edge(
                        author1, author2,
                        weight=collaboration_count,
                        strength=strength,
                        years=[]  # Can be populated with paper years
                    )
        
        print(f"Network built: {self.graph.number_of_nodes()} nodes, {self.graph.number_of_edges()} edges")
        return self.graph
    
    def calculate_network_statistics(self):
        """Calculate comprehensive network statistics."""
        if not self.graph:
            raise ValueError("No network built. Call build_network() first.")
        
        stats = {
            'nodes': self.graph.number_of_nodes(),
            'edges': self.graph.number_of_edges(),
            'density': nx.density(self.graph),
            'is_connected': nx.is_connected(self.graph),
            'connected_components': nx.number_connected_components(self.graph),
        }
        
        if stats['is_connected']:
            stats['diameter'] = nx.diameter(self.graph)
            stats['avg_shortest_path'] = nx.average_shortest_path_length(self.graph)
        else:
            # Get largest component
            largest_cc = max(nx.connected_components(self.graph), key=len)
            subgraph = self.graph.subgraph(largest_cc)
            stats['largest_component_size'] = len(largest_cc)
            stats['largest_component_diameter'] = nx.diameter(subgraph)
            stats['largest_component_avg_path'] = nx.average_shortest_path_length(subgraph)
        
        # Clustering
        stats['avg_clustering'] = nx.average_clustering(self.graph)
        stats['transitivity'] = nx.transitivity(self.graph)
        
        # Degree statistics
        degrees = [d for n, d in self.graph.degree()]
        stats['avg_degree'] = np.mean(degrees)
        stats['max_degree'] = max(degrees)
        stats['min_degree'] = min(degrees)
        
        # Centrality measures
        if self.graph.number_of_nodes() > 1:
            stats['degree_centrality'] = nx.degree_centrality(self.graph)
            stats['betweenness_centrality'] = nx.betweenness_centrality(self.graph)
            stats['closeness_centrality'] = nx.closeness_centrality(self.graph)
            
            try:
                stats['eigenvector_centrality'] = nx.eigenvector_centrality(self.graph)
            except nx.PowerIterationFailedConvergence:
                stats['eigenvector_centrality'] = {}
        
        return stats
    
    def get_top_authors_by_metric(self, metric='degree', top_n=10):
        """
        Get top authors by a specific metric.
        
        Args:
            metric (str): Metric to sort by ('degree', 'betweenness', 'closeness', 'citations')
            top_n (int): Number of top authors to return
            
        Returns:
            list: List of (author_id, value) tuples
        """
        if metric == 'degree':
            values = dict(self.graph.degree())
        elif metric == 'citations':
            values = {n: self.graph.nodes[n].get('citations', 0) for n in self.graph.nodes()}
        elif metric == 'papers':
            values = {n: self.graph.nodes[n].get('papers', 0) for n in self.graph.nodes()}
        elif metric in ['betweenness', 'closeness', 'eigenvector']:
            centrality_key = f'{metric}_centrality'
            if centrality_key not in self.graph.graph:
                # Calculate if not already done
                if centrality_key == 'betweenness_centrality':
                    self.graph.graph[centrality_key] = nx.betweenness_centrality(self.graph)
                elif centrality_key == 'closeness_centrality':
                    self.graph.graph[centrality_key] = nx.closeness_centrality(self.graph)
                elif centrality_key == 'eigenvector_centrality':
                    self.graph.graph[centrality_key] = nx.eigenvector_centrality(self.graph)
            
            values = self.graph.graph[centrality_key]
        else:
            raise ValueError(f"Unknown metric: {metric}")
        
        # Sort by value and return top N
        top_authors = sorted(values.items(), key=lambda x: x[1], reverse=True)[:top_n]
        return top_authors
    
    def save_network(self, output_path='data/processed/graphs/collaboration_network.graphml'):
        """
        Save the network to a file.
        
        Args:
            output_path (str): Path to save the network
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        nx.write_graphml(self.graph, output_path)
        print(f"Network saved to {output_path}")
    
    def save_statistics(self, output_path='data/processed/graphs/network_statistics.json'):
        """
        Save network statistics to a file.
        
        Args:
            output_path (str): Path to save statistics
        """
        stats = self.calculate_network_statistics()
        
        # Convert numpy types to Python types for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_numpy(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(item) for item in obj]
            return obj
        
        stats = convert_numpy(stats)
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(stats, f, indent=2)
        print(f"Network statistics saved to {output_path}")


def main():
    """Main function to build and analyze the collaboration network."""
    print("Faculty Collaboration Network Analysis")
    print("=" * 50)
    
    try:
        # Initialize configuration
        config = get_config()
        
        # Build network
        builder = CollaborationNetworkBuilder()
        graph = builder.build_network(
            collaboration_threshold=0.3,
            min_papers_per_author=3
        )
        
        # Calculate statistics
        stats = builder.calculate_network_statistics()
        
        # Print summary
        print("\nNetwork Statistics:")
        print(f"Nodes: {stats['nodes']}")
        print(f"Edges: {stats['edges']}")
        print(f"Density: {stats['density']:.4f}")
        print(f"Connected: {stats['is_connected']}")
        print(f"Components: {stats['connected_components']}")
        print(f"Average Clustering: {stats['avg_clustering']:.4f}")
        print(f"Average Degree: {stats['avg_degree']:.2f}")
        
        # Get top authors
        print("\nTop 10 Authors by Degree:")
        top_authors = builder.get_top_authors_by_metric('degree', 10)
        for i, (author_id, degree) in enumerate(top_authors, 1):
            author_info = graph.nodes[author_id]
            print(f"{i:2d}. {author_info['name']} ({author_info['cohort']}) - Degree: {degree}")
        
        print("\nTop 10 Authors by Citations:")
        top_authors = builder.get_top_authors_by_metric('citations', 10)
        for i, (author_id, citations) in enumerate(top_authors, 1):
            author_info = graph.nodes[author_id]
            print(f"{i:2d}. {author_info['name']} ({author_info['cohort']}) - Citations: {citations}")
        
        # Save network and statistics
        builder.save_network()
        builder.save_statistics()
        
        print("\nAnalysis complete!")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()