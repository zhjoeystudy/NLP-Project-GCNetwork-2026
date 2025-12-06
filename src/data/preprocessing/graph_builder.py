#!/usr/bin/env python3
"""
Graph Construction Module implementing the Two-Step One-Shot algorithm

This module constructs faculty collaboration networks from raw Semantic Scholar JSON data
using a robust three-phase approach that handles data inconsistencies and fragmented author identities.
"""

import json
import os
from pathlib import Path
from collections import defaultdict, Counter
import networkx as nx
import pandas as pd
from tqdm import tqdm
import re


class TwoStepOneShotGraphBuilder:
    """
    Implements the Two-Step One-Shot algorithm for constructing faculty collaboration networks.
    
    The algorithm consists of three phases:
    1. Node Creation & Global ID Mapping
    2. Directed Collaboration Counting  
    3. Edge Reconciliation
    """
    
    def __init__(self, raw_data_path, output_path):
        """
        Initialize the graph builder.
        
        Args:
            raw_data_path (str): Path to raw data directory containing cohort subfolders
            output_path (str): Path to save processed graph files
        """
        self.raw_data_path = Path(raw_data_path)
        self.output_path = Path(output_path)
        self.output_path.mkdir(parents=True, exist_ok=True)
        
        # Global ID mapping: semantic_scholar_id -> canonical_name
        self.id_mapping = {}
        
        # Directed collaboration counts: source -> {target: count}
        self.directed_counts = defaultdict(lambda: defaultdict(int))
        
        # Set of valid faculty nodes
        self.faculty_nodes = set()
        
        # Final graph
        self.graph = nx.Graph()
        
    def _normalize_name(self, name):
        """
        Convert author name to canonical format.
        
        Args:
            name (str): Original author name
            
        Returns:
            str: Canonical name (e.g., "Yifei Zhu" -> "Yifei_Zhu")
        """
        # Remove extra spaces and replace spaces with underscores
        normalized = re.sub(r'\s+', ' ', name.strip())
        return normalized.replace(' ', '_')
    
    def _extract_all_author_ids(self, author_data):
        """
        Extract all author IDs from author data, handling schema variations.
        
        Args:
            author_data (dict): Author data from JSON file
            
        Returns:
            list: All author IDs found
        """
        ids = []
        
        # Extract from author_ids list
        if 'author_ids' in author_data and isinstance(author_data['author_ids'], list):
            ids.extend(author_data['author_ids'])
        
        # Extract from author_data.authorId
        if 'author_data' in author_data and author_data['author_data']:
            author_info = author_data['author_data']
            if 'authorId' in author_info and author_info['authorId']:
                ids.append(str(author_info['authorId']))
        
        return [str(id) for id in ids if id]
    
    def phase1_node_creation_and_mapping(self):
        """
        Phase 1: Node Creation & Global ID Mapping
        
        Goal: Establish the set of valid nodes (faculty members) and map all their 
        Semantic Scholar IDs to a single canonical identifier.
        """
        print("Phase 1: Node Creation & Global ID Mapping")
        print("=" * 50)
        
        # Find all JSON files in raw data directory
        json_files = list(self.raw_data_path.rglob("*.json"))
        print(f"Found {len(json_files)} JSON files to process")
        
        for json_file in tqdm(json_files, desc="Processing author files"):
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # Extract canonical name
                if 'name' in data:
                    canonical_name = self._normalize_name(data['name'])
                    self.faculty_nodes.add(canonical_name)
                    
                    # Extract all IDs and map to canonical name
                    all_ids = self._extract_all_author_ids(data)
                    for author_id in all_ids:
                        self.id_mapping[author_id] = canonical_name
                        
            except Exception as e:
                print(f"Error processing {json_file}: {e}")
                continue
        
        print(f"Created {len(self.faculty_nodes)} faculty nodes")
        print(f"Mapped {len(self.id_mapping)} author IDs to canonical names")
    
    def _resolve_author_id(self, author_id):
        """
        Resolve a raw author ID to canonical name using the global mapping.
        
        Args:
            author_id (str): Raw author ID from Semantic Scholar
            
        Returns:
            str or None: Canonical name if found, None otherwise
        """
        return self.id_mapping.get(str(author_id))
    
    def phase2_directed_collaboration_counting(self):
        """
        Phase 2: Directed Collaboration Counting
        
        Goal: Scan papers to count how many times each author claims a collaboration.
        """
        print("\nPhase 2: Directed Collaboration Counting")
        print("=" * 50)
        
        # Find all JSON files again
        json_files = list(self.raw_data_path.rglob("*.json"))
        
        for json_file in tqdm(json_files, desc="Counting collaborations"):
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # Get source author's canonical name
                source_name = None
                if 'name' in data:
                    source_name = self._normalize_name(data['name'])
                
                if not source_name or source_name not in self.faculty_nodes:
                    continue
                
                # Extract papers
                author_data = data.get('author_data', {})
                papers = author_data.get('papers', [])
                
                # Process each paper
                for paper in papers:
                    authors = paper.get('authors', [])
                    
                    # Extract co-author IDs
                    coauthor_ids = []
                    for author in authors:
                        if 'authorId' in author and author['authorId']:
                            coauthor_ids.append(str(author['authorId']))
                    
                    # Resolve IDs to canonical names and count collaborations
                    valid_coauthors = []
                    for coauthor_id in coauthor_ids:
                        canonical_name = self._resolve_author_id(coauthor_id)
                        if canonical_name and canonical_name in self.faculty_nodes:
                            valid_coauthors.append(canonical_name)
                    
                    # Count collaborations (directed: source -> target)
                    for coauthor in valid_coauthors:
                        if coauthor != source_name:  # Don't count self-collaboration
                            self.directed_counts[source_name][coauthor] += 1
                            
            except Exception as e:
                print(f"Error processing {json_file}: {e}")
                continue
        
        print(f"Counted collaborations for {len(self.directed_counts)} source authors")
    
    def phase3_edge_reconciliation(self):
        """
        Phase 3: Edge Reconciliation
        
        Goal: Merge directed counts into a final undirected weighted edge.
        """
        print("\nPhase 3: Edge Reconciliation")
        print("=" * 50)
        
        # Create the graph
        self.graph = nx.Graph()
        
        # Add all faculty nodes
        for node in self.faculty_nodes:
            self.graph.add_node(node, label=node.replace('_', ' '))
        
        # Track processed pairs to avoid duplicates
        processed_pairs = set()
        
        # Iterate over directed counts to create undirected edges
        # Create a copy to avoid "dictionary changed size during iteration" error
        for source in list(self.directed_counts.keys()):
            targets = self.directed_counts[source]
            for target, source_to_target_count in targets.items():
                # Create canonical pair (smaller name first)
                pair = tuple(sorted([source, target]))
                
                if pair in processed_pairs:
                    continue
                
                processed_pairs.add(pair)
                
                # Get reverse count (use .get() to handle missing keys)
                target_to_source_count = self.directed_counts[target].get(source, 0)
                
                # Calculate weight and inconsistency
                weight = max(source_to_target_count, target_to_source_count)
                is_inconsistent = source_to_target_count != target_to_source_count
                
                # Add edge to graph
                self.graph.add_edge(
                    pair[0], pair[1],
                    weight=weight,
                    inconsistent=is_inconsistent,
                    source_claimed=source_to_target_count,
                    target_claimed=target_to_source_count
                )
        
        print(f"Created graph with {self.graph.number_of_nodes()} nodes and {self.graph.number_of_edges()} edges")
        
        # Count inconsistent edges
        inconsistent_edges = sum(1 for u, v, d in self.graph.edges(data=True) if d.get('inconsistent', False))
        print(f"Found {inconsistent_edges} inconsistent edges")
    
    def save_outputs(self):
        """
        Save all output files as specified in the documentation.
        """
        print("\nSaving output files...")
        print("=" * 30)
        
        # 1. Save faculty_network.graphml
        graphml_path = self.output_path / "faculty_network.graphml"
        nx.write_graphml(self.graph, graphml_path)
        print(f"Saved: {graphml_path}")
        
        # 2. Save collaborations.csv
        edges_data = []
        for u, v, data in self.graph.edges(data=True):
            edges_data.append({
                'Source': u,
                'Target': v,
                'Weight': data['weight'],
                'Is_Inconsistent': data['inconsistent'],
                'Source_Claimed': data['source_claimed'],
                'Target_Claimed': data['target_claimed']
            })
        
        if edges_data:
            df = pd.DataFrame(edges_data)
            csv_path = self.output_path / "collaborations.csv"
            df.to_csv(csv_path, index=False)
            print(f"Saved: {csv_path}")
        
        # 3. Save authors_map.json
        map_path = self.output_path / "authors_map.json"
        with open(map_path, 'w') as f:
            json.dump(self.id_mapping, f, indent=2)
        print(f"Saved: {map_path}")
        
        print(f"\nAll files saved to: {self.output_path}")
    
    def construct_collaboration_network(self):
        """
        Execute the complete Two-Step One-Shot algorithm.
        
        Returns:
            nx.Graph: The constructed collaboration network
        """
        print("Faculty Collaboration Network Construction")
        print("Two-Step One-Shot Algorithm")
        print("=" * 60)
        
        # Execute all three phases
        self.phase1_node_creation_and_mapping()
        self.phase2_directed_collaboration_counting()
        self.phase3_edge_reconciliation()
        
        # Save all outputs
        self.save_outputs()
        
        print("\n" + "=" * 60)
        print("Construction Complete!")
        print(f"Final network: {self.graph.number_of_nodes()} nodes, {self.graph.number_of_edges()} edges")
        
        return self.graph


def construct_collaboration_network(raw_data_path="data/raw/", output_path="data/processed/graphs/"):
    """
    Convenience function to construct collaboration network.
    
    Args:
        raw_data_path (str): Path to raw data directory
        output_path (str): Path to save processed files
        
    Returns:
        nx.Graph: The constructed collaboration network
    """
    builder = TwoStepOneShotGraphBuilder(raw_data_path, output_path)
    return builder.construct_collaboration_network()


if __name__ == "__main__":
    # Execute the construction
    network = construct_collaboration_network()
    
    # Print basic statistics
    print(f"\nBasic Network Statistics:")
    print(f"Nodes: {network.number_of_nodes()}")
    print(f"Edges: {network.number_of_edges()}")
    print(f"Density: {nx.density(network):.4f}")
    print(f"Is connected: {nx.is_connected(network)}")
    print(f"Number of components: {nx.number_connected_components(network)}")