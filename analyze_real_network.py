#!/usr/bin/env python3
"""
Analyze the real collaboration network to understand isolated nodes.
"""

import pandas as pd
import networkx as nx
from collections import Counter

def analyze_real_network():
    """Analyze the real collaboration network."""
    # Load collaboration data
    collab_df = pd.read_csv("data/processed/graphs/collaborations.csv")
    
    print("Real Collaboration Network Analysis")
    print("=" * 50)
    print(f"Total edges in CSV: {len(collab_df)}")
    
    # Create NetworkX graph
    G = nx.Graph()
    
    for _, row in collab_df.iterrows():
        G.add_edge(row['Source'], row['Target'], weight=row['Weight'])
    
    print(f"Network edges (after removing duplicates): {G.number_of_edges()}")
    print(f"Network nodes: {G.number_of_nodes()}")
    
    # Calculate degrees
    degrees = dict(G.degree())
    degree_counts = Counter(degrees.values())
    
    print(f"\nDegree Distribution:")
    for degree in sorted(degree_counts.keys()):
        count = degree_counts[degree]
        percentage = count / G.number_of_nodes() * 100
        print(f"  Degree {degree}: {count} authors ({percentage:.1f}%)")
    
    # Count isolated nodes
    isolated_count = degree_counts.get(0, 0)
    print(f"\nIsolated nodes (degree 0): {isolated_count}")
    print(f"Isolation rate: {isolated_count / G.number_of_nodes() * 100:.1f}%")
    
    # Show connected components
    components = list(nx.connected_components(G))
    print(f"\nConnected Components:")
    print(f"Total components: {len(components)}")
    
    for i, component in enumerate(components, 1):
        if len(component) > 1:
            print(f"  Component {i}: {len(component)} nodes")
        else:
            print(f"  Isolated node {i}: {list(component)[0]}")
    
    # Show highest degree nodes
    top_nodes = sorted(degrees.items(), key=lambda x: x[1], reverse=True)[:10]
    print(f"\nTop 10 most connected authors:")
    for author, degree in top_nodes:
        print(f"  {author}: {degree} connections")
    
    return G, degrees

if __name__ == "__main__":
    analyze_real_network()