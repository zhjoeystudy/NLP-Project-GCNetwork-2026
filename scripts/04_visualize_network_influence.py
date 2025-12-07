#!/usr/bin/env python3
"""
Visualize the faculty network with academic influence-based node coloring.
Uses normalized h-index, paper count, and citations to calculate influence scores.
"""

import json
import os
import xml.etree.ElementTree as ET
from typing import Dict, List, Tuple
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patches as mpatches


def load_graphml_with_metadata(graphml_file: str) -> Tuple[nx.Graph, Dict]:
    """
    Load the GraphML file and extract node metadata.
    
    Args:
        graphml_file: Path to the GraphML file
        
    Returns:
        Tuple of (NetworkX graph, metadata dictionary)
    """
    print(f"Loading GraphML file: {graphml_file}")
    
    # Load the graph
    G = nx.read_graphml(graphml_file)
    print(f"Loaded graph with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")
    
    # Extract metadata for each node
    metadata = {}
    for node in G.nodes():
        node_data = G.nodes[node]
        metadata[node] = {
            'name': node,
            'paper_count': int(node_data.get('paper_count', 0)),
            'citation_count': int(node_data.get('citation_count', 0)),
            'h_index': int(node_data.get('h_index', 0)),
            'academic_age': int(node_data.get('academic_age', 0)),
            'semantic_scholar_id': node_data.get('semantic_scholar_id', ''),
            'display_name': node_data.get('display_name', node)
        }
    
    return G, metadata


def calculate_influence_score(metadata: Dict[str, Dict]) -> Dict[str, float]:
    """
    Calculate normalized academic influence scores for all authors.
    
    Uses a combination of normalized h-index, paper count, and citation count.
    
    Args:
        metadata: Dictionary of author metadata
        
    Returns:
        Dictionary mapping author names to influence scores (0-1)
    """
    print("Calculating academic influence scores...")
    
    # Extract values for normalization
    paper_counts = [m['paper_count'] for m in metadata.values()]
    citation_counts = [m['citation_count'] for m in metadata.values()]
    h_indices = [m['h_index'] for m in metadata.values()]
    
    # Calculate max values for normalization
    max_papers = max(paper_counts) if paper_counts else 1
    max_citations = max(citation_counts) if citation_counts else 1
    max_h_index = max(h_indices) if h_indices else 1
    
    print(f"Max values - Papers: {max_papers}, Citations: {max_citations}, H-index: {max_h_index}")
    
    influence_scores = {}
    
    for author, data in metadata.items():
        # Normalize metrics (0-1 scale)
        norm_papers = data['paper_count'] / max_papers
        norm_citations = data['citation_count'] / max_citations
        norm_h_index = data['h_index'] / max_h_index
        
        # Calculate weighted influence score
        # Weights: Citations (40%), H-index (35%), Papers (25%)
        influence = (0.40 * norm_citations + 0.35 * norm_h_index + 0.25 * norm_papers)
        
        influence_scores[author] = {
            'score': influence,
            'normalized_papers': norm_papers,
            'normalized_citations': norm_citations,
            'normalized_h_index': norm_h_index,
            'raw_papers': data['paper_count'],
            'raw_citations': data['citation_count'],
            'raw_h_index': data['h_index']
        }
    
    # Print top influence scores
    sorted_scores = sorted(influence_scores.items(), key=lambda x: x[1]['score'], reverse=True)
    print("\nTop 10 most influential authors:")
    for i, (author, score_data) in enumerate(sorted_scores[:10]):
        print(f"{i+1:2d}. {author:<20} Score: {score_data['score']:.3f} "
              f"(Papers: {score_data['raw_papers']:4d}, Citations: {score_data['raw_citations']:5d}, "
              f"H-index: {score_data['raw_h_index']:2d})")
    
    return influence_scores


def create_influence_color_map(influence_scores: Dict[str, float]) -> Dict[str, Tuple[float, float, float]]:
    """
    Create a color mapping based on influence scores.
    
    Args:
        influence_scores: Dictionary of author influence scores
        
    Returns:
        Dictionary mapping author names to RGB color tuples
    """
    print("Creating color mapping based on influence scores...")
    
    # Create custom colormap (dark red to yellow to green)
    colors = ['#8B0000', '#FF4500', '#FFD700', '#32CD32', '#006400']  # Dark red to dark green
    n_bins = 100
    cmap = LinearSegmentedColormap.from_list('influence', colors, N=n_bins)
    
    color_mapping = {}
    
    for author, score_data in influence_scores.items():
        score = score_data['score']
        # Normalize score to 0-1 range for colormap
        color_rgb = cmap(score)
        color_mapping[author] = color_rgb
    
    return color_mapping


def visualize_network(G: nx.Graph, influence_scores: Dict[str, float], 
                     color_mapping: Dict[str, Tuple[float, float, float]], 
                     output_dir: str) -> None:
    """
    Create and save network visualization with influence-based coloring.
    
    Args:
        G: NetworkX graph
        influence_scores: Dictionary of influence scores
        color_mapping: Dictionary mapping authors to colors
        output_dir: Directory to save visualizations
    """
    print("Creating network visualization...")
    
    # Create figure with subplots
    fig = plt.figure(figsize=(20, 16))
    
    # Main network plot
    ax1 = plt.subplot(2, 2, (1, 3))
    
    # Calculate layout
    print("Computing network layout...")
    pos = nx.spring_layout(G, k=3, iterations=50, seed=42)
    
    # Draw edges
    nx.draw_networkx_edges(G, pos, alpha=0.3, width=0.5, edge_color='gray', ax=ax1)
    
    # Draw nodes with influence-based coloring
    node_colors = [color_mapping.get(node, (0.5, 0.5, 0.5)) for node in G.nodes()]
    node_sizes = [100 + 300 * influence_scores.get(node, {}).get('score', 0) for node in G.nodes()]
    
    nx.draw_networkx_nodes(G, pos, 
                          node_color=node_colors, 
                          node_size=node_sizes,
                          alpha=0.8,
                          ax=ax1)
    
    # Add labels for top 10 most influential authors
    sorted_scores = sorted(influence_scores.items(), key=lambda x: x[1]['score'], reverse=True)
    top_authors = [author for author, _ in sorted_scores[:10]]
    
    # Create label dictionary for top authors
    labels = {}
    for node in G.nodes():
        if node in top_authors:
            # Use short name for readability
            name_parts = node.split('_')
            if len(name_parts) > 2:
                labels[node] = f"{name_parts[0]} {name_parts[1][0]}."
            else:
                labels[node] = node.replace('_', ' ')
    
    nx.draw_networkx_labels(G, pos, labels, font_size=8, font_weight='bold', ax=ax1)
    
    ax1.set_title('Faculty Collaboration Network\n(Node colors reflect academic influence)', 
                  fontsize=16, fontweight='bold', pad=20)
    ax1.axis('off')
    
    # Influence score distribution
    ax2 = plt.subplot(2, 2, 2)
    scores = [score_data['score'] for score_data in influence_scores.values()]
    ax2.hist(scores, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
    ax2.set_xlabel('Academic Influence Score')
    ax2.set_ylabel('Number of Authors')
    ax2.set_title('Distribution of Academic Influence Scores')
    ax2.grid(True, alpha=0.3)
    
    # Top authors metrics comparison
    ax3 = plt.subplot(2, 2, 4)
    top_10 = sorted_scores[:10]
    authors_short = []
    papers = []
    citations = []
    h_indices = []
    
    for author, score_data in top_10:
        # Shorten names for display
        name_parts = author.split('_')
        if len(name_parts) > 1:
            authors_short.append(f"{name_parts[0]}\n{name_parts[1][:8]}")
        else:
            authors_short.append(author[:15])
        
        papers.append(score_data['raw_papers'])
        citations.append(score_data['raw_citations'])
        h_indices.append(score_data['raw_h_index'])
    
    x_pos = np.arange(len(authors_short))
    width = 0.25
    
    ax3.bar(x_pos - width, papers, width, label='Papers', alpha=0.8, color='lightcoral')
    ax3.bar(x_pos, [c/10 for c in citations], width, label='Citations (÷10)', alpha=0.8, color='lightblue')
    ax3.bar(x_pos + width, h_indices, width, label='H-index', alpha=0.8, color='lightgreen')
    
    ax3.set_xlabel('Top Authors')
    ax3.set_ylabel('Count')
    ax3.set_title('Top 10 Authors: Publication Metrics')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(authors_short, rotation=45, ha='right', fontsize=8)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Add color legend
    legend_elements = []
    score_ranges = [
        (0.0, 0.2, 'Low Influence', '#8B0000'),
        (0.2, 0.4, 'Moderate', '#FF4500'),
        (0.4, 0.6, 'Good', '#FFD700'),
        (0.6, 0.8, 'High', '#32CD32'),
        (0.8, 1.0, 'Very High', '#006400')
    ]
    
    for min_val, max_val, label, color in score_ranges:
        legend_elements.append(mpatches.Patch(color=color, label=f'{label} ({min_val:.1f}-{max_val:.1f})'))
    
    ax1.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(0, 1), fontsize=10)
    
    plt.tight_layout()
    
    # Save the visualization
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, 'faculty_network_influence_visualization.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    
    print(f"Network visualization saved to: {output_file}")
    
    # Also save a high-resolution version
    output_file_hd = os.path.join(output_dir, 'faculty_network_influence_visualization_hd.png')
    plt.savefig(output_file_hd, dpi=600, bbox_inches='tight', facecolor='white')
    
    print(f"High-resolution version saved to: {output_file_hd}")
    
    plt.show()


def save_influence_analysis(influence_scores: Dict[str, float], output_file: str) -> None:
    """
    Save detailed influence analysis to JSON file.
    
    Args:
        influence_scores: Dictionary of influence scores
        output_file: Path to save the analysis
    """
    print(f"Saving influence analysis to: {output_file}")
    
    # Create detailed analysis
    analysis = {
        'analysis_date': '2025-12-07',
        'methodology': {
            'influence_calculation': 'Weighted combination of normalized metrics',
            'weights': {
                'citation_count': 0.40,
                'h_index': 0.35,
                'paper_count': 0.25
            },
            'normalization': 'Max-value normalization (0-1 scale)',
            'score_range': '0.0 (lowest) to 1.0 (highest)'
        },
        'statistics': {
            'total_authors': len(influence_scores),
            'min_influence_score': min(score['score'] for score in influence_scores.values()),
            'max_influence_score': max(score['score'] for score in influence_scores.values()),
            'mean_influence_score': np.mean([score['score'] for score in influence_scores.values()]),
            'std_influence_score': np.std([score['score'] for score in influence_scores.values()])
        },
        'top_influential_authors': [
            {
                'rank': i+1,
                'name': author,
                'influence_score': score_data['score'],
                'papers': score_data['raw_papers'],
                'citations': score_data['raw_citations'],
                'h_index': score_data['raw_h_index'],
                'normalized_papers': score_data['normalized_papers'],
                'normalized_citations': score_data['normalized_citations'],
                'normalized_h_index': score_data['normalized_h_index']
            }
            for i, (author, score_data) in enumerate(
                sorted(influence_scores.items(), key=lambda x: x[1]['score'], reverse=True)
            )
        ],
        'all_authors_influence': influence_scores
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)
    
    print(f"Influence analysis saved successfully")


def main():
    """
    Main function to create network visualization with influence-based coloring.
    """
    print("=" * 70)
    print("FACULTY NETWORK VISUALIZATION WITH ACADEMIC INFLUENCE")
    print("=" * 70)
    
    # Define paths
    base_dir = "d:/files/Undergraduate/FA25/ECE4440J/Project/ECE4440J-Project-GCNetwork-2025"
    graphml_file = os.path.join(base_dir, "data", "processed", "graphs", "faculty_network.graphml")
    output_dir = os.path.join(base_dir, "outputs", "figures", "network_analysis")
    analysis_file = os.path.join(base_dir, "data", "processed", "influence_analysis.json")
    
    # Check if GraphML file exists
    if not os.path.exists(graphml_file):
        print(f"Error: GraphML file not found: {graphml_file}")
        return
    
    try:
        # Step 1: Load GraphML with metadata
        G, metadata = load_graphml_with_metadata(graphml_file)
        
        # Step 2: Calculate influence scores
        influence_scores = calculate_influence_score(metadata)
        
        # Step 3: Create color mapping
        color_mapping = create_influence_color_map(influence_scores)
        
        # Step 4: Create visualization
        visualize_network(G, influence_scores, color_mapping, output_dir)
        
        # Step 5: Save detailed analysis
        save_influence_analysis(influence_scores, analysis_file)
        
        print("\n" + "=" * 70)
        print("NETWORK VISUALIZATION COMPLETED SUCCESSFULLY!")
        print("=" * 70)
        print(f"✓ Analyzed {len(metadata)} authors")
        print(f"✓ Calculated academic influence scores")
        print(f"✓ Created network visualization with {G.number_of_edges()} collaboration edges")
        print(f"✓ Saved analysis to: {analysis_file}")
        print(f"✓ Saved visualizations to: {output_dir}")
        
    except Exception as e:
        print(f"Error during visualization: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()