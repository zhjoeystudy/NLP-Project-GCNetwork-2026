# Usage Guide

This guide provides comprehensive instructions for using the JI-network-S2Version project for analyzing faculty collaboration networks using Semantic Scholar data.

## Table of Contents

- [Quick Start](#quick-start)
- [Data Collection](#data-collection)
- [Network Analysis](#network-analysis)
- [Visualization](#visualization)
- [Advanced Usage](#advanced-usage)
- [Examples](#examples)

## Quick Start

### 1. Environment Setup

```bash
# Clone or navigate to project directory
cd ECE4440J-Project-GCNetwork-2025

# Set up virtual environment
python -m venv venv
venv\Scripts\activate  # On Windows
source venv/bin/activate  # On Unix/Mac

# Install dependencies
pip install -r requirements.txt

# Copy environment template and configure
cp .env.example .env
# Edit .env with your configuration
```

### 2. Basic Workflow

```python
from config import get_config
from scripts.data_collection.fetch_s2_from_markdown import SemanticScholarRetriever

# Load configuration
config = get_config()

# Initialize retriever
retriever = SemanticScholarRetriever(
    api_key=config.API_KEYS.get('semantic_scholar')
)

# Fetch data
cohorts = ['2006Cohert', '2016Cohert', 'PresentCohert']
for cohort in cohorts:
    retriever.process_cohort(cohort)
```

## Data Collection

### Fetching Author Data

The data collection process uses markdown files containing author information and processes them through the Semantic Scholar API.

```python
from scripts.data_collection.fetch_s2_from_markdown import main

# Process all cohorts
main()
```

### Processing Cohorts

The system processes three main cohorts:
- **2006Cohert**: Faculty data from 2006
- **2016Cohert**: Faculty data from 2016  
- **PresentCohert**: Current faculty data

Each cohort requires:
- Input file: `data/raw/config/[Cohort]Namelist.txt`
- Output directory: `data/raw/s2/[Cohort]/`

### API Configuration

Configure your Semantic Scholar API key in `.env`:

```env
SEMANTIC_SCHOLAR_API_KEY=your_api_key_here
```

## Network Analysis

### Building Collaboration Networks

```python
from scripts.analysis.build_network import build_collaboration_network

# Build network from collected data
G = build_collaboration_network(
    data_path='data/raw/s2/',
    collaboration_threshold=0.3,
    min_papers_per_author=3
)
```

### Network Metrics

Calculate various network metrics:

```python
from scripts.analysis.metrics import calculate_network_metrics

metrics = calculate_network_metrics(G)
print(f"Network density: {metrics['density']}")
print(f"Average clustering: {metrics['avg_clustering']}")
print(f"Number of connected components: {metrics['components']}")
```

### Community Detection

Apply different community detection algorithms:

```python
from scripts.analysis.clustering import detect_communities

# Louvain algorithm
communities_louvain = detect_communities(G, method='louvain')

# Leiden algorithm  
communities_leiden = detect_communities(G, method='leiden')

# Girvan-Newman algorithm
communities_gn = detect_communities(G, method='girvan_newman')
```

## Visualization

### Basic Network Visualization

```python
from scripts.visualization.plot_network import plot_network

# Simple network plot
plot_network(G, 
             layout='spring',
             node_color='community',
             save_path='figures/network_basic.png')
```

### Advanced Visualizations

```python
from scripts.visualization.advanced_plots import (
    plot_community_network,
    plot_degree_distribution,
    plot_collaboration_timeline
)

# Community visualization
plot_community_network(G, communities_louvain, 
                      save_path='figures/communities.png')

# Degree distribution
plot_degree_distribution(G, save_path='figures/degree_dist.png')

# Collaboration timeline
plot_collaboration_timeline(G, save_path='figures/timeline.png')
```

### Interactive Visualizations

For interactive exploration using Plotly:

```python
from scripts.visualization.interactive import create_interactive_network

fig = create_interactive_network(G, communities_louvain)
fig.write_html('figures/interactive_network.html')
```

## Advanced Usage

### Custom Configuration

Create custom configurations by modifying `config.py` or creating environment-specific settings:

```python
from config import Config

class CustomConfig(Config):
    COLLABORATION_THRESHOLD = 0.4
    MIN_PAPERS_PER_AUTHOR = 5
    OUTPUT_PATHS = {
        'figures': 'custom_figures/',
        'models': 'custom_models/',
        'reports': 'custom_reports/',
        'logs': 'custom_logs/'
    }
```

### Batch Processing

Process multiple datasets or configurations:

```python
from scripts.analysis.batch_processor import BatchProcessor

processor = BatchProcessor(config)

# Process multiple cohorts with different parameters
configs = [
    {'threshold': 0.2, 'min_papers': 2},
    {'threshold': 0.3, 'min_papers': 3},
    {'threshold': 0.4, 'min_papers': 5}
]

for i, params in enumerate(configs):
    processor.run_analysis(
        cohort='PresentCohert',
        output_suffix=f'_run_{i+1}',
        **params
    )
```

### Performance Optimization

For large datasets, enable performance optimizations:

```python
from scripts.analysis.optimized_analysis import OptimizedAnalyzer

analyzer = OptimizedAnalyzer(
    data_path='data/raw/s2/',
    use_multiprocessing=True,
    chunk_size=1000,
    memory_limit='4GB'
)

G = analyzer.build_network_optimized()
```

## Examples

### Example 1: Basic Network Analysis

```python
#!/usr/bin/env python3
"""
Basic network analysis example
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from config import get_config
from scripts.analysis.build_network import build_collaboration_network
from scripts.analysis.metrics import calculate_network_metrics
from scripts.analysis.clustering import detect_communities
from scripts.visualization.plot_network import plot_network

def main():
    # Load configuration
    config = get_config()
    
    # Build network
    print("Building collaboration network...")
    G = build_collaboration_network(
        data_path='data/raw/s2/',
        collaboration_threshold=config.COLLABORATION_THRESHOLD,
        min_papers_per_author=config.MIN_PAPERS_PER_AUTHOR
    )
    
    # Calculate metrics
    print("Calculating network metrics...")
    metrics = calculate_network_metrics(G)
    
    # Detect communities
    print("Detecting communities...")
    communities = detect_communities(G, method='louvain')
    
    # Print results
    print(f"Network has {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")
    print(f"Network density: {metrics['density']:.4f}")
    print(f"Number of communities: {len(set(communities.values()))}")
    
    # Create visualization
    plot_network(G, 
                layout='spring',
                node_color='community',
                save_path='figures/example_network.png')
    
    print("Analysis complete! Results saved to figures/")

if __name__ == "__main__":
    main()
```

### Example 2: Comparative Analysis

```python
#!/usr/bin/env python3
"""
Comparative analysis across different parameters
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from config import get_config
from scripts.analysis.build_network import build_collaboration_network
from scripts.analysis.metrics import calculate_network_metrics
from scripts.analysis.clustering import detect_communities
import pandas as pd

def main():
    config = get_config()
    
    # Test different thresholds
    thresholds = [0.1, 0.2, 0.3, 0.4, 0.5]
    results = []
    
    for threshold in thresholds:
        print(f"Testing threshold: {threshold}")
        
        # Build network with current threshold
        G = build_collaboration_network(
            data_path='data/raw/s2/',
            collaboration_threshold=threshold,
            min_papers_per_author=config.MIN_PAPERS_PER_AUTHOR
        )
        
        # Calculate metrics
        metrics = calculate_network_metrics(G)
        
        # Detect communities
        communities = detect_communities(G, method='louvain')
        
        # Store results
        results.append({
            'threshold': threshold,
            'nodes': G.number_of_nodes(),
            'edges': G.number_of_edges(),
            'density': metrics['density'],
            'communities': len(set(communities.values())),
            'avg_clustering': metrics['avg_clustering']
        })
    
    # Create results dataframe
    df = pd.DataFrame(results)
    df.to_csv('reports/threshold_comparison.csv', index=False)
    
    print("Comparative analysis complete!")
    print(df)

if __name__ == "__main__":
    main()
```

### Example 3: Cohort Comparison

```python
#!/usr/bin/env python3
"""
Compare networks across different cohorts
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from config import get_config
from scripts.analysis.build_network import build_collaboration_network
from scripts.analysis.metrics import calculate_network_metrics
import matplotlib.pyplot as plt

def main():
    config = get_config()
    
    cohorts = ['2006Cohert', '2016Cohert', 'PresentCohert']
    cohort_results = {}
    
    for cohort in cohorts:
        print(f"Processing {cohort}...")
        
        # Build network for cohort
        G = build_cohort_network(cohort, config)
        
        # Calculate metrics
        metrics = calculate_network_metrics(G)
        
        cohort_results[cohort] = {
            'nodes': G.number_of_nodes(),
            'edges': G.number_of_edges(),
            'density': metrics['density'],
            'avg_clustering': metrics['avg_clustering']
        }
    
    # Create comparison plots
    create_comparison_plots(cohort_results)
    
    print("Cohort comparison complete!")

def build_cohort_network(cohort, config):
    """Build network for specific cohort"""
    from scripts.analysis.build_network import build_collaboration_network
    
    cohort_path = f"data/raw/s2/{cohort}/"
    return build_collaboration_network(
        data_path=cohort_path,
        collaboration_threshold=config.COLLABORATION_THRESHOLD,
        min_papers_per_author=config.MIN_PAPERS_PER_AUTHOR
    )

def create_comparison_plots(results):
    """Create comparison plots for cohort analysis"""
    cohorts = list(results.keys())
    nodes = [results[c]['nodes'] for c in cohorts]
    edges = [results[c]['edges'] for c in cohorts]
    densities = [results[c]['density'] for c in cohorts]
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Nodes comparison
    axes[0].bar(cohorts, nodes)
    axes[0].set_title('Number of Nodes')
    axes[0].set_ylabel('Nodes')
    
    # Edges comparison
    axes[1].bar(cohorts, edges)
    axes[1].set_title('Number of Edges')
    axes[1].set_ylabel('Edges')
    
    # Density comparison
    axes[2].bar(cohorts, densities)
    axes[2].set_title('Network Density')
    axes[2].set_ylabel('Density')
    
    plt.tight_layout()
    plt.savefig('figures/cohort_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    main()
```

## Troubleshooting

### Common Issues

1. **API Rate Limits**: If you encounter rate limiting, reduce the request frequency or upgrade your API plan.

2. **Memory Issues**: For large datasets, use the optimized analysis functions with chunked processing.

3. **Missing Dependencies**: Ensure all requirements are installed: `pip install -r requirements.txt`

4. **Configuration Errors**: Check that your `.env` file is properly configured and accessible.

### Getting Help

- Check the logs in `logs/` directory for detailed error messages
- Review the configuration guide for setup issues
- Consult the API documentation for data-related questions

### Performance Tips

- Use SSD storage for better I/O performance
- Enable multiprocessing for large datasets
- Monitor memory usage and adjust chunk sizes accordingly
- Consider using data subsampling for initial testing