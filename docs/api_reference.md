# API Reference

This document provides detailed API reference for all modules and functions in the JI-network-S2Version project.

## Configuration Module

### `config.py`

#### Classes

##### `Config`

Main configuration class that loads settings from environment variables and files.

**Attributes:**
- `DATA_PATHS` (dict): Paths to data directories
- `OUTPUT_PATHS` (dict): Paths to output directories  
- `COLLABORATION_THRESHOLD` (float): Minimum collaboration strength for edges (0-1)
- `MIN_PAPERS_PER_AUTHOR` (int): Minimum papers required per author
- `API_KEYS` (dict): API keys for external services
- `LOG_LEVEL` (str): Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)

**Methods:**
- `setup_directories()`: Create required directories if they don't exist
- `validate()`: Validate configuration settings

#### Functions

##### `get_config(config_class=None)`

Load and return a configuration instance.

**Parameters:**
- `config_class` (class, optional): Custom configuration class to use

**Returns:**
- `Config`: Configuration instance

**Example:**
```python
from config import get_config
config = get_config()
```

---

## Data Collection Module

### `scripts/data_collection/fetch_s2_from_markdown.py`

#### Classes

##### `SemanticScholarRetriever`

Main class for retrieving and processing author data from Semantic Scholar.

**Constructor:**
```python
__init__(api_key=None, max_retries=3, retry_delay=1.0)
```

**Parameters:**
- `api_key` (str): Semantic Scholar API key
- `max_retries` (int): Maximum retry attempts for failed requests
- `retry_delay` (float): Delay between retries in seconds

**Methods:**

##### `extract_author_ids_from_markdown(file_path)`

Extract author IDs from markdown file.

**Parameters:**
- `file_path` (str): Path to markdown file

**Returns:**
- `list`: List of author IDs

##### `fetch_author_details(author_id)`

Fetch detailed information for a single author.

**Parameters:**
- `author_id` (str): Author ID from Semantic Scholar

**Returns:**
- `dict`: Author details including papers, affiliations, etc.

##### `save_author_data(author_data, output_dir)`

Save author data to JSON file.

**Parameters:**
- `author_data` (dict): Author data to save
- `output_dir` (str): Output directory path

##### `process_cohort(cohort_name)`

Process all authors in a specific cohort.

**Parameters:**
- `cohort_name` (str): Name of cohort to process

**Returns:**
- `dict`: Processing summary with statistics

---

## Network Analysis Module

### `scripts/analysis/build_network.py`

#### Functions

##### `build_collaboration_network(data_path, collaboration_threshold=0.3, min_papers_per_author=3)`

Build collaboration network from Semantic Scholar data.

**Parameters:**
- `data_path` (str): Path to data directory containing cohort folders
- `collaboration_threshold` (float): Minimum collaboration strength (0-1)
- `min_papers_per_author` (int): Minimum papers per author to include

**Returns:**
- `networkx.Graph`: Collaboration network graph

**Example:**
```python
from scripts.analysis.build_network import build_collaboration_network

G = build_collaboration_network(
    data_path='data/raw/s2/',
    collaboration_threshold=0.3,
    min_papers_per_author=3
)
```

### `scripts/analysis/metrics.py`

#### Functions

##### `calculate_network_metrics(G)`

Calculate comprehensive network metrics.

**Parameters:**
- `G` (networkx.Graph): Network graph

**Returns:**
- `dict`: Dictionary containing metrics:
  - `nodes`: Number of nodes
  - `edges`: Number of edges
  - `density`: Network density
  - `avg_clustering`: Average clustering coefficient
  - `components`: Number of connected components
  - `largest_component_size`: Size of largest component
  - `diameter`: Network diameter (if connected)
  - `avg_shortest_path`: Average shortest path length

##### `calculate_centrality_measures(G)`

Calculate various centrality measures for nodes.

**Parameters:**
- `G` (networkx.Graph): Network graph

**Returns:**
- `dict`: Dictionary with centrality measures:
  - `degree_centrality`
  - `betweenness_centrality`
  - `closeness_centrality`
  - `eigenvector_centrality`

### `scripts/analysis/clustering.py`

#### Functions

##### `detect_communities(G, method='louvain')`

Detect communities in network using specified algorithm.

**Parameters:**
- `G` (networkx.Graph): Network graph
- `method` (str): Community detection method ('louvain', 'leiden', 'girvan_newman')

**Returns:**
- `dict`: Node to community mapping

**Example:**
```python
from scripts.analysis.clustering import detect_communities

communities = detect_communities(G, method='louvain')
```

##### `evaluate_clustering_quality(G, communities)`

Evaluate the quality of community detection.

**Parameters:**
- `G` (networkx.Graph): Network graph
- `communities` (dict): Node to community mapping

**Returns:**
- `dict`: Quality metrics:
  - `modularity`: Modularity score
  - `silhouette_score`: Silhouette score (if labels available)
  - `conductance`: Network conductance
  - `normalized_cut`: Normalized cut metric

---

## Visualization Module

### `scripts/visualization/plot_network.py`

#### Functions

##### `plot_network(G, layout='spring', node_color='default', node_size='degree', edge_width=0.5, save_path=None, **kwargs)`

Create basic network visualization.

**Parameters:**
- `G` (networkx.Graph): Network graph
- `layout` (str): Layout algorithm ('spring', 'circular', 'random', 'kamada_kawai')
- `node_color` (str): Node coloring scheme ('default', 'community', 'degree', 'centrality')
- `node_size` (str): Node sizing scheme ('degree', 'centrality', 'fixed')
- `edge_width` (float): Edge line width
- `save_path` (str, optional): Path to save the plot
- `**kwargs`: Additional matplotlib parameters

**Returns:**
- `matplotlib.figure.Figure`: Figure object

**Example:**
```python
from scripts.visualization.plot_network import plot_network

fig = plot_network(G, 
                   layout='spring',
                   node_color='community',
                   save_path='figures/network.png')
```

### `scripts/visualization/advanced_plots.py`

#### Functions

##### `plot_community_network(G, communities, layout='spring', save_path=None)`

Create detailed community network visualization.

**Parameters:**
- `G` (networkx.Graph): Network graph
- `communities` (dict): Node to community mapping
- `layout` (str): Layout algorithm
- `save_path` (str, optional): Path to save the plot

**Returns:**
- `matplotlib.figure.Figure`: Figure object

##### `plot_degree_distribution(G, save_path=None)`

Plot degree distribution histogram.

**Parameters:**
- `G` (networkx.Graph): Network graph
- `save_path` (str, optional): Path to save the plot

**Returns:**
- `matplotlib.figure.Figure`: Figure object

##### `plot_collaboration_timeline(G, save_path=None)`

Plot collaboration timeline based on paper publication dates.

**Parameters:**
- `G` (networkx.Graph): Network graph
- `save_path` (str, optional): Path to save the plot

**Returns:**
- `matplotlib.figure.Figure`: Figure object

### `scripts/visualization/interactive.py`

#### Functions

##### `create_interactive_network(G, communities=None, save_path=None)`

Create interactive network visualization using Plotly.

**Parameters:**
- `G` (networkx.Graph): Network graph
- `communities` (dict, optional): Node to community mapping
- `save_path` (str, optional): Path to save HTML file

**Returns:**
- `plotly.graph_objects.Figure`: Interactive figure object

**Example:**
```python
from scripts.visualization.interactive import create_interactive_network

fig = create_interactive_network(G, communities, 'interactive.html')
fig.show()
```

---

## Batch Processing Module

### `scripts/analysis/batch_processor.py`

#### Classes

##### `BatchProcessor`

Process multiple analyses with different parameters.

**Constructor:**
```python
__init__(config)
```

**Parameters:**
- `config`: Configuration object

**Methods:**

##### `run_analysis(cohort, output_suffix='', **params)`

Run analysis with specific parameters.

**Parameters:**
- `cohort` (str): Cohort name to analyze
- `output_suffix` (str): Suffix for output files
- `**params`: Additional parameters for analysis

**Returns:**
- `dict`: Analysis results

##### `run_parameter_sweep(parameter, values, **fixed_params)`

Run analysis across parameter sweep.

**Parameters:**
- `parameter` (str): Parameter name to vary
- `values` (list): Values to test
- `**fixed_params`: Fixed parameters for all runs

**Returns:**
- `pandas.DataFrame`: Results from all parameter combinations

---

## Optimization Module

### `scripts/analysis/optimized_analysis.py`

#### Classes

##### `OptimizedAnalyzer`

Optimized network analysis for large datasets.

**Constructor:**
```python
__init__(data_path, use_multiprocessing=True, chunk_size=1000, memory_limit='4GB')
```

**Parameters:**
- `data_path` (str): Path to data directory
- `use_multiprocessing` (bool): Enable multiprocessing
- `chunk_size` (int): Size of data chunks for processing
- `memory_limit` (str): Memory limit for processing

**Methods:**

##### `build_network_optimized()`

Build network with memory and performance optimizations.

**Returns:**
- `networkx.Graph`: Optimized network graph

---

## Utility Functions

### `scripts/utils/data_processing.py`

#### Functions

##### `load_cohort_data(cohort_path)`

Load all data files for a specific cohort.

**Parameters:**
- `cohort_path` (str): Path to cohort directory

**Returns:**
- `dict`: Loaded data for all authors in cohort

##### `filter_authors_by_papers(author_data, min_papers)`

Filter authors based on minimum paper count.

**Parameters:**
- `author_data` (dict): Author data dictionary
- `min_papers` (int): Minimum number of papers

**Returns:**
- `dict`: Filtered author data

### `scripts/utils/file_utils.py`

#### Functions

##### `ensure_directory_exists(path)`

Create directory if it doesn't exist.

**Parameters:**
- `path` (str): Directory path

##### `clean_filename(filename)`

Clean filename for filesystem compatibility.

**Parameters:**
- `filename` (str): Original filename

**Returns:**
- `str`: Cleaned filename

---

## Exceptions

### Custom Exceptions

#### `ConfigurationError`

Raised when configuration is invalid or missing.

```python
from config import ConfigurationError

try:
    config = get_config()
except ConfigurationError as e:
    print(f"Configuration error: {e}")
```

#### `DataProcessingError`

Raised when data processing fails.

```python
from scripts.utils.exceptions import DataProcessingError

try:
    G = build_collaboration_network(data_path)
except DataProcessingError as e:
    print(f"Data processing error: {e}")
```

#### `AnalysisError`

Raised when network analysis fails.

```python
from scripts.utils.exceptions import AnalysisError

try:
    communities = detect_communities(G)
except AnalysisError as e:
    print(f"Analysis error: {e}")
```

---

## Data Formats

### Input Data Format

Author data should be in JSON format with the following structure:

```json
{
  "author_id": "1234567",
  "name": "John Doe",
  "papers": [
    {
      "paperId": "abc123",
      "title": "Paper Title",
      "year": 2020,
      "authors": ["Author1", "Author2"]
    }
  ],
  "affiliation": "University Name",
  "citationCount": 150,
  "hIndex": 10
}
```

### Network Format

The network is represented as a NetworkX graph where:
- **Nodes**: Authors (identified by author_id)
- **Edges**: Collaboration relationships
- **Edge weights**: Collaboration strength (0-1)

### Output Formats

#### Network Metrics (JSON)
```json
{
  "nodes": 150,
  "edges": 300,
  "density": 0.02,
  "avg_clustering": 0.35,
  "components": 5,
  "largest_component_size": 120
}
```

#### Community Detection (JSON)
```json
{
  "communities": {
    "12345": 0,
    "67890": 1,
    "11111": 0
  },
  "quality_metrics": {
    "modularity": 0.45,
    "conductance": 0.25
  }
}
```

---

## Configuration Reference

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `SEMANTIC_SCHOLAR_API_KEY` | API key for Semantic Scholar | None |
| `LOG_LEVEL` | Logging level | INFO |
| `DATA_PATH` | Base data directory | data/raw |
| `OUTPUT_PATH` | Base output directory | output |

### Configuration File Structure

The `config.py` file supports the following structure:

```python
class Config:
    # Paths
    DATA_PATHS = {
        'raw': 'data/raw',
        'processed': 'data/processed',
        'interim': 'data/interim'
    }
    
    OUTPUT_PATHS = {
        'figures': 'figures',
        'models': 'models',
        'reports': 'reports',
        'logs': 'logs'
    }
    
    # Analysis Parameters
    COLLABORATION_THRESHOLD = 0.3
    MIN_PAPERS_PER_AUTHOR = 3
    
    # API Configuration
    API_KEYS = {
        'semantic_scholar': os.getenv('SEMANTIC_SCHOLAR_API_KEY')
    }
    
    # Logging
    LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')
```