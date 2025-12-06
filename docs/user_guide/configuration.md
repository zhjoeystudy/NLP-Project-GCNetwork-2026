# Configuration Guide

This guide explains the configuration system used in JI-network-S2Version and how to customize it for your specific needs.

## Configuration Overview

The framework uses a centralized configuration system that provides:

- **Environment Variables**: API keys and sensitive settings
- **Configuration Files**: Structured configuration options
- **Runtime Settings**: Dynamic configuration during execution
- **Default Values**: Sensible defaults for all settings

## Configuration Files

### 1. Environment File (.env)

The `.env` file contains environment-specific variables and API keys.

**Location**: Project root directory
**Template**: `.env.example`

#### Required Settings

```bash
# API Keys (Required)
SEMANTIC_SCHOLAR_API_KEY=your_api_key_here

# Email for PyAlex (Optional)
PYALEX_EMAIL=your_email@example.com
```

#### Optional Settings

```bash
# Data Paths
RAW_DATA_PATH=./data/raw
PROCESSED_DATA_PATH=./data/processed
INTERIM_DATA_PATH=./data/interim

# Model Configuration
SENTENCE_TRANSFORMER_MODEL=all-MiniLM-L6-v2
NUM_WORKERS=4
RANDOM_SEED=42

# Analysis Parameters
COLLABORATION_THRESHOLD=0.1
MIN_PAPERS_PER_AUTHOR=2
MAX_AUTHORS_PER_PAPER=20

# Visualization Settings
FIGURE_WIDTH=12
FIGURE_HEIGHT=8
FIGURE_DPI=300
COLOR_PALETTE=viridis

# Logging
LOG_LEVEL=INFO
LOG_FILE_PATH=./outputs/logs/project.log
```

### 2. Main Configuration (config.py)

The `config.py` file contains the main configuration class with all available options.

#### Loading Configuration

```python
from config import get_config

# Load configuration
config = get_config()

# Access configuration values
print(f"Raw data path: {config.RAW_DATA_PATH}")
print(f"API key loaded: {'✓' if config.API_KEYS.get('semantic_scholar') else '✗'}")
```

## Configuration Categories

### 1. Directory Paths

Configure where data and outputs are stored:

```python
# Default directory structure
config.DATA_PATHS = {
    'raw': './data/raw',
    'processed': './data/processed', 
    'interim': './data/interim'
}

config.OUTPUT_PATHS = {
    'figures': './outputs/figures',
    'models': './outputs/models',
    'reports': './outputs/reports',
    'logs': './outputs/logs'
}
```

### 2. API Configuration

Manage API keys and endpoints:

```python
# Semantic Scholar API
config.API_KEYS = {
    'semantic_scholar': 'your_api_key',
    'pyalex_email': 'your_email'
}

# API endpoints
config.API_ENDPOINTS = {
    'semantic_scholar': 'https://api.semanticscholar.org/graph/v1/',
    'pyalex': 'https://api.pyalex.org/'
}

# Rate limiting
config.RATE_LIMITS = {
    'semantic_scholar': {'requests_per_second': 5},
    'pyalex': {'requests_per_second': 10}
}
```

### 3. Analysis Parameters

Configure network analysis settings:

```python
# Network construction parameters
config.NETWORK_PARAMS = {
    'collaboration_threshold': 0.1,
    'min_papers_per_author': 2,
    'max_authors_per_paper': 20,
    'min_citation_count': 0
}

# Community detection parameters
config.COMMUNITY_PARAMS = {
    'algorithm': 'louvain',
    'resolution': 1.0,
    'random_seed': 42
}

# Centrality measures to compute
config.CENTRALITY_MEASURES = [
    'degree', 'betweenness', 'closeness', 
    'eigenvector', 'pagerank'
]
```

### 4. Model Configuration

Configure machine learning models:

```python
# Sentence transformer model
config.MODEL_CONFIG = {
    'sentence_transformer': {
        'model_name': 'all-MiniLM-L6-v2',
        'device': 'auto'
    },
    'keybert': {
        'model_name': 'all-MiniLM-L6-v6',
        'top_n_words': 10
    }
}
```

### 5. Visualization Settings

Configure plot and visualization parameters:

```python
# Figure settings
config.VISUALIZATION_CONFIG = {
    'figure': {
        'width': 12,
        'height': 8,
        'dpi': 300,
        'style': 'seaborn-v0_8'
    },
    'colors': {
        'palette': 'viridis',
        'background': 'white',
        'text': 'black'
    }
}
```

## Configuration Methods

### 1. Environment Variables

Set variables in your shell or `.env` file:

```bash
export SEMANTIC_SCHOLAR_API_KEY=your_key_here
export COLLABORATION_THRESHOLD=0.15
export LOG_LEVEL=DEBUG
```

### 2. Configuration File

Modify `config.py` directly:

```python
class Config:
    def __init__(self):
        # Modify default values here
        self.COLLABORATION_THRESHOLD = 0.15
        self.LOG_LEVEL = "DEBUG"
        # ... other settings
```

### 3. Runtime Configuration

Override settings during execution:

```python
from config import get_config

# Load default config
config = get_config()

# Override specific settings
config.COLLABORATION_THRESHOLD = 0.15
config.ANALYSIS_PARAMS['min_authors'] = 3

# Use modified config
process_network(config)
```

## Advanced Configuration

### Custom Configuration Classes

Create custom configuration classes for different use cases:

```python
class CustomConfig(Config):
    def __init__(self):
        super().__init__()
        # Override specific settings
        self.COLLABORATION_THRESHOLD = 0.2
        self.COMMUNITY_ALGORITHM = 'leiden'
        
    def setup_custom_paths(self):
        # Custom directory setup
        self.DATA_PATHS['custom'] = './custom_data'
        return self

# Use custom configuration
config = CustomConfig().setup_custom_paths()
```

### Configuration Validation

Validate configuration settings:

```python
def validate_config(config):
    """Validate configuration settings"""
    errors = []
    
    # Check required API keys
    if not config.API_KEYS.get('semantic_scholar'):
        errors.append("SEMANTIC_SCHOLAR_API_KEY is required")
    
    # Check directory paths
    for path_name, path in config.DATA_PATHS.items():
        if not os.path.exists(path):
            errors.append(f"Data path '{path_name}' does not exist: {path}")
    
    # Check numerical parameters
    if not 0 <= config.COLLABORATION_THRESHOLD <= 1:
        errors.append("COLLABORATION_THRESHOLD must be between 0 and 1")
    
    return errors

# Validate configuration
errors = validate_config(config)
if errors:
    print("Configuration errors:")
    for error in errors:
        print(f"  - {error}")
```

## Configuration Best Practices

### 1. Environment Separation

Use different configurations for different environments:

```bash
# Development
LOG_LEVEL=DEBUG
CACHE_API_RESPONSES=false

# Production
LOG_LEVEL=INFO
CACHE_API_RESPONSES=true
CACHE_EXPIRATION_HOURS=24
```

### 2. API Key Security

- Never commit API keys to version control
- Use environment variables for sensitive data
- Rotate API keys regularly
- Use read-only keys when possible

### 3. Parameter Documentation

Document all configuration parameters:

```python
class Config:
    """Configuration class for JI-network-S2Version"""
    
    # Data paths
    RAW_DATA_PATH: str = "./data/raw"
    """Path to raw input data directory"""
    
    # Analysis parameters  
    COLLABORATION_THRESHOLD: float = 0.1
    """Minimum collaboration strength for network edges (0-1)"""
    
    MIN_PAPERS_PER_AUTHOR: int = 2
    """Minimum number of papers for author inclusion"""
```

### 4. Configuration Testing

Test configuration changes:

```python
def test_config_changes():
    """Test configuration changes don't break functionality"""
    config = get_config()
    
    # Test data paths exist
    for path_type, path in config.DATA_PATHS.items():
        assert os.path.exists(path), f"Data path {path_type} missing"
    
    # Test API configuration
    if config.API_KEYS.get('semantic_scholar'):
        # Test API connectivity
        test_api_connection()
    
    print("Configuration test passed")

test_config_changes()
```

## Troubleshooting Configuration

### Common Issues

#### 1. Missing API Keys
```bash
# Error: API key not found
# Solution: Check .env file and API_KEYS configuration
```

#### 2. Invalid Paths
```bash
# Error: Data path does not exist
# Solution: Create directories or update paths
```

#### 3. Invalid Parameters
```bash
# Error: Parameter out of range
# Solution: Check parameter constraints
```

### Debug Configuration

Debug configuration issues:

```python
def debug_config():
    """Debug configuration loading"""
    print("=== Configuration Debug ===")
    
    config = get_config()
    
    # Check environment loading
    print(f"Environment loaded: {hasattr(config, 'ENVIRONMENT_LOADED')}")
    
    # Check API keys
    print(f"Semantic Scholar key: {'✓' if config.API_KEYS.get('semantic_scholar') else '✗'}")
    
    # Check paths
    for name, path in config.DATA_PATHS.items():
        exists = os.path.exists(path)
        print(f"Path {name}: {path} {'✓' if exists else '✗'}")
    
    # Check parameters
    print(f"Collaboration threshold: {config.COLLABORATION_THRESHOLD}")
    print(f"Min papers per author: {config.MIN_PAPERS_PER_AUTHOR}")

debug_config()
```

This configuration system provides flexibility while maintaining consistency across the framework. Customize it according to your specific research requirements and data sources.