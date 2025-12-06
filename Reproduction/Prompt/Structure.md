# Repository Structure Documentation

## Overview

This document provides a comprehensive overview of the JI-network-S2Version repository structure, ensuring clear isolation of results from each analysis step and maintaining reproducibility and clarity throughout the research pipeline.

## Project Architecture

### Root Directory Structure

```
d:\files\Undergraduate\FA25\ECE4440J\Project\JI-network-S2Version/
│
├── src/                           # Source code directory
│   ├── data/                      # Data processing modules
│   │   ├── bayesian_pipeline/     # Bayesian analysis pipeline
│   │   └── preprocessing/         # Data preprocessing utilities
│   ├── models/                    # Machine learning models
│   ├── utils/                     # Utility functions
│   └── visualization/             # Plotting and visualization tools
│
├── data/                          # Data directory (isolated from code)
│   ├── raw/                       # Original, unprocessed data
│   │   ├── s2/                    # Semantic Scholar API responses
│   │   └── config/                # Configuration files
│   ├── processed/                 # Cleaned and processed data
│   │   ├── graphs/                # Network graph files
│   │   ├── embeddings/            # Author embedding matrices
│   │   └── bayesian_analysis/     # Bayesian analysis outputs
│   └── interim/                   # Intermediate processing results
│
├── config/                        # Configuration and parameter files
│   ├── model_configs.json         # Model-specific configurations
│   ├── analysis_parameters.yaml   # Analysis hyperparameters
│   └── environment.py             # Environment setup
│
├── notebooks/                     # Jupyter notebooks for exploration
│   ├── data_exploration/          # Initial data analysis
│   ├── model_development/         # Model development and testing
│   └── results_visualization/     # Final results visualization
│
├── tests/                         # Unit and integration tests
│   ├── unit/                      # Individual component tests
│   ├── integration/               # End-to-end pipeline tests
│   └── fixtures/                  # Test data and fixtures
│
├── docs/                          # Documentation directory
│   ├── api/                       # API documentation
│   ├── user_guide/                # User manuals and guides
│   └── developer/                 # Developer documentation
│
├── scripts/                       # Executable scripts and utilities
│   ├── data_collection/           # Data gathering scripts
│   ├── model_training/            # Training and inference scripts
│   └── deployment/                # Deployment utilities
│
├── Reproduction/                  # Documentation reproduction files
│   ├── Retrieval.md               # Data retrieval documentation
│   ├── GraphConstruction.md       # Network construction guide
│   ├── BayesianAnalysis.md        # Bayesian analysis pipeline
│   └── Structure.md               # This file
│
├── outputs/                       # Final results and reports
│   ├── figures/                   # Generated plots and visualizations
│   ├── models/                    # Trained model artifacts
│   ├── reports/                   # Analysis reports and summaries
│   └── metrics/                   # Performance evaluation metrics
│
├── requirements.txt               # Python dependencies
├── config.py                     # Main configuration module
├── setup.py                      # Package setup script
├── .gitignore                    # Git ignore rules
├── README.md                     # Project overview
└── LICENSE                       # License information
```

## Step-by-Step Isolation

### Step 1: Data Retrieval (Retrieval.md)

**Input Directory**: `data/raw/s2/`
- Contains original JSON responses from Semantic Scholar API
- Maintains raw, unprocessed data for auditability
- Includes metadata and API response logs

**Output Directory**: `data/raw/s2/parsed/`
- Structured author data extracted from raw responses
- Processed publication information
- Validation reports and data quality metrics

**Key Files**:
- `src/data_collection/semantic_scholar_api.py` - API integration
- `src/data_processing/data_parser.py` - Raw data processing
- `config.py` - API configuration and parameters

**Reproducibility Artifacts**:
- `logs/data_collection.log` - API call logs
- `metadata/retrieval_metadata.json` - Data collection metadata
- `validation/data_quality_report.json` - Data quality assessment

### Step 2: Graph Construction (GraphConstruction.md)

**Input Directory**: `data/raw/s2/parsed/`
- Cleaned author and publication data
- Extracted collaboration relationships
- Validated author information

**Output Directory**: `data/processed/graphs/`
- Network graph files in multiple formats (GraphML, adjacency list, CSV)
- Node and edge attribute files
- Network statistics and validation reports

**Key Files**:
- `src/models/network_builder.py` - Graph construction logic
- `src/utils/graph_validation.py` - Network validation utilities
- `scripts/generate_network.py` - Network generation script

**Reproducibility Artifacts**:
- `validation/network_statistics.json` - Network metrics
- `validation/graph_validation_report.html` - Validation visualization
- `metadata/construction_parameters.json` - Graph construction parameters

### Step 3: Bayesian Analysis (BayesianAnalysis.md)

**Input Directories**:
- `data/processed/graphs/` - Network graph files
- `data/raw/s2/parsed/` - Author and publication data
- `outputs/models/` - Previously trained embedding models (if applicable)

**Output Directory**: `data/processed/bayesian_analysis/`
- Author embedding matrices
- Community detection results
- Link prediction outputs
- Bayesian inference diagnostics

**Key Files**:
- `src/models/bayesian_pipeline.py` - Main Bayesian analysis pipeline
- `src/models/embedding_models.py` - Embedding generation methods
- `src/inference/mcmc_sampling.py` - MCMC inference procedures
- `scripts/bayesian_analysis.py` - Analysis execution script

**Reproducibility Artifacts**:
- `diagnostics/convergence_plots/` - MCMC convergence diagnostics
- `diagnostics/posterior_samples/` - Full posterior sample traces
- `validation/bayesian_model_validation.json` - Model validation results
- `metadata/analysis_configurations.json` - All analysis parameters

## File Naming Conventions

### Data Files

#### Raw Data
- Format: `YYYY-MM-DD_SOURCE_DESCRIPTION_raw.json`
- Example: `2024-01-15_semantic_scholar_authors_raw.json`

#### Processed Data
- Format: `PROCESSING_STAGE_DESCRIPTION_processed.csv/json/graphml`
- Example: `author_embeddings_processed.npy`

#### Output Files
- Format: `ANALYSIS_TYPE_TIMESTAMP_FORMAT.version`
- Example: `bayesian_inference_2024-01-15_103045.pkl`

### Configuration Files
- Format: `COMPONENT_TYPE_CONFIG.json/yaml`
- Examples:
  - `model_config_bayesian_embedding.json`
  - `parameters_network_analysis.yaml`
  - `environment_development.py`

### Log Files
- Format: `COMPONENT_YYYY-MM-DD.log`
- Example: `semantic_scholar_api_2024-01-15.log`

### Documentation Files
- Format: `PURPOSE_CATEGORY.md`
- Examples:
  - `user_guide_data_retrieval.md`
  - `api_reference_bayesian_models.md`
  - `developer_setup_guide.md`

## Version Control Considerations

### Git Repository Structure

#### Branch Strategy
- `main` - Stable, production-ready code
- `development` - Integration branch for feature development
- `feature/*` - Individual feature branches
- `hotfix/*` - Emergency fixes for production issues

#### Commit Message Format
```
TYPE(SCOPE): DESCRIPTION

[BREAKING CHANGE: description]
[FIXES #issue_number]
[DEPRECATES feature_name]
```

**Types**:
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `style`: Code style changes
- `refactor`: Code refactoring
- `test`: Test additions or modifications
- `chore`: Build process or auxiliary tool changes

#### File Tracking
**Always Tracked**:
- Source code (`src/`, `scripts/`)
- Configuration files (`config/`, `*.py`, `*.yaml`, `*.json`)
- Documentation (`docs/`, `Reproduction/`)
- Requirements and setup files

**Never Tracked**:
- Raw data (`data/raw/`)
- Large model files (`outputs/models/` > 100MB)
- Temporary files (`*.tmp`, `*.log`)
- System files (`.DS_Store`, `Thumbs.db`)

#### Git LFS for Large Files
Use Git Large File Storage for:
- Trained models (> 100MB)
- Large datasets
- Generated visualizations
- Backup files

```bash
# Configure Git LFS
git lfs track "*.pkl"
git lfs track "*.h5"
git lfs track "outputs/models/*"
```

## Documentation Standards

### Code Documentation

#### Docstring Format
```python
def function_name(parameter1: type, parameter2: type) -> return_type:
    """
    Brief description of function purpose.
    
    Detailed description of function behavior, including any
    important algorithmic details or mathematical foundations.
    
    Args:
        parameter1: Description of parameter1, including type and constraints
        parameter2: Description of parameter2, including type and constraints
    
    Returns:
        Description of return value, including type and structure
    
    Raises:
        SpecificError: When and why this exception is raised
        
    Examples:
        >>> result = function_name("test", 42)
        >>> print(result)
        'expected_output'
        
    Note:
        Any additional notes about implementation details,
        performance considerations, or usage warnings.
    """
```

#### Class Documentation
```python
class BayesianInferenceModel:
    """
    Comprehensive Bayesian inference model for academic collaboration networks.
    
    This class implements a full pipeline for Bayesian analysis including
    model specification, parameter estimation, and result interpretation.
    
    Attributes:
        config (Dict): Model configuration parameters
        results (Dict): Inference results and diagnostics
        logger (logging.Logger): Instance-specific logger
        
    Examples:
        >>> model = BayesianInferenceModel(config)
        >>> results = model.fit(data)
        >>> summary = model.generate_summary()
    """
```

### Markdown Documentation Standards

#### Section Headers
- Use consistent heading hierarchy (H1 → H2 → H3)
- H1 for main document title
- H2 for major sections
- H3 for subsections
- H4 for code examples and detailed procedures

#### Code Blocks
```python
# Include language specification for syntax highlighting
def example_function():
    """Function demonstrating code documentation format."""
    return "example"
```

#### Cross-References
- Use relative paths for internal references
- Include anchors for specific sections
- Reference files using format: `path/to/file.md#section`

#### File Structure Documentation
```markdown
## File Structure

```
project_root/
├── src/
│   └── [directory structure]
├── data/
│   └── [directory structure]
└── outputs/
    └── [directory structure]
```
```

## Environment and Dependencies

### Virtual Environment Management

#### Requirements.txt Format
```
# Core dependencies
numpy==1.24.3
pandas==2.0.3
scipy==1.11.1

# Machine learning
scikit-learn==1.3.0
torch==2.0.1
transformers==4.31.0

# Network analysis
networkx==3.1

# Visualization
matplotlib==3.7.2
seaborn==0.12.2
plotly==5.15.0

# Data processing
pydantic==2.1.1
pyro-ppl==1.8.4

# Development tools
pytest==7.4.0
black==23.7.0
flake8==6.0.0

# API access
semanticscholar==0.5.1
pyalex==0.4.0
requests==2.31.0
```

#### Environment Configuration
```python
# config.py - Environment and API configuration
import os
from pathlib import Path

# Directory paths
PROJECT_ROOT = Path(__file__).parent.absolute()
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
LOGS_DIR = PROJECT_ROOT / "logs"

# API configurations
SEMANTIC_SCHOLAR_API_KEY = os.getenv("SEMANTIC_SCHOLAR_API_KEY")
OPENCORPORA_EMAIL = os.getenv("OPENCORPORA_EMAIL")

# Analysis parameters
DEFAULT_EMBEDDING_DIM = 32
DEFAULT_BAYESIAN_SAMPLES = 1000
DEFAULT_MCMC_WARMUP = 500

# Validation thresholds
MIN_PUBLICATIONS_PER_AUTHOR = 5
MIN_COLLABORATION_WEIGHT = 0.1
MAX_MISSING_DATA_RATIO = 0.3
```

### Reproducibility Requirements

#### Seed Management
```python
# utils/reproducibility.py
import random
import numpy as np
import torch

def set_all_seeds(seed: int):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Usage in main scripts
if __name__ == "__main__":
    set_all_seeds(42)  # Fixed seed for reproducibility
```

#### Version Tracking
```python
# utils/versioning.py
import json
import datetime
from pathlib import Path

def track_analysis_version(output_dir: str, analysis_config: dict):
    """Track analysis version and configuration."""
    
    version_info = {
        "timestamp": datetime.datetime.now().isoformat(),
        "analysis_config": analysis_config,
        "git_commit": get_git_commit_hash(),
        "dependencies": get_package_versions()
    }
    
    version_file = Path(output_dir) / "analysis_version.json"
    with open(version_file, 'w') as f:
        json.dump(version_info, f, indent=2)
```

#### Data Integrity Verification
```python
# utils/data_validation.py
import hashlib
import json

def compute_file_hash(file_path: str) -> str:
    """Compute SHA-256 hash of file for integrity verification."""
    hash_sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_sha256.update(chunk)
    return hash_sha256.hexdigest()

def validate_data_integrity(data_dir: str, expected_hashes: dict):
    """Validate integrity of all data files."""
    
    results = {}
    for filename, expected_hash in expected_hashes.items():
        file_path = Path(data_dir) / filename
        if file_path.exists():
            actual_hash = compute_file_hash(str(file_path))
            results[filename] = {
                "expected": expected_hash,
                "actual": actual_hash,
                "valid": actual_hash == expected_hash
            }
        else:
            results[filename] = {
                "error": "File not found",
                "valid": False
            }
    
    return results
```

## Results Organization

### Output Directory Structure

```
outputs/
├── figures/                        # All visualizations and plots
│   ├── network_analysis/
│   │   ├── collaboration_network.png
│   │   ├── centrality_distribution.png
│   │   └── community_structure.png
│   ├── bayesian_analysis/
│   │   ├── embedding_visualization.png
│   │   ├── mcmc_convergence.png
│   │   └── posterior_distributions.png
│   └── comparative_analysis/
│       ├── method_comparison.png
│       └── performance_metrics.png
│
├── models/                         # Trained model artifacts
│   ├── embedding_models/
│   │   ├── author_embedding_v1.pkl
│   │   └── embedding_config_v1.json
│   ├── bayesian_models/
│   │   ├── collaboration_model.pkl
│   │   └── inference_results.pkl
│   └── pretrained_networks/
│       └── faculty_network_v2.graphml
│
├── reports/                        # Analysis reports and summaries
│   ├── technical_reports/
│   │   ├── bayesian_analysis_technical.pdf
│   │   └── network_analysis_report.html
│   ├── executive_summaries/
│   │   └── collaboration_insights_summary.pdf
│   └── research_papers/
│       └── faculty_collaboration_analysis.pdf
│
├── data_analysis/                  # Processed analysis data
│   ├── community_memberships.csv
│   ├── prediction_results.csv
│   └── statistical_summaries.json
│
├── logs/                          # Execution logs
│   ├── analysis_execution.log
│   ├── error_log.log
│   └── performance_metrics.log
│
└── metadata/                       # Analysis metadata
    ├── execution_environment.json
    ├── parameter_sweeps.json
    └── quality_metrics.json
```

### Results Documentation Template

#### Analysis Report Template
```markdown
# Analysis Report: [Analysis Type]

**Date**: [YYYY-MM-DD]
**Analyst**: [Name]
**Analysis Version**: [Version Number]

## Executive Summary
[Brief overview of key findings and implications]

## Methodology
[Detailed description of analytical approach]

## Key Results
### Primary Findings
[Main discoveries with statistical support]

### Secondary Findings
[Additional insights and observations]

## Quality Assessment
### Model Validation
[Validation results and confidence metrics]

### Data Quality
[Data completeness and reliability assessment]

## Limitations
[Known limitations and potential biases]

## Recommendations
[Actionable recommendations based on results]

## Technical Details
### Configuration Parameters
[Complete parameter settings]

### Performance Metrics
[Computational performance and resource usage]

## Appendix
### Data Sources
[Description of input datasets]

### Code Availability
[Links to relevant code sections]
```

## Quality Assurance

### Code Quality Standards

#### Code Style
- Follow PEP 8 for Python code style
- Use Black formatter for consistent formatting
- Maximum line length: 88 characters
- Use type hints for function signatures

#### Testing Requirements
- Minimum 80% code coverage for critical functions
- Unit tests for all utility functions
- Integration tests for data pipelines
- Performance tests for computational bottlenecks

#### Code Review Process
1. Self-review before submission
2. Automated style and static analysis checks
3. Peer review for substantial changes
4. Integration testing for feature branches

### Data Quality Standards

#### Data Validation Rules
```python
# Validation rules for data integrity
VALIDATION_RULES = {
    "author_data": {
        "required_fields": ["name", "affiliation", "papers"],
        "min_papers": 1,
        "name_format": "^[A-Za-z\s,\.\-]+$",
        "max_name_length": 100
    },
    "publication_data": {
        "required_fields": ["title", "authors", "year"],
        "year_range": [1950, 2024],
        "min_title_length": 10,
        "max_abstract_length": 10000
    },
    "network_data": {
        "min_nodes": 10,
        "max_isolated_nodes_ratio": 0.3,
        "min_edge_weight": 0.001
    }
}
```

#### Data Quality Metrics
- Completeness: Percentage of required fields present
- Accuracy: Validation against known correct values
- Consistency: Cross-field validation and logical consistency
- Timeliness: Data freshness and update frequency

### Reproducibility Checklist

#### Pre-Analysis Checklist
- [ ] All random seeds set to fixed values
- [ ] Software versions documented
- [ ] Configuration files saved
- [ ] Data integrity verified
- [ ] Environment setup documented

#### Post-Analysis Checklist
- [ ] All outputs saved with metadata
- [ ] Analysis version tracked
- [ ] Quality metrics calculated
- [ ] Validation results documented
- [ ] Results interpreted and documented

#### Publication Checklist
- [ ] All analysis code available
- [ ] Data sources properly cited
- [ ] Methodology clearly documented
- [ ] Limitations explicitly stated
- [ ] Results independently verifiable

## Usage Examples

### Running Complete Analysis Pipeline

```bash
# Step 1: Setup environment
cd /path/to/JI-network-S2Version
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt

# Step 2: Configure analysis
cp config/example_config.py config/local_config.py
# Edit local_config.py with your parameters

# Step 3: Run data retrieval
python scripts/data_collection/retrieve_faculty_data.py

# Step 4: Construct network
python scripts/network_analysis/build_collaboration_network.py

# Step 5: Run Bayesian analysis
python scripts/bayesian_analysis/run_full_analysis.py

# Step 6: Generate reports
python scripts/reporting/generate_analysis_reports.py
```

### Reproducing Specific Analysis Steps

#### Data Retrieval Only
```python
from src.data_collection.semantic_scholar_api import SemanticScholarRetriever

retriever = SemanticScholarRetriever(config_path="config/api_config.json")
authors_data = retriever.retrieve_author_data(author_list="data/config/faculty_list.json")
```

#### Network Construction Only
```python
from src.network_analysis.faculty_network import FacultyNetworkBuilder

builder = FacultyNetworkBuilder()
network = builder.build_network(
    author_data_path="data/processed/authors_parsed.json",
    output_dir="data/processed/graphs/"
)
```

#### Bayesian Analysis Only
```python
from src.bayesian_analysis.pipeline import BayesianAnalysisPipeline

pipeline = BayesianAnalysisPipeline(config="config/bayesian_config.json")
results = pipeline.run_complete_analysis(
    network_path="data/processed/graphs/faculty_network.graphml",
    output_dir="data/processed/bayesian_results/"
)
```

### Custom Configuration Examples

#### Custom Bayesian Analysis
```yaml
# config/custom_bayesian_analysis.yaml
bayesian_analysis:
  embedding:
    dimension: 64
    method: "variational_inference"
    learning_rate: 0.005
    n_iterations: 10000
  
  community_detection:
    n_clusters: null  # Auto-determine
    min_cluster_size: 3
  
  link_prediction:
    threshold: 0.6
    top_predictions: 25
    validation_split: 0.2
  
  mcmc:
    n_samples: 2000
    warmup: 1000
    target_accept: 0.8
    
  output:
    save_samples: true
    generate_plots: true
    detailed_diagnostics: true
```

This comprehensive repository structure ensures that all analysis steps are properly isolated, documented, and reproducible, providing a robust foundation for academic collaboration network analysis using Bayesian methods and Semantic Scholar data.