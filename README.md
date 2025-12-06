# JI-network-S2Version: Academic Collaboration Network Analysis

A comprehensive framework for analyzing academic collaboration networks using Semantic Scholar data and advanced network analysis techniques.

## Overview

This project provides a robust framework for analyzing academic collaboration networks by:

- **Data Collection**: Automated retrieval of author data from Semantic Scholar
- **Network Analysis**: Graph construction and community detection algorithms
- **Bayesian Analysis**: Probabilistic modeling of collaboration patterns
- **Visualization**: Interactive network visualizations and analysis reports

## Features

- **Multi-cohort Analysis**: Support for analyzing multiple time cohorts (2006, 2016, Present)
- **Robust Data Pipeline**: Automated data collection with error handling and retry mechanisms
- **Advanced Analytics**: Multiple community detection algorithms and centrality measures
- **Scalable Architecture**: Modular design supporting various data sources and analysis methods
- **Comprehensive Reporting**: Detailed technical and executive summaries

## Project Structure

```
ECE4440J-Project-GCNetwork-2025/
├── data/                           # Data directories
│   ├── raw/                       # Raw input data
│   ├── processed/                 # Processed datasets
│   └── interim/                   # Intermediate results
├── src/                           # Source code
│   ├── data/                      # Data processing modules
│   ├── models/                    # Machine learning models
│   ├── utils/                     # Utility functions
│   └── visualization/             # Visualization modules
├── scripts/                       # Execution scripts
│   ├── data_collection/           # Data retrieval scripts
│   ├── model_training/            # Model training scripts
│   └── deployment/                # Deployment scripts
├── tests/                         # Testing framework
│   ├── unit/                      # Unit tests
│   ├── integration/               # Integration tests
│   └── fixtures/                  # Test data
├── outputs/                       # Analysis results
│   ├── figures/                   # Generated visualizations
│   ├── models/                    # Trained models
│   └── reports/                   # Analysis reports
├── docs/                          # Documentation
│   ├── user_guide/                # User documentation
│   ├── developer/                 # Developer documentation
│   └── api/                       # API documentation
└── config/                        # Configuration files
```

## Quick Start

### Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/example/ECE4440J-Project-GCNetwork-2025.git
   cd ECE4440J-Project-GCNetwork-2025
   ```

2. **Set up the environment**:
   ```bash
   # Create virtual environment
   python -m venv venv
   venv\Scripts\activate  # On Windows
   # or
   source venv/bin/activate  # On Unix/Linux

   # Install dependencies
   pip install -r requirements.txt
   ```

3. **Configure environment**:
   ```bash
   # Copy environment template
   copy .env.example .env
   
   # Edit .env file with your API keys and settings
   ```

### Data Collection

To retrieve author data from Semantic Scholar:

```bash
# Navigate to scripts directory
cd scripts/data_collection

# Run data collection script
python fetch_s2_from_markdown.py
```

### Configuration

The project uses a centralized configuration system. Key configuration options:

- **API Settings**: Semantic Scholar API keys and endpoints
- **Data Paths**: Directory structures for raw, processed, and interim data
- **Analysis Parameters**: Thresholds, algorithm settings, and defaults
- **Visualization**: Plot settings, color palettes, and output formats

See `config.py` for all available options.

## Usage

### Data Processing

The project supports multiple data processing workflows:

1. **Raw Data Ingestion**: Collect author data from Semantic Scholar
2. **Network Construction**: Build collaboration networks from author-paper relationships
3. **Analysis Pipeline**: Apply clustering, community detection, and centrality analysis
4. **Visualization**: Generate interactive network visualizations

### Analysis Workflow

```python
from config import get_config
from src.data.preprocessing import DataProcessor
from src.models.network_analysis import NetworkAnalyzer

# Initialize configuration
config = get_config()

# Load and process data
processor = DataProcessor(config)
network_data = processor.load_raw_data()

# Perform network analysis
analyzer = NetworkAnalyzer(network_data)
communities = analyzer.detect_communities()
```

## Documentation

- **User Guide**: Comprehensive usage instructions in `docs/user_guide/`
- **Developer Guide**: Technical documentation in `docs/developer/`
- **API Reference**: Detailed API documentation in `docs/api/`

## Dependencies

Key dependencies include:

- **Data Science**: pandas, numpy, scipy, scikit-learn
- **Machine Learning**: torch, transformers, sentence-transformers
- **Network Analysis**: networkx
- **Visualization**: matplotlib, seaborn, plotly
- **Bayesian Analysis**: pyro-ppl
- **API Integration**: requests, semanticscholar, pyalex

See `requirements.txt` for complete list.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Contact

For questions or support, please contact the research team.

## Citation

If you use this framework in your research, please cite:

```
@article{ji-network-s2version,
  title={Academic Collaboration Network Analysis Framework},
  author={Research Team},
  year={2025},
  journal={Project Report}
}
```

## Acknowledgments

- Semantic Scholar for providing comprehensive academic data
- NetworkX for graph analysis capabilities
- The academic research community for inspiration and feedback