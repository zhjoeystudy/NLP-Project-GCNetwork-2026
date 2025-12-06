#!/usr/bin/env python3
"""
Main configuration module for JI-network-S2Version project.

This module provides centralized configuration management for the entire
research pipeline including data retrieval, network construction, and
Bayesian analysis components.
"""

import os
from pathlib import Path
from typing import Dict, Any
import json
import yaml

# Project root directory
PROJECT_ROOT = Path(__file__).parent.absolute()

# Directory paths
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
LOGS_DIR = PROJECT_ROOT / "logs"
CONFIG_DIR = PROJECT_ROOT / "config"
REPRODUCTION_DIR = PROJECT_ROOT / "Reproduction"

# Data directory structure
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
INTERIM_DATA_DIR = DATA_DIR / "interim"

RAW_S2_DIR = RAW_DATA_DIR / "s2"
RAW_CONFIG_DIR = RAW_DATA_DIR / "config"

# Processed data subdirectories
GRAPHS_DIR = PROCESSED_DATA_DIR / "graphs"
EMBEDDINGS_DIR = PROCESSED_DATA_DIR / "embeddings"
BAYESIAN_ANALYSIS_DIR = PROCESSED_DATA_DIR / "bayesian_analysis"

# Outputs directory structure
FIGURES_DIR = OUTPUTS_DIR / "figures"
MODELS_DIR = OUTPUTS_DIR / "models"
REPORTS_DIR = OUTPUTS_DIR / "reports"
DATA_ANALYSIS_DIR = OUTPUTS_DIR / "data_analysis"
OUTPUT_LOGS_DIR = OUTPUTS_DIR / "logs"
OUTPUT_METADATA_DIR = OUTPUTS_DIR / "metadata"

# Figure subdirectories
NETWORK_ANALYSIS_FIGURES = FIGURES_DIR / "network_analysis"
BAYESIAN_ANALYSIS_FIGURES = FIGURES_DIR / "bayesian_analysis"
COMPARATIVE_ANALYSIS_FIGURES = FIGURES_DIR / "comparative_analysis"

# Model subdirectories
EMBEDDING_MODELS_DIR = MODELS_DIR / "embedding_models"
BAYESIAN_MODELS_DIR = MODELS_DIR / "bayesian_models"
PRETRAINED_NETWORKS_DIR = MODELS_DIR / "pretrained_networks"

# Report subdirectories
TECHNICAL_REPORTS_DIR = REPORTS_DIR / "technical_reports"
EXECUTIVE_SUMMARIES_DIR = REPORTS_DIR / "executive_summaries"
RESEARCH_PAPERS_DIR = REPORTS_DIR / "research_papers"

# API configurations
SEMANTIC_SCHOLAR_API_KEY = os.getenv("SEMANTIC_SCHOLAR_API_KEY")
OPENCORPORA_EMAIL = os.getenv("OPENCORPORA_EMAIL")

# Default API settings
SEMANTIC_SCHOLAR_BASE_URL = "https://api.semanticscholar.org/graph/v1/"
DEFAULT_REQUEST_TIMEOUT = 30
DEFAULT_RATE_LIMIT_DELAY = 0.2  # seconds between requests

# Analysis parameters
DEFAULT_EMBEDDING_DIM = 32
DEFAULT_BAYESIAN_SAMPLES = 1000
DEFAULT_MCMC_WARMUP = 500
DEFAULT_MCMC_CHAINS = 4

# Validation thresholds
MIN_PUBLICATIONS_PER_AUTHOR = 5
MIN_COLLABORATION_WEIGHT = 0.1
MAX_MISSING_DATA_RATIO = 0.3

# File naming conventions
TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S"
DATE_FORMAT = "%Y-%m-%d"

# Default analysis configuration
DEFAULT_CONFIG = {
    "data_retrieval": {
        "max_papers_per_author": 500,
        "request_timeout": DEFAULT_REQUEST_TIMEOUT,
        "rate_limit_delay": DEFAULT_RATE_LIMIT_DELAY,
        "retry_attempts": 3,
        "batch_size": 10
    },
    "network_construction": {
        "min_publications_per_author": MIN_PUBLICATIONS_PER_AUTHOR,
        "min_collaboration_weight": MIN_COLLABORATION_WEIGHT,
        "include_self_citations": False,
        "weighted_edges": True
    },
    "bayesian_analysis": {
        "embedding_dim": DEFAULT_EMBEDDING_DIM,
        "num_samples": DEFAULT_BAYESIAN_SAMPLES,
        "warmup_steps": DEFAULT_MCMC_WARMUP,
        "num_chains": DEFAULT_MCMC_CHAINS,
        "learning_rate": 0.01,
        "num_epochs": 100
    },
    "validation": {
        "train_test_split": 0.8,
        "cross_validation_folds": 5,
        "random_seed": 42
    }
}

class Config:
    """Configuration manager for the project."""
    
    def __init__(self, config_file: str = None):
        """
        Initialize configuration.
        
        Args:
            config_file: Path to custom configuration file (JSON or YAML)
        """
        self.config = DEFAULT_CONFIG.copy()
        if config_file and Path(config_file).exists():
            self.load_config(config_file)
    
    def load_config(self, config_file: str):
        """Load configuration from file."""
        config_path = Path(config_file)
        
        with open(config_path, 'r', encoding='utf-8') as f:
            if config_path.suffix.lower() in ['.yaml', '.yml']:
                file_config = yaml.safe_load(f)
            elif config_path.suffix.lower() == '.json':
                file_config = json.load(f)
            else:
                raise ValueError(f"Unsupported config file format: {config_path.suffix}")
        
        # Deep merge the loaded config
        self._deep_update(self.config, file_config)
    
    def _deep_update(self, base_dict: Dict, update_dict: Dict):
        """Recursively update base dictionary with update dictionary."""
        for key, value in update_dict.items():
            if isinstance(value, dict) and key in base_dict and isinstance(base_dict[key], dict):
                self._deep_update(base_dict[key], value)
            else:
                base_dict[key] = value
    
    def get(self, key_path: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation.
        
        Args:
            key_path: Dot-separated path to config value (e.g., 'data_retrieval.max_papers')
            default: Default value if key not found
            
        Returns:
            Configuration value or default
        """
        keys = key_path.split('.')
        value = self.config
        
        try:
            for key in keys:
                value = value[key]
            return value
        except (KeyError, TypeError):
            return default
    
    def set(self, key_path: str, value: Any):
        """
        Set configuration value using dot notation.
        
        Args:
            key_path: Dot-separated path to config value
            value: Value to set
        """
        keys = key_path.split('.')
        config_ref = self.config
        
        # Navigate to the parent of the target key
        for key in keys[:-1]:
            if key not in config_ref:
                config_ref[key] = {}
            config_ref = config_ref[key]
        
        # Set the final key
        config_ref[keys[-1]] = value
    
    def save_config(self, output_file: str, format: str = 'json'):
        """
        Save current configuration to file.
        
        Args:
            output_file: Path to output file
            format: File format ('json' or 'yaml')
        """
        output_path = Path(output_file)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            if format.lower() == 'json':
                json.dump(self.config, f, indent=2, ensure_ascii=False)
            elif format.lower() in ['yaml', 'yml']:
                yaml.dump(self.config, f, default_flow_style=False, indent=2)
            else:
                raise ValueError(f"Unsupported format: {format}")
    
    def get_directory_paths(self) -> Dict[str, Path]:
        """Get all directory paths as a dictionary."""
        return {
            'project_root': PROJECT_ROOT,
            'data_dir': DATA_DIR,
            'outputs_dir': OUTPUTS_DIR,
            'logs_dir': LOGS_DIR,
            'config_dir': CONFIG_DIR,
            'reproduction_dir': REPRODUCTION_DIR,
            'raw_data_dir': RAW_DATA_DIR,
            'processed_data_dir': PROCESSED_DATA_DIR,
            'interim_data_dir': INTERIM_DATA_DIR,
            'raw_s2_dir': RAW_S2_DIR,
            'raw_config_dir': RAW_CONFIG_DIR,
            'graphs_dir': GRAPHS_DIR,
            'embeddings_dir': EMBEDDINGS_DIR,
            'bayesian_analysis_dir': BAYESIAN_ANALYSIS_DIR,
            'figures_dir': FIGURES_DIR,
            'models_dir': MODELS_DIR,
            'reports_dir': REPORTS_DIR,
            'data_analysis_dir': DATA_ANALYSIS_DIR,
            'output_logs_dir': OUTPUT_LOGS_DIR,
            'output_metadata_dir': OUTPUT_METADATA_DIR,
            'network_analysis_figures': NETWORK_ANALYSIS_FIGURES,
            'bayesian_analysis_figures': BAYESIAN_ANALYSIS_FIGURES,
            'comparative_analysis_figures': COMPARATIVE_ANALYSIS_FIGURES,
            'embedding_models_dir': EMBEDDING_MODELS_DIR,
            'bayesian_models_dir': BAYESIAN_MODELS_DIR,
            'pretrained_networks_dir': PRETRAINED_NETWORKS_DIR,
            'technical_reports_dir': TECHNICAL_REPORTS_DIR,
            'executive_summaries_dir': EXECUTIVE_SUMMARIES_DIR,
            'research_papers_dir': RESEARCH_PAPERS_DIR
        }

# Global configuration instance
config = Config()

def setup_directories():
    """Create all necessary directories if they don't exist."""
    directories = [
        DATA_DIR, OUTPUTS_DIR, LOGS_DIR, CONFIG_DIR, REPRODUCTION_DIR,
        RAW_DATA_DIR, PROCESSED_DATA_DIR, INTERIM_DATA_DIR,
        RAW_S2_DIR, RAW_CONFIG_DIR, GRAPHS_DIR, EMBEDDINGS_DIR,
        BAYESIAN_ANALYSIS_DIR, FIGURES_DIR, MODELS_DIR, REPORTS_DIR,
        DATA_ANALYSIS_DIR, OUTPUT_LOGS_DIR, OUTPUT_METADATA_DIR,
        NETWORK_ANALYSIS_FIGURES, BAYESIAN_ANALYSIS_FIGURES,
        COMPARATIVE_ANALYSIS_FIGURES, EMBEDDING_MODELS_DIR,
        BAYESIAN_MODELS_DIR, PRETRAINED_NETWORKS_DIR,
        TECHNICAL_REPORTS_DIR, EXECUTIVE_SUMMARIES_DIR, RESEARCH_PAPERS_DIR
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

def get_timestamp() -> str:
    """Get current timestamp in the standard format."""
    from datetime import datetime
    return datetime.now().strftime(TIMESTAMP_FORMAT)

def get_date() -> str:
    """Get current date in the standard format."""
    from datetime import datetime
    return datetime.now().strftime(DATE_FORMAT)

if __name__ == "__main__":
    # Setup directories and print configuration
    setup_directories()
    print("Configuration initialized successfully!")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Data directory: {DATA_DIR}")
    print(f"Outputs directory: {OUTPUTS_DIR}")
    
    # Print current configuration
    print("\nCurrent configuration:")
    print(json.dumps(config.config, indent=2, ensure_ascii=False))