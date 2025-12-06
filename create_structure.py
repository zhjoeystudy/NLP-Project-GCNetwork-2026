#!/usr/bin/env python3
"""
Script to create the repository structure according to Structure.md
"""

import os
from pathlib import Path

def create_directory_structure():
    """Create all necessary directories for the project structure"""
    
    # Define the directory structure
    directories = [
        # Source code directories
        "src/data/bayesian_pipeline",
        "src/data/preprocessing",
        
        # Data directories
        "data/raw/s2",
        "data/raw/config",
        "data/processed/graphs",
        "data/processed/embeddings", 
        "data/processed/bayesian_analysis",
        "data/interim",
        
        # Configuration directories
        "config",
        
        # Notebook directories
        "notebooks/data_exploration",
        "notebooks/model_development",
        "notebooks/results_visualization",
        
        # Test directories
        "tests/unit",
        "tests/integration", 
        "tests/fixtures",
        
        # Documentation directories
        "docs/api",
        "docs/user_guide",
        "docs/developer",
        
        # Script directories
        "scripts/data_collection",
        "scripts/model_training",
        "scripts/deployment",
        
        # Output directories
        "outputs/figures/network_analysis",
        "outputs/figures/bayesian_analysis",
        "outputs/figures/comparative_analysis",
        "outputs/models/embedding_models",
        "outputs/models/bayesian_models",
        "outputs/models/pretrained_networks",
        "outputs/reports/technical_reports",
        "outputs/reports/executive_summaries",
        "outputs/reports/research_papers",
        "outputs/data_analysis",
        "outputs/logs",
        "outputs/metadata",
        
        # Legacy directories that need to be preserved
        "logs",
        "validation",
        "metadata"
    ]
    
    # Create all directories
    for directory in directories:
        full_path = Path(directory)
        full_path.mkdir(parents=True, exist_ok=True)
        print(f"Created: {directory}")
    
    print(f"\nCreated {len(directories)} directories successfully!")

if __name__ == "__main__":
    create_directory_structure()