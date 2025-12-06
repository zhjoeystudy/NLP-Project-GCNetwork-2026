#!/usr/bin/env python3
"""
Setup script for JI-network-S2Version project.

This script handles the installation and setup of the project package,
including dependency management and environment configuration.
"""

from setuptools import setup, find_packages
from pathlib import Path
import os

# Read README for long description
README_PATH = Path(__file__).parent / "README.md"
if README_PATH.exists():
    with open(README_PATH, 'r', encoding='utf-8') as f:
        long_description = f.read()
else:
    long_description = "JI-network-S2Version: A comprehensive framework for academic collaboration network analysis"

# Read requirements
REQUIREMENTS_PATH = Path(__file__).parent / "requirements.txt"
if REQUIREMENTS_PATH.exists():
    with open(REQUIREMENTS_PATH, 'r', encoding='utf-8') as f:
        requirements = [line.strip() for line in f.readlines() 
                       if line.strip() and not line.startswith('#')]
else:
    # Default requirements based on the project structure
    requirements = [
        "numpy>=1.21.0",
        "pandas>=1.3.0", 
        "scipy>=1.7.0",
        "scikit-learn>=1.0.0",
        "torch>=1.9.0",
        "networkx>=2.6.0",
        "matplotlib>=3.4.0",
        "seaborn>=0.11.0",
        "tqdm>=4.62.0",
        "requests>=2.26.0",
        "transformers>=4.20.0",
        "sentence-transformers>=2.2.0",
        "keybert>=0.5.0",
        "plotly>=5.15.0",
        "pyalex",
        "semanticscholar",
        "python-dotenv",
        "pyro-ppl>=1.8.4",
        "pydantic>=2.1.1"
    ]

# Optional dependencies for different components
EXTRAS_REQUIRE = {
    "bayesian": ["pyro-ppl>=1.8.4", "pytorch>=1.9.0"],
    "nlp": ["transformers>=4.20.0", "sentence-transformers>=2.2.0", "keybert>=0.5.0"],
    "visualization": ["plotly>=5.15.0", "bokeh>=2.4.0"],
    "api": ["semanticscholar", "pyalex", "requests>=2.31.0"],
    "dev": ["pytest>=7.4.0", "black>=23.7.0", "flake8>=6.0.0", "mypy>=1.0.0"],
    "docs": ["sphinx>=5.0.0", "sphinx-rtd-theme>=1.2.0", "myst-parser>=0.18.0"]
}

# Add "all" extra that includes everything
EXTRAS_REQUIRE["all"] = list(set(sum(EXTRAS_REQUIRE.values(), [])))

setup(
    name="ji-network-s2version",
    version="1.0.0",
    author="Research Team",
    author_email="research@example.com",
    description="A comprehensive framework for academic collaboration network analysis",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/example/ji-network-s2version",
    project_urls={
        "Bug Reports": "https://github.com/example/ji-network-s2version/issues",
        "Source": "https://github.com/example/ji-network-s2version",
        "Documentation": "https://ji-network-s2version.readthedocs.io/",
    },
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Information Analysis",
        "Topic :: Scientific/Engineering :: Social Sciences",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require=EXTRAS_REQUIRE,
    entry_points={
        "console_scripts": [
            "ji-network-retrieve=scripts.data_collection.fetch_s2_from_markdown:main",
            "ji-network-analyze=scripts.model_training.bayesian_analysis:main",
            "ji-network-visualize=scripts.visualization.network_visualization:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["*.json", "*.yaml", "*.yml", "*.txt", "*.md", "*.csv"],
    },
    zip_safe=False,
    keywords=[
        "academic networks", "collaboration analysis", "bayesian inference",
        "semantic scholar", "network analysis", "machine learning",
        "academic research", "graph analysis", "data mining"
    ],
    platforms=["any"],
    test_suite="tests",
    tests_require=["pytest>=7.4.0", "pytest-cov>=4.0.0"],
)

# Post-installation setup
def post_install_setup():
    """Perform post-installation setup tasks."""
    import subprocess
    import sys
    
    print("Performing post-installation setup...")
    
    # Create necessary directories
    from config import setup_directories
    setup_directories()
    print("✓ Created project directories")
    
    # Setup environment file if it doesn't exist
    env_example_path = Path(".env.example")
    env_path = Path(".env")
    
    if env_example_path.exists() and not env_path.exists():
        env_example_path.rename(env_path)
        print("✓ Created .env file from template")
        print("  Please edit .env file to add your API keys and configuration")
    
    # Initialize git hooks if in a git repository
    try:
        import subprocess
        result = subprocess.run(["git", "rev-parse", "--git-dir"], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            # Setup pre-commit hooks
            try:
                subprocess.run(["pre-commit", "install"], check=False)
                print("✓ Installed git pre-commit hooks")
            except (subprocess.CalledProcessError, FileNotFoundError):
                print("  Pre-commit hooks not installed (pre-commit not found)")
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("  Not in a git repository, skipping git hooks setup")
    
    print("\nSetup completed successfully!")
    print("\nNext steps:")
    print("1. Edit .env file with your API keys")
    print("2. Run 'python config.py' to verify configuration")
    print("3. Check the README.md for usage instructions")

if __name__ == "__main__":
    # Check if this is being run after installation
    import sys
    if len(sys.argv) > 1 and sys.argv[1] in ["install", "develop"]:
        post_install_setup()