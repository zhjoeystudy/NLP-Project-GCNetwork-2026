# Installation Guide

This guide provides step-by-step instructions for installing and setting up the JI-network-S2Version framework.

## System Requirements

### Minimum Requirements
- **Operating System**: Windows 10/11, macOS 10.14+, or Linux (Ubuntu 18.04+)
- **Python**: Version 3.8 or higher
- **RAM**: 4GB minimum, 8GB recommended
- **Storage**: 2GB free space for installation and data

### Recommended Requirements
- **RAM**: 16GB or higher for large-scale analysis
- **Storage**: 10GB+ for extensive datasets
- **CPU**: Multi-core processor for parallel processing

## Installation Methods

### Method 1: Standard Installation (Recommended)

1. **Clone the Repository**
   ```bash
   git clone https://github.com/example/ECE4440J-Project-GCNetwork-2025.git
   cd ECE4440J-Project-GCNetwork-2025
   ```

2. **Create Virtual Environment**
   ```bash
   # Using venv (built-in)
   python -m venv venv
   
   # Activate virtual environment
   # On Windows:
   venv\Scripts\activate
   
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install Dependencies**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Setup Configuration**
   ```bash
   # Copy environment template
   copy .env.example .env  # Windows
   # or
   cp .env.example .env    # Unix/Linux/macOS
   
   # Edit .env file with your API keys
   ```

### Method 2: Development Installation

For contributors and developers:

1. **Clone and Setup**
   ```bash
   git clone https://github.com/example/ECE4440J-Project-GCNetwork-2025.git
   cd ECE4440J-Project-GCNetwork-2025
   ```

2. **Install in Development Mode**
   ```bash
   pip install -e .[dev]
   ```

3. **Install Additional Development Tools**
   ```bash
   # Install pre-commit hooks
   pre-commit install
   
   # Install development dependencies
   pip install -e .[dev,docs]
   ```

## Environment Configuration

### 1. API Keys Setup

Edit the `.env` file to add your API credentials:

```bash
# Semantic Scholar API (required)
SEMANTIC_SCHOLAR_API_KEY=your_actual_api_key_here

# PyAlex API (optional)
PYALEX_EMAIL=your_email@example.com
```

### 2. Directory Configuration

The framework uses a structured directory system. Verify these directories exist:

```bash
# Run the setup script to create directories
python create_structure.py
```

### 3. Configuration Verification

Test your installation:

```bash
# Test configuration
python -c "from config import get_config; print('Configuration loaded successfully')"

# Test data collection script
cd scripts/data_collection
python test_api.py
```

## Troubleshooting Installation

### Common Issues

#### 1. Python Version Issues
**Problem**: "Python 3.8+ required"
**Solution**:
```bash
# Check Python version
python --version

# If using an older version, install Python 3.8+
# Download from python.org or use package manager
```

#### 2. Permission Errors
**Problem**: "Permission denied" during installation
**Solution**:
```bash
# Use user installation
pip install --user -r requirements.txt

# Or use virtual environment (recommended)
```

#### 3. Network Issues
**Problem**: Connection timeout during package installation
**Solution**:
```bash
# Use different index
pip install -r requirements.txt -i https://pypi.org/simple/

# Increase timeout
pip install --timeout 300 -r requirements.txt
```

#### 4. Dependencies Conflicts
**Problem**: Version conflicts between packages
**Solution**:
```bash
# Create fresh virtual environment
rm -rf venv  # Remove existing environment
python -m venv venv
source venv/bin/activate  # Activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Installation Verification

After installation, verify everything works:

```bash
# Test basic imports
python -c "
import sys
print('Python version:', sys.version)

try:
    import pandas as pd
    import numpy as np
    import networkx as nx
    import torch
    print('✓ Core dependencies imported successfully')
except ImportError as e:
    print('✗ Import error:', e)

try:
    from config import get_config
    config = get_config()
    print('✓ Configuration system working')
except Exception as e:
    print('✗ Configuration error:', e)
"
```

## Optional Components

### GPU Support (Optional)

For users with NVIDIA GPUs who want accelerated processing:

1. **Install CUDA Toolkit** (version compatible with PyTorch)
2. **Install GPU-accelerated PyTorch**:
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
   ```

### Jupyter Notebook Support

To run analysis in Jupyter notebooks:

```bash
pip install jupyter
jupyter notebook
```

## Platform-Specific Notes

### Windows
- Use PowerShell or Command Prompt
- Some packages may require Microsoft Visual C++ Build Tools
- Windows Subsystem for Linux (WSL) is recommended for better compatibility

### macOS
- Install Homebrew if not already installed
- Xcode Command Line Tools may be required:
  ```bash
  xcode-select --install
  ```

### Linux
- Install system dependencies:
  ```bash
  # Ubuntu/Debian
  sudo apt update
  sudo apt install python3-dev python3-pip build-essential
  
  # CentOS/RHEL
  sudo yum install python3-devel gcc
  ```

## Next Steps

After successful installation:

1. **Read the Configuration Guide**: Understand available options
2. **Run Example Analysis**: Test with provided example data
3. **Explore Documentation**: Review user and developer guides
4. **Join Community**: Participate in discussions and get support

## Getting Help

If you encounter issues during installation:

1. **Check Requirements**: Ensure your system meets minimum requirements
2. **Review Logs**: Check error messages for specific guidance
3. **Search Issues**: Look for similar problems in project documentation
4. **Contact Support**: Reach out to the development team

Remember to include your system information and error messages when seeking help.