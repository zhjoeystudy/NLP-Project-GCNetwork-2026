"""
Pytest configuration and fixtures for JI-network-S2Version testing.

This file contains shared test fixtures and configuration for the entire test suite.
"""

import pytest
import os
import sys
import tempfile
import json
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

try:
    from config import get_config
except ImportError:
    # Fallback if config is not available during testing
    def get_config():
        class MockConfig:
            def __init__(self):
                self.RAW_DATA_PATH = "./tests/fixtures/data/raw"
                self.PROCESSED_DATA_PATH = "./tests/fixtures/data/processed"
                self.DATA_PATHS = {
                    'raw': './tests/fixtures/data/raw',
                    'processed': './tests/fixtures/data/processed',
                    'interim': './tests/fixtures/data/interim'
                }
                self.OUTPUT_PATHS = {
                    'figures': './tests/fixtures/outputs/figures',
                    'models': './tests/fixtures/outputs/models',
                    'reports': './tests/fixtures/outputs/reports'
                }
                self.COLLABORATION_THRESHOLD = 0.1
                self.MIN_PAPERS_PER_AUTHOR = 2
                self.API_KEYS = {'semantic_scholar': 'test_key'}
        return MockConfig()


@pytest.fixture(scope="session")
def test_config():
    """Provide test configuration for all tests"""
    return get_config()


@pytest.fixture
def temp_dir():
    """Provide a temporary directory for test files"""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def sample_network_data():
    """Provide sample network data for testing"""
    return {
        'nodes': [
            {'id': 'author1', 'name': 'Alice Smith', 'papers': 10, 'citations': 100},
            {'id': 'author2', 'name': 'Bob Johnson', 'papers': 8, 'citations': 80},
            {'id': 'author3', 'name': 'Carol Brown', 'papers': 12, 'citations': 120}
        ],
        'edges': [
            {'source': 'author1', 'target': 'author2', 'weight': 0.8},
            {'source': 'author2', 'target': 'author3', 'weight': 0.6},
            {'source': 'author1', 'target': 'author3', 'weight': 0.4}
        ]
    }


@pytest.fixture
def sample_author_data():
    """Provide sample author data for testing"""
    return {
        'name': 'Test Author',
        'author_id': '1234567',
        'affiliations': ['Test University'],
        'papers': [
            {
                'title': 'Test Paper 1',
                'year': 2020,
                'citationCount': 50,
                'authors': ['Test Author', 'Co-author 1']
            },
            {
                'title': 'Test Paper 2', 
                'year': 2021,
                'citationCount': 30,
                'authors': ['Test Author', 'Co-author 2']
            }
        ]
    }


@pytest.fixture
def mock_api_response():
    """Provide mock API response data"""
    return {
        'name': 'Mock Author',
        'authorId': '9999999',
        'affiliations': ['Mock University'],
        'papers': [
            {
                'paperId': 'paper1',
                'title': 'Mock Paper 1',
                'year': 2022,
                'citationCount': 25,
                'authors': ['Mock Author', 'Mock Co-author']
            }
        ]
    }


@pytest.fixture
def test_data_dir():
    """Provide path to test data directory"""
    return Path(__file__).parent / 'fixtures' / 'data'


@pytest.fixture
def output_dir():
    """Provide path to test output directory"""
    output_path = Path(__file__).parent / 'fixtures' / 'outputs'
    output_path.mkdir(parents=True, exist_ok=True)
    return output_path


# Pytest markers for test categorization
def pytest_configure(config):
    """Configure custom pytest markers"""
    config.addinivalue_line("markers", "unit: Unit tests")
    config.addinivalue_line("markers", "integration: Integration tests") 
    config.addinivalue_line("markers", "slow: Slow running tests")
    config.addinivalue_line("markers", "api: Tests requiring API access")
    config.addinivalue_line("markers", "network: Network analysis tests")
    config.addinivalue_line("markers", "visualization: Visualization tests")


# Custom assertions
def assert_network_valid(network):
    """Custom assertion for network validation"""
    assert hasattr(network, 'nodes'), "Network must have nodes"
    assert hasattr(network, 'edges'), "Network must have edges"
    assert len(network.nodes) > 0, "Network must have at least one node"
    assert all('id' in node for node in network.nodes), "All nodes must have 'id' attribute"


def assert_config_valid(config):
    """Custom assertion for configuration validation"""
    assert hasattr(config, 'DATA_PATHS'), "Config must have DATA_PATHS"
    assert hasattr(config, 'OUTPUT_PATHS'), "Config must have OUTPUT_PATHS"
    assert hasattr(config, 'COLLABORATION_THRESHOLD'), "Config must have COLLABORATION_THRESHOLD"
    assert 0 <= config.COLLABORATION_THRESHOLD <= 1, "COLLABORATION_THRESHOLD must be between 0 and 1"


# Test utilities
def create_test_network(nodes_data, edges_data):
    """Helper function to create test networks"""
    import networkx as nx
    
    G = nx.Graph()
    
    # Add nodes
    for node in nodes_data:
        G.add_node(node['id'], **node)
    
    # Add edges
    for edge in edges_data:
        G.add_edge(edge['source'], edge['target'], weight=edge['weight'])
    
    return G


def load_test_json(filepath):
    """Helper function to load test JSON data"""
    with open(filepath, 'r') as f:
        return json.load(f)


def save_test_json(data, filepath):
    """Helper function to save test JSON data"""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)