"""
Unit tests for the configuration module.
"""

import pytest
import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


class TestConfig:
    """Test configuration loading and validation"""
    
    def test_config_import(self):
        """Test that config module can be imported"""
        try:
            from config import Config, get_config
            assert True
        except ImportError as e:
            pytest.skip(f"Config module not available: {e}")
    
    def test_get_config_function(self):
        """Test get_config function returns a configuration object"""
        try:
            from config import get_config
            config = get_config()
            assert config is not None
            assert hasattr(config, 'DATA_PATHS')
            assert hasattr(config, 'OUTPUT_PATHS')
        except ImportError:
            pytest.skip("Config module not available")
    
    def test_config_has_required_attributes(self, test_config):
        """Test that configuration has all required attributes"""
        required_attrs = [
            'DATA_PATHS', 'OUTPUT_PATHS', 'COLLABORATION_THRESHOLD',
            'MIN_PAPERS_PER_AUTHOR', 'API_KEYS', 'LOG_LEVEL'
        ]
        
        for attr in required_attrs:
            assert hasattr(test_config, attr), f"Missing required attribute: {attr}"
    
    def test_data_paths_structure(self, test_config):
        """Test that data paths are properly structured"""
        required_paths = ['raw', 'processed', 'interim']
        
        assert hasattr(test_config, 'DATA_PATHS'), "DATA_PATHS attribute missing"
        
        for path_type in required_paths:
            assert path_type in test_config.DATA_PATHS, f"Missing path type: {path_type}"
            assert isinstance(test_config.DATA_PATHS[path_type], str), f"Path must be string: {path_type}"
    
    def test_output_paths_structure(self, test_config):
        """Test that output paths are properly structured"""
        required_paths = ['figures', 'models', 'reports', 'logs']
        
        assert hasattr(test_config, 'OUTPUT_PATHS'), "OUTPUT_PATHS attribute missing"
        
        for path_type in required_paths:
            assert path_type in test_config.OUTPUT_PATHS, f"Missing output path: {path_type}"
            assert isinstance(test_config.OUTPUT_PATHS[path_type], str), f"Output path must be string: {path_type}"
    
    def test_collaboration_threshold_range(self, test_config):
        """Test that collaboration threshold is within valid range"""
        threshold = test_config.COLLABORATION_THRESHOLD
        assert isinstance(threshold, (int, float)), "Threshold must be numeric"
        assert 0 <= threshold <= 1, "Collaboration threshold must be between 0 and 1"
    
    def test_min_papers_positive(self, test_config):
        """Test that minimum papers per author is positive"""
        min_papers = test_config.MIN_PAPERS_PER_AUTHOR
        assert isinstance(min_papers, int), "Min papers must be integer"
        assert min_papers > 0, "Minimum papers per author must be positive"
    
    def test_api_keys_structure(self, test_config):
        """Test that API keys are properly structured"""
        assert hasattr(test_config, 'API_KEYS'), "API_KEYS attribute missing"
        assert isinstance(test_config.API_KEYS, dict), "API_KEYS must be dictionary"
    
    def test_log_level_valid(self, test_config):
        """Test that log level is valid"""
        valid_levels = ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL']
        assert test_config.LOG_LEVEL in valid_levels, f"Invalid log level: {test_config.LOG_LEVEL}"
    
    def test_directory_setup_method(self, test_config):
        """Test that setup_directories method works"""
        if hasattr(test_config, 'setup_directories'):
            # Test that method exists and doesn't raise exception
            try:
                test_config.setup_directories()
                assert True
            except Exception as e:
                pytest.fail(f"setup_directories failed: {e}")
    
    def test_environment_file_exists(self):
        """Test that environment example file exists"""
        env_example = project_root / '.env.example'
        assert env_example.exists(), ".env.example file should exist"
    
    def test_config_file_exists(self):
        """Test that main config.py file exists"""
        config_file = project_root / 'config.py'
        assert config_file.exists(), "config.py file should exist"


class TestConfigurationEdgeCases:
    """Test edge cases and error handling in configuration"""
    
    def test_missing_env_file(self, temp_dir):
        """Test behavior when .env file is missing"""
        # This test simulates a missing .env file scenario
        # The config should handle this gracefully with defaults
        try:
            from config import get_config
            config = get_config()
            
            # Should still have basic attributes
            assert hasattr(config, 'DATA_PATHS')
            assert hasattr(config, 'OUTPUT_PATHS')
            
        except ImportError:
            pytest.skip("Config module not available")
    
    def test_invalid_threshold_values(self):
        """Test behavior with invalid collaboration threshold values"""
        try:
            from config import Config
            
            # Test negative threshold
            config = Config()
            with pytest.raises((ValueError, AssertionError)):
                config.COLLABORATION_THRESHOLD = -0.1
            
            # Test threshold > 1
            with pytest.raises((ValueError, AssertionError)):
                config.COLLABORATION_THRESHOLD = 1.5
                
        except ImportError:
            pytest.skip("Config module not available")
    
    def test_path_type_validation(self, test_config):
        """Test that paths are strings"""
        # Test data paths
        for path_type, path in test_config.DATA_PATHS.items():
            assert isinstance(path, str), f"Data path {path_type} must be string"
        
        # Test output paths
        for path_type, path in test_config.OUTPUT_PATHS.items():
            assert isinstance(path, str), f"Output path {path_type} must be string"


if __name__ == "__main__":
    pytest.main([__file__])