import pytest
import tempfile
import shutil
import os
from pathlib import Path
from unittest.mock import Mock, MagicMock
import json
import pickle
import numpy as np


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    temp_path = tempfile.mkdtemp()
    yield Path(temp_path)
    shutil.rmtree(temp_path, ignore_errors=True)


@pytest.fixture
def temp_file(temp_dir):
    """Create a temporary file within the temp directory."""
    def _create_temp_file(name="test_file.txt", content=""):
        file_path = temp_dir / name
        file_path.write_text(content)
        return file_path
    return _create_temp_file


@pytest.fixture
def mock_config():
    """Provide a mock configuration object."""
    config = MagicMock()
    config.debug = False
    config.verbose = True
    config.max_iterations = 100
    config.learning_rate = 0.001
    config.batch_size = 32
    return config


@pytest.fixture
def sample_data():
    """Generate sample numpy arrays for testing."""
    np.random.seed(42)
    return {
        'X': np.random.randn(100, 10),
        'y': np.random.randint(0, 2, 100),
        'weights': np.random.randn(10, 1),
        'bias': np.random.randn(1)
    }


@pytest.fixture
def mock_model():
    """Create a mock model object."""
    model = Mock()
    model.fit = Mock(return_value=None)
    model.predict = Mock(return_value=np.array([0, 1, 0, 1]))
    model.score = Mock(return_value=0.95)
    model.weights = np.random.randn(10, 1)
    return model


@pytest.fixture
def json_data(temp_dir):
    """Create a temporary JSON file with test data."""
    data = {
        "test": "data",
        "nested": {
            "key": "value",
            "number": 42
        },
        "list": [1, 2, 3]
    }
    json_file = temp_dir / "test_data.json"
    with open(json_file, 'w') as f:
        json.dump(data, f)
    return json_file, data


@pytest.fixture
def pickle_data(temp_dir):
    """Create a temporary pickle file with test data."""
    data = {
        "array": np.random.randn(5, 5),
        "list": [1, 2, 3, 4, 5],
        "dict": {"key": "value"}
    }
    pickle_file = temp_dir / "test_data.pkl"
    with open(pickle_file, 'wb') as f:
        pickle.dump(data, f)
    return pickle_file, data


@pytest.fixture
def mock_file_system(mocker):
    """Mock file system operations."""
    mock_open = mocker.mock_open(read_data="test content")
    mocker.patch("builtins.open", mock_open)
    mock_exists = mocker.patch("os.path.exists", return_value=True)
    mock_makedirs = mocker.patch("os.makedirs")
    return {
        'open': mock_open,
        'exists': mock_exists,
        'makedirs': mock_makedirs
    }


@pytest.fixture
def capture_stdout(monkeypatch):
    """Capture stdout for testing print statements."""
    import io
    import sys
    
    captured_output = io.StringIO()
    monkeypatch.setattr(sys, 'stdout', captured_output)
    return captured_output


@pytest.fixture(autouse=True)
def reset_random_seed():
    """Reset random seeds before each test for reproducibility."""
    np.random.seed(42)
    import random
    random.seed(42)


@pytest.fixture
def mock_matplotlib(mocker):
    """Mock matplotlib for testing plotting functions."""
    mock_plt = mocker.patch('matplotlib.pyplot')
    mock_figure = Mock()
    mock_axes = Mock()
    mock_plt.figure.return_value = mock_figure
    mock_plt.subplots.return_value = (mock_figure, mock_axes)
    return mock_plt


@pytest.fixture
def performance_timer():
    """Timer fixture for performance testing."""
    import time
    
    class Timer:
        def __init__(self):
            self.start_time = None
            self.elapsed = None
        
        def start(self):
            self.start_time = time.perf_counter()
        
        def stop(self):
            if self.start_time is None:
                raise RuntimeError("Timer not started")
            self.elapsed = time.perf_counter() - self.start_time
            return self.elapsed
    
    return Timer()


@pytest.fixture
def cleanup_files():
    """Cleanup files created during tests."""
    files_to_cleanup = []
    
    def register(filepath):
        files_to_cleanup.append(filepath)
    
    yield register
    
    for filepath in files_to_cleanup:
        try:
            if os.path.isfile(filepath):
                os.remove(filepath)
            elif os.path.isdir(filepath):
                shutil.rmtree(filepath)
        except:
            pass