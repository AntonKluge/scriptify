# Scriptify Test Suite

This directory contains the comprehensive test suite for the Scriptify project, organized to mirror the source code structure.

## Test Structure

```
tests/
├── conftest.py              # Shared fixtures and pytest configuration
├── utils/                   # Test utilities and helpers
│   ├── test_helpers.py      # Common test helper functions
│   └── test_logging.py      # Tests for logging utilities
├── model/                   # Tests for data models
│   └── test_block.py        # Tests for Block model and XML parsing
├── llm/                     # Tests for LLM components
│   └── rag/                 # Tests for RAG functionality
│       ├── test_vector_store.py    # Tests for VectorStore class
│       └── test_query_generator.py # Tests for RAGQueryGenerator class
├── generator/               # Tests for content generators
│   └── test_generator.py    # Tests for main Generator class
├── service/                 # Tests for service layer
│   └── test_slide_service.py # Tests for slide processing services
└── test_runner.py           # Manual test runner script
```

## Running Tests

### All Tests
```bash
# Run all tests with coverage
python -m pytest

# Run with verbose output
python -m pytest -v

# Run specific test file
python -m pytest tests/model/test_block.py
```

### Test Categories
```bash
# Run only unit tests
python -m pytest -m unit

# Run only integration tests
python -m pytest -m integration

# Skip slow tests
python -m pytest -m "not slow"
```

### Coverage
```bash
# Generate HTML coverage report
python -m pytest --cov-report=html

# Check coverage threshold
python -m pytest --cov-fail-under=90
```

### Using Test Runner
```bash
# Run all tests
python tests/test_runner.py

# Run with pattern
python tests/test_runner.py -k "test_block"

# Run with coverage
python tests/test_runner.py --coverage
```

## Test Features

### Fixtures
- **temp_dir**: Temporary directory for file operations
- **mock_embeddings**: Mock embedding model
- **mock_chat_model**: Mock language model
- **sample_documents**: Sample LangChain documents
- **sample_slides**: Sample slide objects
- **mock_vectorstore**: Mock vector store

### Test Utilities
- **create_mock_document()**: Create mock documents with metadata
- **create_test_directory_structure()**: Set up test file structure
- **MockChatModel**: Reusable mock chat model class
- **MockEmbeddings**: Reusable mock embeddings class

### Retry Testing
Tests verify that retry decorators are properly applied to functions:
- Vector store operations (document loading, querying, batch operations)
- Query generation
- XML parsing with LLM repair

### Error Handling
Tests cover various error scenarios:
- Network failures and timeouts
- Invalid input data
- File system errors
- LLM service failures
- XML parsing errors

## Writing New Tests

### Test Organization
1. Mirror the source code structure in tests/
2. Use descriptive test class names (TestClassName)
3. Group related tests in classes
4. Use clear, descriptive test method names

### Test Patterns
```python
class TestMyFeature:
    """Tests for MyFeature functionality."""

    @pytest.fixture
    def feature_instance(self):
        """Create a MyFeature instance for testing."""
        return MyFeature()

    def test_basic_functionality(self, feature_instance):
        """Test basic feature operation."""
        result = feature_instance.do_something()
        assert result is not None

    def test_error_handling(self, feature_instance):
        """Test error handling."""
        with pytest.raises(ValueError):
            feature_instance.do_something_invalid()
```

### Mocking Guidelines
- Mock external dependencies (LLM APIs, file system, databases)
- Use fixtures for commonly mocked objects
- Verify that mocks are called with expected parameters
- Test both success and failure scenarios

### Testing Retry Logic
```python
def test_retry_behavior(self, mock_object):
    """Test that retry decorator works correctly."""
    # Verify the function has retry decorator
    assert hasattr(function_with_retry, '__wrapped__')

    # Test temporary failures are retried
    mock_object.side_effect = [Exception("Temp fail"), "Success"]
    result = function_with_retry()
    assert result == "Success"
```

## Coverage Goals

- **Minimum Coverage**: 80%
- **Target Coverage**: 90%+
- **Critical Components**: 95%+ (retry logic, error handling, data validation)

## Test Data

Test data is primarily generated using fixtures and mock objects. For tests requiring file fixtures:
- Keep test files small and focused
- Use temporary directories for file operations
- Clean up test artifacts automatically

## Continuous Integration

Tests are designed to run in CI/CD environments:
- No external network dependencies (mocked)
- Deterministic behavior
- Fast execution (under 30 seconds total)
- Clear failure reporting
