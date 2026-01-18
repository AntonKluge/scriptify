# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Scriptify is a Python CLI tool for processing educational content (slides/lectures) using LLM-powered generators. It converts lecture slides into various formats like flashcards and Quarkdown documents using RAG (Retrieval-Augmented Generation) with vector stores and multi-language support.

## Architecture

- **Core Models**: `model/` contains Pydantic models for Lecture, Slide, and Block structures
- **Generators**: Abstract base class `Generator` with implementations like `FlashcardGenerator` and `QuarkdownGenerator`
- **LLM Integration**: Uses LangChain with OpenRouter models (default: deepseek/deepseek-r1-0528:free), includes RAG system with ChromaDB vector store
- **Service Layer**: `service/` handles slide loading from JSON (Talk-to-Text format) and slide processing
- **CLI**: Click-based interface with comprehensive options:
  - Core: tag, input, output, format
  - References: references directory path
  - Logging: debug, verbose flags
  - RAG tuning: max-sources (default: 5), source-threshold (default: 0.3)
- **Utils**: Custom ChatOpenRouter client, structured logging system

## Development Commands

This is a poetry project. Most commands only work inside the poetry shell or by prefixing with `poetry run`.

```bash
# Install dependencies
poetry install

# Run the application (test function processes data/in/mdbs/*.json)
poetry run python -m scriptify

# CLI usage with all options
poetry run python -m scriptify --tag "mdbs" --input data/in/mdbs/dbimpl_01_storage.json \
  --output data/quarkdown/mdbs/dbimpl_01_storage.qd \
  --format quarkdown --references references/mdbs --debug \
  --max-sources 5 --source-threshold 0.3

# Code quality and linting
poetry run ruff check                    # Lint with ruff
poetry run ruff format                   # Format with ruff
poetry run black src/                    # Format with black
poetry run isort src/                    # Sort imports
poetry run pyright                       # Type checking

# Testing
poetry run pytest                        # Run all tests with coverage
poetry run pytest tests/                 # Run specific test directory
poetry run pytest --cov-report=html      # Generate HTML coverage report

# Security and quality
poetry run bandit -r src/                # Security analysis
poetry run safety check                  # Check for known vulnerabilities
```

## Key Components

### Generator Pattern

All content generators inherit from `Generator` base class (`generator/generator.py:25`). Generators:

- Process lectures in slide chunks using `pack_slides()`
- Use RAG to retrieve external references with configurable source thresholds
- Generate blocks via LLM prompts with retry logic and enhanced error handling
- Support debug logging with streamlined performance monitoring
- Use truncated 8-character generator IDs for improved organization
- Merge blocks into final output with enhanced block management functionality

### Data Flow

1. Load slides from JSON via `load_from_talk_to_text()` (`service/load_slides.py:15`)
2. Pack slides into processable chunks with configurable sizing
3. Generate RAG queries and retrieve context with source threshold filtering
4. Use LLM to generate content blocks with retry logic and error handling
5. Apply block moving and merging logic for flexible content management
6. Output to file with streamlined performance logging

### Vector Store

ChromaDB integration for RAG functionality in `llm/rag/vector_store.py`. Features:

- Multi-language support with automatic language detection
- Persistent storage in `./.cache/chroma/chroma.sqlite3`
- PDF document processing and chunking
- Similarity search with configurable source thresholds (default: 0.3)
- Configurable maximum source retrieval limits (default: 5)

### RAG Query Generation

Enhanced RAG system in `llm/rag/query_generator.py`:

- Multi-language query generation based on available materials
- Retry logic with exponential backoff
- Cross-lingual retrieval capabilities
- Configurable result filtering and ranking

## Key Dependencies

- **LangChain**: Core LLM integration and document processing
- **ChromaDB**: Vector database for RAG functionality
- **OpenAI Embeddings**: text-embedding-3-large for document embeddings
- **OpenRouter**: LLM API access (ChatOpenRouter wrapper) with DeepSeek models
- **Click**: CLI framework
- **Pydantic**: Data validation and serialization
- **DefusedXML & lxml**: Secure XML processing and enhanced parsing
- **LangDetect**: Language detection for multi-language support

## Environment Variables

- `OPENROUTER_API_KEY`: Required for LLM access
- `OPENAI_API_KEY`: Required for embeddings
- Environment variables are loaded automatically using python-dotenv

## Code Standards

- Use lowercase type hints (e.g., `dict` not `Dict`)
- Use Poetry for dependency management
- Pydantic models for data structures
- Type checking with pyright in strict mode
- 88 character line length
- Black formatting with isort profile
- Streamlined logging with structured output
- Error handling with retries and graceful degradation

## Project Rules

The project includes specific coding guidelines.

### Global Rules

- Use Poetry for dependency management (no requirements.txt files)
- Focus on implementation over example usage files

### Python Coding Standards

- Always add type hints using lowercase types (`dict` instead of `Dict`)

### Python Documentation

- Document function parameters using Sphinx/reST style for public functions
- Use structured parameter documentation: `:param <name>: <description>`
- Include `:return:` and `:rtype:` for return value documentation
- Keep descriptions concise without examples in docstrings
- Ensure all parameters are documented

### Change Verification

Always check after implemting changes if you broke anything by running `poetry run pre-commit run --all-files`.
