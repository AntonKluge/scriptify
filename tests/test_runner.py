"""Test runner script for manual execution and debugging."""

import sys
from pathlib import Path

import pytest

# Add src to Python path for imports
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))


def run_all_tests():
    """Run all tests with verbose output."""
    args = [
        "-v",  # Verbose output
        "--tb=short",  # Short traceback format
        "--strict-markers",  # Strict marker checking
        str(Path(__file__).parent),  # Test directory
    ]

    return pytest.main(args)


def run_specific_tests(pattern: str):
    """Run tests matching a specific pattern."""
    args = [
        "-v",
        "--tb=short",
        "-k",
        pattern,
        str(Path(__file__).parent),
    ]

    return pytest.main(args)


def run_with_coverage():
    """Run tests with coverage reporting."""
    args = [
        "-v",
        "--tb=short",
        "--cov=scriptify",
        "--cov-report=term-missing",
        "--cov-report=html:htmlcov",
        str(Path(__file__).parent),
    ]

    return pytest.main(args)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run tests for Scriptify")
    parser.add_argument("--pattern", "-k", help="Run tests matching this pattern")
    parser.add_argument(
        "--coverage", "-c", action="store_true", help="Run with coverage reporting"
    )

    args = parser.parse_args()

    if args.coverage:
        exit_code = run_with_coverage()
    elif args.pattern:
        exit_code = run_specific_tests(args.pattern)
    else:
        exit_code = run_all_tests()

    sys.exit(exit_code)
