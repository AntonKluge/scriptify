"""Tests for logging utilities."""

import logging
from unittest.mock import Mock, patch

from scriptify.utils.logging import get_logger


class TestGetLogger:
    """Tests for get_logger function."""

    def test_get_logger_basic(self):
        """Test basic logger creation."""
        logger = get_logger("test_module")

        assert isinstance(logger, logging.Logger)
        assert logger.name == "scriptify.test_module"

    def test_get_logger_with_file_name(self):
        """Test logger creation with __name__ pattern."""
        logger = get_logger("scriptify.model.block")

        assert isinstance(logger, logging.Logger)
        assert logger.name == "scriptify.scriptify.model.block"

    def test_get_logger_returns_same_instance(self):
        """Test that get_logger returns the same instance for same name."""
        logger1 = get_logger("test_same")
        logger2 = get_logger("test_same")

        assert logger1 is logger2

    def test_get_logger_different_names(self):
        """Test that different names return different loggers."""
        logger1 = get_logger("test_different_1")
        logger2 = get_logger("test_different_2")

        assert logger1 is not logger2
        assert logger1.name != logger2.name

    def test_logger_has_correct_level(self):
        """Test that logger has appropriate level set."""
        logger = get_logger("test_level")

        # Logger inherits from root logger, which defaults to WARNING
        # Should be able to log at WARNING level or higher
        assert logger.isEnabledFor(logging.WARNING)

    def test_logger_with_empty_name(self):
        """Test logger creation with empty name."""
        logger = get_logger("")

        assert isinstance(logger, logging.Logger)
        assert logger.name == "scriptify."

    def test_logger_inheritance(self):
        """Test logger hierarchy."""
        parent_logger = get_logger("parent")
        child_logger = get_logger("parent.child")

        assert (
            child_logger.parent
            and child_logger.parent.name == "parent"
            or child_logger.parent is parent_logger
        )

    @patch("scriptify.utils.logging.logging.getLogger")
    def test_get_logger_calls_standard_getlogger(self, mock_getlogger):
        """Test that get_logger calls standard logging.getLogger."""
        mock_logger = Mock()
        mock_getlogger.return_value = mock_logger

        result = get_logger("test_mock")

        mock_getlogger.assert_called_once_with("scriptify.test_mock")
        assert result == mock_logger
