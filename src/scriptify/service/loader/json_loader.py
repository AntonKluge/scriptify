"""JSON loader for Talk-to-Text format lectures."""

import json
from pathlib import Path
from typing import Any

from scriptify.model.lecture import Lecture
from scriptify.service.loader.lecture_loader import LectureLoader
from scriptify.utils.logging import get_logger

logger = get_logger(__name__)


class JsonLoader(LectureLoader):
    """Loader for JSON format lectures (Talk-to-Text format)."""

    def can_load(self, path: Path) -> bool:
        """Check if this loader can handle the given path.

        :param path: Path to file or directory
        :return: True if path is a JSON file
        """
        return path.is_file() and path.suffix.lower() == ".json"

    def get_supported_extensions(self) -> set[str]:
        """Get the file extensions supported by this loader.

        :return: Set containing .json
        """
        return {".json"}

    def load(self, path: Path, output_path: Path | None = None) -> Lecture:
        """Load slides from a Talk to Text JSON output file.

        :param path: Path to JSON file containing lecture data
        :return: Validated Lecture object
        :raises FileNotFoundError: If file doesn't exist or isn't a JSON file
        :raises ValueError: If file content is invalid
        :raises json.JSONDecodeError: If JSON is malformed
        """
        # Input validation - ensure we have a Path object
        path = Path(path)
        logger.info("Loading lecture data from: %s", path)

        if not path.exists():
            logger.error("File does not exist: %s", path)
            raise FileNotFoundError(f"File does not exist: {path}")

        if path.is_dir():
            logger.error("Path is a directory, not a file: %s", path)
            raise FileNotFoundError(f"Path is a directory, not a file: {path}")

        if not self.can_load(path):
            logger.error("File must be a JSON file, got: %s", path.suffix)
            raise FileNotFoundError(f"File must be a JSON file, got: {path.suffix}")

        # Check file size
        file_size = path.stat().st_size
        if file_size == 0:
            logger.error("File is empty: %s", path)
            raise ValueError(f"File is empty: {path}")

        if file_size > 100 * 1024 * 1024:  # 100MB limit
            logger.error("File too large (>100MB): %s", path)
            raise ValueError(f"File too large (>100MB): {path}")

        logger.debug("File validation passed, size: %d bytes", file_size)

        try:
            with open(path, "r", encoding="utf-8") as f:
                data: dict[str, Any] = json.load(f)

            if not data:
                logger.error("JSON file contains empty data: %s", path)
                raise ValueError("JSON file contains empty data")

            logger.debug("JSON data loaded successfully")

            # Validate and create Lecture object
            try:
                lecture = Lecture.model_validate(data)
                if not lecture.slides:
                    logger.error("Lecture contains no slides: %s", path)
                    raise ValueError("Lecture contains no slides")
                logger.info(
                    "Successfully loaded lecture with %d slides", len(lecture.slides)
                )
                return lecture
            except Exception as e:
                logger.error("Invalid lecture data structure in %s: %s", path, e)
                raise ValueError(f"Invalid lecture data structure: {e}") from e

        except json.JSONDecodeError as e:
            logger.error("Invalid JSON format in %s: %s", path, e.msg)
            raise json.JSONDecodeError(
                f"Invalid JSON format in {path}: {e.msg}", e.doc, e.pos
            ) from e
        except UnicodeDecodeError as e:
            logger.error("File encoding error in %s: %s", path, e)
            raise ValueError(f"File encoding error in {path}: {e}") from e
        except PermissionError as e:
            logger.error("Permission denied reading %s: %s", path, e)
            raise FileNotFoundError(f"Permission denied reading {path}: {e}") from e
