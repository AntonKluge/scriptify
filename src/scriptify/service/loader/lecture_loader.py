"""Abstract interface for lecture loaders."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Sequence

from scriptify.model.lecture import Lecture
from scriptify.utils.logging import get_logger

logger = get_logger(__name__)


class LectureLoader(ABC):
    """Abstract base class for lecture loaders."""

    @abstractmethod
    def can_load(self, path: Path) -> bool:
        """Check if this loader can handle the given path.

        :param path: Path to file or directory
        :return: True if this loader can handle the path
        """
        pass

    @abstractmethod
    def load(self, path: Path, output_path: Path | None = None) -> Lecture:
        """Load a lecture from the given path.

        :param path: Path to file or directory
        :param kwargs: Additional loader-specific arguments
        :return: Loaded Lecture object
        :raises FileNotFoundError: If path doesn't exist
        :raises ValueError: If content is invalid
        """
        pass

    @abstractmethod
    def get_supported_extensions(self) -> set[str]:
        """Get the file extensions supported by this loader.

        :return: Set of supported file extensions (including dot)
        """
        pass

    @staticmethod
    def load_lecture_from_file(
        file_path: Path,
        loaders: Sequence["LectureLoader"],
        output_path: Path | None = None,
    ) -> Lecture:
        """Auto-detect file type and load lecture data using appropriate loader.

        :param file_path: Path to input file (JSON, Markdown, or PDF)
        :param loaders: List of available loaders to try
        :param kwargs: Additional arguments for specific loaders
        :return: Validated Lecture object
        :raises FileNotFoundError: If file doesn't exist
        :raises ValueError: If file type is unsupported or content is invalid
        """
        file_path = Path(file_path)
        logger.info("Auto-detecting file type for: %s", file_path)

        # Find a loader that can handle this file
        for loader in loaders:
            if loader.can_load(file_path):
                logger.debug(
                    "Using %s for file: %s", loader.__class__.__name__, file_path
                )
                return loader.load(file_path, output_path)

        # No loader found
        supported_formats: set[str] = set()
        for loader in loaders:
            supported_formats.update(loader.get_supported_extensions())

        logger.error("Unsupported file format: %s", file_path.suffix)
        raise ValueError(
            f"Unsupported file format '{file_path.suffix}'. "
            f"Supported formats: {', '.join(sorted(supported_formats))}"
        )
