"""Markdown loader for lecture content."""

import re
from pathlib import Path

from scriptify.model.lecture import Lecture
from scriptify.model.slide import Slide
from scriptify.service.loader.lecture_loader import LectureLoader
from scriptify.utils.logging import get_logger

logger = get_logger(__name__)


class MarkdownSection:
    """Represents a section of markdown content with heading information."""

    def __init__(
        self,
        heading: str,
        content: str,
        level: int,
        start_pos: int = 0,
    ) -> None:
        """Initialize a markdown section.

        :param heading: The heading text (without # markers)
        :param content: The content under this heading
        :param level: Heading level (1-6)
        :param start_pos: Position in original document
        """
        self.heading = heading.strip()
        self.content = content.strip()
        self.level = level
        self.start_pos = start_pos

    def to_slide(self, slide_number: int, char_threshold: int = 6000) -> list[Slide]:
        """Convert this section to one or more Slide objects.

        :param slide_number: Starting slide number
        :param char_threshold: Maximum characters per slide
        :return: List of Slide objects
        """
        # Combine heading and content
        full_content = f"{'#' * self.level} {self.heading}\n\n{self.content}"

        # If content fits in one slide, return single slide
        if len(full_content) <= char_threshold:
            return [
                Slide(
                    slide_number=slide_number,
                    from_sec=float(
                        slide_number * 60
                    ),  # Synthetic timing: 1 min per slide
                    to_sec=float((slide_number + 1) * 60),
                    slide_path=f"markdown_section_{slide_number}",
                    slide_markdown=full_content,
                    commentary=None,
                    commentary_summary=None,
                )
            ]

        # Split large sections into multiple slides
        return self._split_large_section(slide_number, char_threshold)

    def _split_large_section(
        self, start_slide_number: int, char_threshold: int
    ) -> list[Slide]:
        """Split a large section into multiple slides.

        :param start_slide_number: Starting slide number
        :param char_threshold: Maximum characters per slide
        :return: List of Slide objects
        """
        slides: list[Slide] = []
        current_slide_number = start_slide_number

        # Try to split on paragraphs first
        paragraphs = self.content.split("\n\n")
        current_content = f"{'#' * self.level} {self.heading}\n\n"

        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue

            # Check if adding this paragraph exceeds threshold
            if len(current_content) + len(paragraph) + 2 > char_threshold:
                # Create slide with current content if it has substantial content
                if (
                    len(current_content.strip())
                    > len(f"{'#' * self.level} {self.heading}") + 10
                ):
                    slides.append(
                        Slide(
                            slide_number=current_slide_number,
                            from_sec=float(current_slide_number * 60),
                            to_sec=float((current_slide_number + 1) * 60),
                            slide_path=f"markdown_section_{current_slide_number}",
                            slide_markdown=current_content.strip(),
                            commentary=None,
                            commentary_summary=None,
                        )
                    )
                    current_slide_number += 1

                # Start new slide with continued heading
                current_content = (
                    f"{'#' * self.level} {self.heading} (continued)\n\n{paragraph}\n\n"
                )
            else:
                current_content += paragraph + "\n\n"

        # Add final slide if there's remaining content
        if (
            len(current_content.strip())
            > len(f"{'#' * self.level} {self.heading}") + 10
        ):
            slides.append(
                Slide(
                    slide_number=current_slide_number,
                    from_sec=float(current_slide_number * 60),
                    to_sec=float((current_slide_number + 1) * 60),
                    slide_path=f"markdown_section_{current_slide_number}",
                    slide_markdown=current_content.strip(),
                    commentary=None,
                    commentary_summary=None,
                )
            )

        return slides


def _parse_markdown_to_sections(
    content: str, min_section_chars: int = 100
) -> list[MarkdownSection]:
    """Parse markdown content into sections based on headings.

    :param content: Raw markdown content
    :param min_section_chars: Minimum characters for a valid section
    :return: List of MarkdownSection objects
    :raises ValueError: If content is empty or invalid
    """
    if not content or not content.strip():
        raise ValueError("Markdown content cannot be empty")

    sections: list[MarkdownSection] = []

    # Split content by headings using regex
    heading_pattern = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)

    # Find all headings with their positions
    headings: list[tuple[int, str, int]] = []
    for match in heading_pattern.finditer(content):
        level: int = len(match.group(1))
        title: str = match.group(2).strip()
        start_pos: int = match.start()
        headings.append((level, title, start_pos))

    # If no headings found, treat entire content as one section
    if not headings:
        logger.info("No headings found, treating entire content as single section")
        sections.append(MarkdownSection("Document", content, 1, 0))
        return sections

    # Extract sections between headings
    for i, heading in enumerate(headings):
        level, title, start_pos = heading
        # Find content between this heading and the next
        if i + 1 < len(headings):
            next_start: int = headings[i + 1][2]
            section_content = content[start_pos:next_start]
        else:
            section_content = content[start_pos:]

        # Remove the heading line from content
        lines = section_content.split("\n")
        if lines and lines[0].strip().startswith("#"):
            section_content = "\n".join(lines[1:])

        # Only add sections with sufficient content
        if len(section_content.strip()) >= min_section_chars:
            sections.append(MarkdownSection(title, section_content, level, start_pos))
        else:
            logger.debug(
                "Skipping short section '%s' with %d characters",
                title,
                len(section_content.strip()),
            )

    if not sections:
        raise ValueError("No valid sections found in markdown content")

    logger.info("Parsed %d sections from markdown content", len(sections))
    return sections


def _load_markdown_file(file_path: Path) -> str:
    """Load and validate markdown file content.

    :param file_path: Path to markdown file
    :return: File content as string
    :raises FileNotFoundError: If file doesn't exist
    :raises ValueError: If file is invalid or too large
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Markdown file does not exist: {file_path}")

    if file_path.is_dir():
        raise ValueError(f"Path is a directory, not a file: {file_path}")

    # Validate file extension
    valid_extensions = {".md", ".markdown", ".mdown", ".mkd", ".mkdn"}
    if file_path.suffix.lower() not in valid_extensions:
        logger.warning(
            "File extension '%s' not typical for markdown, proceeding anyway",
            file_path.suffix,
        )

    # Check file size (100MB limit)
    file_size = file_path.stat().st_size
    if file_size == 0:
        raise ValueError(f"Markdown file is empty: {file_path}")

    if file_size > 100 * 1024 * 1024:  # 100MB limit
        raise ValueError(f"Markdown file too large (>100MB): {file_path}")

    logger.debug("Loading markdown file: %s (%d bytes)", file_path, file_size)

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        if not content.strip():
            raise ValueError(f"Markdown file contains no content: {file_path}")

        logger.info(
            "Successfully loaded markdown file with %d characters", len(content)
        )
        return content

    except UnicodeDecodeError as e:
        raise ValueError(f"File encoding error in {file_path}: {e}") from e
    except PermissionError as e:
        raise FileNotFoundError(f"Permission denied reading {file_path}: {e}") from e


def _markdown_to_slides(
    content: str,
    char_threshold: int = 6000,
    min_section_chars: int = 100,
) -> list[Slide]:
    """Convert markdown content to a list of Slide objects.

    :param content: Raw markdown content
    :param char_threshold: Maximum characters per slide
    :param min_section_chars: Minimum characters for a valid section
    :return: List of Slide objects
    :raises ValueError: If content processing fails
    """
    try:
        # Parse markdown into sections
        sections = _parse_markdown_to_sections(content, min_section_chars)

        # Convert sections to slides
        slides: list[Slide] = []
        current_slide_number = 0

        for section in sections:
            section_slides = section.to_slide(current_slide_number, char_threshold)
            slides.extend(section_slides)
            current_slide_number += len(section_slides)

        if not slides:
            raise ValueError("No slides generated from markdown content")

        logger.info("Generated %d slides from %d sections", len(slides), len(sections))
        return slides

    except Exception as e:
        logger.error("Failed to convert markdown to slides: %s", e)
        raise ValueError(f"Markdown processing failed: {e}") from e


class MarkdownLoader(LectureLoader):
    """Loader for Markdown format lectures."""

    def can_load(self, path: Path) -> bool:
        """Check if this loader can handle the given path.

        :param path: Path to file or directory
        :return: True if path is a Markdown file
        """
        if not path.is_file():
            return False
        return path.suffix.lower() in self.get_supported_extensions()

    def get_supported_extensions(self) -> set[str]:
        """Get the file extensions supported by this loader.

        :return: Set of supported Markdown file extensions
        """
        return {".md", ".markdown", ".mdown", ".mkd", ".mkdn"}

    def load(self, path: Path, output_path: Path | None = None) -> Lecture:
        """Load slides from a Markdown file.

        :param path: Path to Markdown file containing content
        :return: Validated Lecture object with slides from markdown sections
        :raises FileNotFoundError: If file doesn't exist or isn't accessible
        :raises ValueError: If file content is invalid or processing fails
        """
        # Input validation - ensure we have a Path object
        path = Path(path)
        logger.info("Loading lecture data from markdown file: %s", path)

        if not self.can_load(path):
            raise ValueError(f"Cannot load file: {path}")

        try:
            # Load and validate markdown content
            content = _load_markdown_file(path)
            logger.debug("Markdown content loaded successfully")

            # Convert markdown to slides
            slides = _markdown_to_slides(
                content, char_threshold=6000, min_section_chars=100
            )
            logger.info("Generated %d slides from markdown content", len(slides))

            # Create lecture object
            lecture_title = path.stem.replace("_", " ").replace("-", " ").title()
            lecture = Lecture(title=lecture_title, slides=slides)

            logger.info(
                "Successfully created lecture '%s' with %d slides",
                lecture_title,
                len(slides),
            )
            return lecture

        except (FileNotFoundError, ValueError) as e:
            # Re-raise these as they have appropriate error messages
            logger.error("Failed to load markdown file %s: %s", path, e)
            raise
        except Exception as e:
            logger.error("Unexpected error loading markdown file %s: %s", path, e)
            raise ValueError(f"Failed to process markdown file: {e}") from e
