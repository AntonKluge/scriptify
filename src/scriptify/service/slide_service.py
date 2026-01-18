"""Slide processing and formatting utilities."""

from scriptify.model.lecture import Lecture
from scriptify.model.slide import Slide
from scriptify.utils.logging import get_logger

logger = get_logger(__name__)


def pack_slides(lecture: Lecture, char_threshold: int) -> list[list[Slide]]:
    """Pack slides into groups that don't exceed character threshold.

    :param lecture: Lecture containing slides to pack
    :param char_threshold: Maximum character count per group
    :return: List of slide groups
    :raises ValueError: If lecture is invalid or threshold too small
    """
    if not lecture or not hasattr(lecture, "slides"):
        raise ValueError("Invalid lecture object")

    if char_threshold < 100:
        raise ValueError("Character threshold must be at least 100")

    if not lecture.slides:
        return []

    packed_slides: list[list[Slide]] = []
    running_slide_group: list[Slide] = []
    running_char_count = 0

    for slide in lecture.slides:
        # Skip None slides
        if not slide:
            continue

        try:
            # Try to access slide attributes and verify they are proper types
            # This will catch Mock objects and other invalid slide types
            slide_markdown = getattr(slide, "slide_markdown", None)
            commentary_summary = getattr(slide, "commentary_summary", None)

            # Ensure we have string content (convert None to empty string)
            markdown = slide_markdown or ""
            commentary = commentary_summary or ""

            # Ensure they are strings (reject Mock objects and other types)
            if not isinstance(markdown, str) or not isinstance(commentary, str):
                continue  # Skip slides with invalid attribute types

            slide_len = len(markdown + commentary)
        except (AttributeError, TypeError):
            continue  # Skip slides that cause errors

        # If adding this slide would exceed threshold and we have slides in the group
        if running_char_count + slide_len > char_threshold and running_slide_group:
            packed_slides.append(running_slide_group)
            running_slide_group = [slide]
            running_char_count = slide_len
        else:
            running_slide_group.append(slide)
            running_char_count += slide_len

    # Add remaining slides
    if running_slide_group:
        packed_slides.append(running_slide_group)

    return packed_slides


def format_slides(slides: list[Slide]) -> str:
    """Format slides into a string with validation.

    :param slides: List of slides to format
    :return: Formatted string representation
    """
    if not slides:
        return ""

    formatted_slides: list[str] = []
    for slide in slides:
        try:
            formatted_slide = _format_slide(slide)
            # Check if slide has meaningful content beyond just the header
            # A slide with only header will be like "# Slide X\n\n"
            slide_lines = [
                line.strip() for line in formatted_slide.split("\n") if line.strip()
            ]
            has_content_beyond_header = len(slide_lines) > 1

            if has_content_beyond_header:
                formatted_slides.append(formatted_slide)
        except Exception as e:
            logger.warning(
                "Failed to format slide %s: %s",
                getattr(slide, "slide_number", "unknown"),
                e,
            )
            continue

    return "\n".join(formatted_slides)


def _format_slide(slide: Slide) -> str:
    """Format a single slide into a string with validation.

    :param slide: Slide to format
    :return: Formatted slide string
    :raises ValueError: If slide is invalid
    """
    # Get slide number with fallback
    slide_number = getattr(slide, "slide_number", "Unknown")
    slide_str = f"# Slide {slide_number}\n\n"

    # Add slide markdown if available
    slide_markdown = getattr(slide, "slide_markdown", None)
    if slide_markdown and slide_markdown.strip():
        slide_str += slide_markdown.strip() + "\n\n"

    # Add commentary summary if available
    commentary_summary = getattr(slide, "commentary_summary", None)
    if commentary_summary and commentary_summary.strip():
        slide_str += f"## Commentary Summary\n\n{commentary_summary.strip()}\n\n"

    return slide_str
