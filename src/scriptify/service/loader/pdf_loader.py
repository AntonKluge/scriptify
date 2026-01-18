"""PDF loader for lecture content using marker library."""

import base64
import re
from pathlib import Path
from typing import Any, Match, cast

import requests
from marker.config.parser import ConfigParser
from marker.converters.pdf import PdfConverter
from marker.models import create_model_dict  # type: ignore
from marker.output import MarkdownOutput
from PIL import Image

from scriptify.model.lecture import Lecture
from scriptify.model.slide import Slide
from scriptify.service.loader.lecture_loader import LectureLoader
from scriptify.utils.logging import get_logger

logger = get_logger(__name__)


class PdfLoader(LectureLoader):
    """Loader for PDF format lectures using marker library."""

    def __init__(
        self, ollama_url: str = "http://192.168.188.57:11434", model: str = "gemma3:12b"
    ):
        """Initialize PDF loader with Ollama configuration.

        :param ollama_url: URL for Ollama API
        :param model: Model to use for image descriptions
        """
        self.ollama_url = ollama_url
        self.model = model

    def can_load(self, path: Path) -> bool:
        """Check if this loader can handle the given path.

        :param path: Path to file or directory
        :return: True if path is a PDF file
        """
        return path.is_file() and path.suffix.lower() == ".pdf"

    def get_supported_extensions(self) -> set[str]:
        """Get the file extensions supported by this loader.

        :return: Set containing .pdf
        """
        return {".pdf"}

    def _describe_image_with_ollama(self, img_path: Path) -> str:
        """Call Ollama to obtain a detailed caption for an image.

        :param img_path: Path to image file
        :return: Generated caption
        """
        try:
            with img_path.open("rb") as fh:
                img_b64 = base64.b64encode(fh.read()).decode().strip()

            payload = {
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Describe this image in detail for a concise Markdown "
                            "caption for people or AI which cannot see the picture. "
                            "Answer only with the caption, no other text or "
                            "explanation. Do not use emojis, just plain text. Be as "
                            "detailed as needed so someone who cannot see it "
                            "completely understands what is on it!"
                        ),
                        "images": [img_b64],
                    }
                ],
                "stream": False,
            }

            response = requests.post(
                f"{self.ollama_url}/api/chat", json=payload, timeout=120
            )
            response.raise_for_status()

            result = response.json()
            return result.get("message", {}).get("content", "").strip()

        except Exception as e:
            logger.warning(
                "Failed to describe image %s with Ollama: %s", img_path.name, e
            )
            return img_path.stem  # Fallback to filename

    def _escape_caption(self, text: str) -> str:
        """Escape caption text for Markdown.

        :param text: Raw caption text
        :return: Escaped caption text
        """
        return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ").strip()

    def _patch_markdown_images(
        self, markdown_content: str, image_captions: dict[str, str], assets_path: str
    ) -> str:
        """Replace image alt text with generated captions.

        :param markdown_content: Original markdown content
        :param image_captions: Dictionary mapping image filenames to captions
        :return: Updated markdown content with captions
        """
        # Match ![alt text](image_filename.ext)
        pattern = re.compile(r"!\[(.*?)\]\(([^/)]+\.(?:png|jpe?g|gif|webp))\)")

        def repl(match: Match[str]) -> str:
            alt, fname = match.groups()
            caption = image_captions.get(fname, alt)
            caption_escaped = self._escape_caption(caption or "")
            return f"![{caption_escaped}]({assets_path}/{fname})"

        return pattern.sub(repl, markdown_content)

    def _convert_pdf_to_markdown(
        self, pdf_path: Path, assets_path: Path
    ) -> tuple[str, dict[str, str]]:
        """Convert PDF to markdown using marker library.

        :param pdf_path: Path to PDF file
        :return: Tuple of (markdown_content, image_captions)
        :raises ImportError: If marker library is not available
        :raises Exception: If conversion fails
        """

        logger.info("Loading marker models...")
        # Create model dictionary for marker

        logger.info("Converting PDF to markdown using marker...")

        config_dict = {
            "output_format": "markdown",
            # "use_llm": True,
            "redo_inline_math": True,
            "strip_existing_ocr": True,
            "format_lines": True,
            "paginate_output": True,
        }
        config = ConfigParser(config_dict)

        # Initialize PDF converter
        converter = PdfConverter(
            artifact_dict=create_model_dict(),  # type: ignore
            config=config.generate_config_dict(),
        )

        # Convert PDF to rendered format
        rendered: MarkdownOutput = cast(MarkdownOutput, converter(str(pdf_path)))

        # Extract text and images from rendered output
        full_text: str = cast(str | None, rendered.markdown) or "# No text found"
        images: dict[str, Image.Image] = (
            cast(dict[str, Image.Image] | None, rendered.images) or {}
        )

        # Generate captions for images
        image_captions: dict[str, str] = {}
        if images:
            logger.info("Generating captions for %d images...", len(images))
            for img_name, img_data in images.items():
                # Save image temporarily
                img_path = assets_path / img_name
                img_data.save(img_path)

                # Generate caption
                caption = self._describe_image_with_ollama(img_path)
                image_captions[img_name] = caption
                logger.debug("Generated caption for %s: %s", img_name, caption[:60])

        # Patch markdown with captions
        enhanced_markdown = self._patch_markdown_images(
            full_text,
            image_captions,
            str(assets_path.relative_to(assets_path.parents[1])),
        )

        return enhanced_markdown, image_captions

    def _split_markdown_by_pages(
        self, markdown_content: str, **kwargs: Any
    ) -> list[Slide]:
        """Split markdown content into slides based on pages or sections.

        :param markdown_content: Full markdown content
        :param kwargs: Additional arguments (char_threshold, etc.)
        :return: List of Slide objects
        """
        char_threshold = kwargs.get("char_threshold", 6000)

        # Split by page breaks or major headings
        page_pattern = re.compile(r"\n\n\{\d+\}---+\n\n")
        pages = page_pattern.split(markdown_content)

        slides: list[Slide] = []
        for i, page_content in enumerate(pages):
            page_content = page_content.strip()
            if not page_content:
                continue

            # If page is too long, split it further
            if len(page_content) > char_threshold:
                sub_slides = self._split_long_content(page_content, i, char_threshold)
                slides.extend(sub_slides)
            else:
                slide = Slide(
                    slide_number=len(slides),
                    from_sec=float(len(slides) * 60),  # 1 min per slide
                    to_sec=float((len(slides) + 1) * 60),
                    slide_path=f"pdf_page_{i}",
                    slide_markdown=page_content,
                    commentary=None,
                    commentary_summary=None,
                )
                slides.append(slide)

        return slides

    def _split_long_content(
        self, content: str, page_num: int, char_threshold: int
    ) -> list[Slide]:
        """Split long content into multiple slides.

        :param content: Content to split
        :param page_num: Original page number
        :param char_threshold: Character threshold per slide
        :return: List of Slide objects
        """
        slides: list[Slide] = []
        paragraphs = content.split("\n\n")
        current_content = ""
        slide_counter = 0

        for paragraph in paragraphs:
            if (
                len(current_content) + len(paragraph) > char_threshold
                and current_content
            ):
                # Create slide with current content
                slide = Slide(
                    slide_number=slide_counter,
                    from_sec=float(slide_counter * 60),
                    to_sec=float((slide_counter + 1) * 60),
                    slide_path=f"pdf_page_{page_num}_part_{slide_counter}",
                    slide_markdown=current_content.strip(),
                    commentary=None,
                    commentary_summary=None,
                )
                slides.append(slide)
                slide_counter += 1
                current_content = paragraph + "\n\n"
            else:
                current_content += paragraph + "\n\n"

        # Add remaining content
        if current_content.strip():
            slide = Slide(
                slide_number=slide_counter,
                from_sec=float(slide_counter * 60),
                to_sec=float((slide_counter + 1) * 60),
                slide_path=f"pdf_page_{page_num}_part_{slide_counter}",
                slide_markdown=current_content.strip(),
                commentary=None,
                commentary_summary=None,
            )
            slides.append(slide)

        return slides

    def load(self, path: Path, output_path: Path | None = None) -> Lecture:
        """Load slides from a PDF file using marker.

        :param path: Path to PDF file
        :return: Lecture object with slides
        :raises FileNotFoundError: If file doesn't exist
        :raises ValueError: If file is invalid
        :raises ImportError: If marker library is not available
        """
        path = Path(path)
        logger.info("Loading PDF lecture from: %s", path)

        if not path.exists():
            raise FileNotFoundError(f"PDF file does not exist: {path}")

        if output_path is None:
            output_path = (
                path.parent / "data" / "output" / path.name.replace(".pdf", "")
            )

        if not self.can_load(path):
            raise ValueError(f"Cannot load file: {path}")

        if not output_path.is_dir():
            output_path = output_path.parent

        assets_path = output_path / ".assets" / path.name.replace(".pdf", "")
        if not assets_path.exists():
            assets_path.mkdir(parents=True, exist_ok=True)

        # Check file size (limit to 100MB)
        file_size = path.stat().st_size
        if file_size > 100 * 1024 * 1024:
            raise ValueError(f"PDF file too large (>100MB): {path}")

        try:
            # Convert PDF to markdown with image descriptions
            markdown_content, _image_captions = self._convert_pdf_to_markdown(
                path, assets_path
            )
            logger.info(
                "Successfully converted PDF to markdown (%d characters)",
                len(markdown_content),
            )

            # Split into slides
            slides = self._split_markdown_by_pages(markdown_content)
            logger.info("Generated %d slides from PDF", len(slides))

            # Create lecture object
            lecture_title = path.stem.replace("_", " ").replace("-", " ").title()
            lecture = Lecture(title=lecture_title, slides=slides)

            logger.info(
                "Successfully created lecture '%s' with %d slides",
                lecture_title,
                len(slides),
            )
            return lecture

        except ImportError:
            raise
        except Exception as e:
            logger.error("Failed to process PDF %s: %s", path, e)
            raise ValueError(f"PDF processing failed: {e}") from e
