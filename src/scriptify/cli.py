"""CLI module for scriptify."""

import os
from pathlib import Path

import click
import dotenv
from langchain_community.cache import SQLiteCache
from langchain_core.globals import set_llm_cache

from scriptify.core.llm.providers import (
    SUPPORTED_PROVIDERS,
    EmbeddingConfig,
    ProviderConfig,
    create_chat_model,
    create_embeddings,
)
from scriptify.core.llm.rag.vector_store import VectorStore
from scriptify.service.generator import GENERATORS
from scriptify.service.loader import (
    JsonLoader,
    LectureLoader,
    MarkdownLoader,
    PdfLoader,
)
from scriptify.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)


@click.command()
@click.option(
    "--tag",
    "-t",
    required=True,
    type=str,
    help="Tag to associate with the processed content",
)
@click.option(
    "--input",
    "-i",
    "input_path",
    required=True,
    type=click.Path(exists=True, readable=True, path_type=Path),
    help="Path to the input file to process",
)
@click.option(
    "--format",
    "-f",
    "format_type",
    required=True,
    type=click.Choice(list(GENERATORS.keys()), case_sensitive=False),
    help="Output format: quarkdown or flashcards",
)
@click.option(
    "--output",
    "-o",
    "output_path",
    required=True,
    type=click.Path(writable=True, path_type=Path),
    help="Path to the output file to write",
)
@click.option(
    "--references",
    "-r",
    "references",
    required=False,
    type=click.Path(
        exists=True, readable=True, path_type=Path, dir_okay=True, file_okay=False
    ),
    help="Path to the references directory to use",
)
@click.option(
    "--debug",
    "-d",
    is_flag=True,
    help="Enable debug logging",
)
@click.option(
    "--verbose",
    "-v",
    is_flag=True,
    help="Enable verbose output (same as debug)",
)
@click.option(
    "--max-sources",
    "-s",
    "max_sources",
    type=click.IntRange(min=1),
    default=5,
    help="Maximum number of sources to retrieve from references (default: 5)",
)
@click.option(
    "--source-threshold",
    "-st",
    "source_threshold",
    type=click.FloatRange(min=0.0, max=1.0),
    default=0.3,
    help="Threshold for source retrieval (default: 0.3, range: 0.0-1.0)",
)
@click.option(
    "--provider",
    "-p",
    "provider",
    type=click.Choice(SUPPORTED_PROVIDERS, case_sensitive=False),
    default="ollama",
    help="LLM provider: openai, ollama (default: ollama)",
)
@click.option(
    "--api-base",
    "api_base",
    type=str,
    default=None,
    help="Custom API base URL (uses provider default if not set)",
)
@click.option(
    "--model",
    "-m",
    "model",
    type=str,
    default=None,
    help="Model name (uses provider default if not set)",
)
@click.option(
    "--embedding-model",
    "embedding_model",
    type=str,
    default=None,
    help="Embedding model name (uses provider default if not set)",
)
@click.option(
    "--embedding-provider",
    "embedding_provider",
    type=click.Choice(SUPPORTED_PROVIDERS, case_sensitive=False),
    default=None,
    help="Provider for embeddings: openai, ollama (defaults to --provider)",
)
@click.option(
    "--embedding-api-base",
    "embedding_api_base",
    type=str,
    default=None,
    help="Custom API base URL for embeddings",
)
def main(
    tag: str,
    input_path: Path,
    format_type: str,
    output_path: Path,
    references: Path,
    debug: bool,
    verbose: bool,
    max_sources: int,
    source_threshold: float,
    provider: str,
    api_base: str | None,
    model: str | None,
    embedding_model: str | None,
    embedding_provider: str | None,
    embedding_api_base: str | None,
) -> None:
    """Scriptify CLI - Process files with tags and format conversion.

    Takes an input file, associates it with a tag, and processes it
    according to the specified format (notes or script).

    :param tag: Tag to associate with the processed content
    :param input_path: Path to the input file to process
    :param format_type: Output format (notes or script)
    :param output_path: Path to the output file to write
    :param references: Path to the references directory
    :param debug: Enable debug logging
    :param verbose: Enable verbose output (same as debug)
    :param max_sources: Maximum number of sources to retrieve from references
    :param source_threshold: Threshold for source retrieval
    :param provider: LLM provider (openai, ollama)
    :param api_base: Custom API base URL
    :param model: Model name
    :param embedding_model: Embedding model name
    :param embedding_provider: Provider for embeddings
    :param embedding_api_base: Custom API base URL for embeddings
    :raises click.Abort: If processing fails

    Examples:
        scriptify --tag "meeting-notes" --input notes.txt --format notes
        scriptify -t "automation" -i script.py -f script --debug
        scriptify -t "test" -i input.json -f quarkdown -o out.qd --provider openai
    """
    # Load environment variables
    dotenv.load_dotenv()

    # Setup LLM cache
    cache_dir = os.path.expanduser("~/.cache/scriptify/llm")
    os.makedirs(cache_dir, exist_ok=True)
    set_llm_cache(SQLiteCache(os.path.join(cache_dir, "cache.sqlite")))

    # Initialize models using provider configuration
    provider_config = ProviderConfig(
        provider=provider,
        model=model,
        api_base=api_base,
    )
    embedding_config = EmbeddingConfig(
        provider=embedding_provider,
        model=embedding_model,
        api_base=embedding_api_base,
    )

    try:
        chat_model = create_chat_model(provider_config)
        embeddings = create_embeddings(
            embedding_config, fallback_provider=provider, fallback_api_base=api_base
        )
    except ValueError as e:
        logger.error("Failed to initialize models: %s", e)
        click.echo(f"Error: {e}", err=True)
        raise click.Abort()

    # Determine log level based on flags
    log_level = "DEBUG" if debug or verbose else "INFO"

    # Setup logging
    setup_logging(level=log_level)
    logger.info(
        "Starting scriptify CLI with tag=%s, input=%s, format=%s, debug=%s",
        tag,
        input_path,
        format_type,
        debug or verbose,
    )
    if debug or verbose:
        logger.debug("Debug logging enabled")

    # Validate inputs
    if not tag or not tag.strip():
        logger.error("Tag cannot be empty")
        click.echo("Error: Tag cannot be empty", err=True)
        raise click.Abort()

    tag = tag.strip()

    # Validate output directory exists
    output_dir = output_path.parent
    if not output_dir.exists():
        logger.error("Output directory does not exist: %s", output_dir)
        click.echo(f"Error: Output directory does not exist: {output_dir}", err=True)
        raise click.Abort()

    # Initialize references
    vector_store = None
    if references:
        vector_store = VectorStore(tag=tag, embeddings=embeddings)
        vector_store.add_material(references)

    # Convert string format back to enum with error handling
    try:
        selected_format = GENERATORS[format_type]
    except ValueError:
        logger.error("Invalid format: %s", format_type)
        click.echo(f"Error: Invalid format '{format_type}'", err=True)
        raise click.Abort()

    click.echo(f"Processing file: {input_path}")
    click.echo(f"Tag: {tag}")
    click.echo(f"Format: {selected_format}")

    # Read and process the input file
    try:
        if not input_path.exists():
            logger.error("File does not exist: %s", input_path)
            click.echo(f"Error: File does not exist: {input_path}", err=True)
            raise click.Abort()

        if input_path.stat().st_size == 0:
            logger.warning("File is empty: %s", input_path)
            click.echo(f"Warning: File is empty: {input_path}")

        loaders = [JsonLoader(), MarkdownLoader(), PdfLoader()]
        lecture = LectureLoader.load_lecture_from_file(input_path, loaders)
        logger.info("Successfully read %s from %s", lecture.title, input_path.name)
        click.echo(f"Successfully read {lecture.title} from {input_path.name}")

        # Process based on format with error handling
        try:
            generator = selected_format(
                tag, chat_model, vector_store, max_sources, source_threshold
            )
            generator.generate(lecture, output_path)
        except Exception as e:
            logger.error("Error during format processing: %s", e)
            click.echo(f"Error during format processing: {e}", err=True)
            raise click.Abort()

    except UnicodeDecodeError as e:
        logger.error("Cannot decode file as UTF-8: %s", e)
        click.echo(f"Error: Cannot decode file as UTF-8: {e}", err=True)
        raise click.Abort()
    except PermissionError:
        logger.error("Permission denied reading file: %s", input_path)
        click.echo(f"Error: Permission denied reading file: {input_path}", err=True)
        raise click.Abort()
    except Exception as e:
        logger.error("Error processing file: %s", e)
        click.echo(f"Error processing file: {e}", err=True)
        raise click.Abort()


if __name__ == "__main__":
    main()  # pragma: no cover
