from typing import Callable, Optional

from langchain_core.language_models.chat_models import BaseChatModel

from scriptify.core.llm.rag.vector_store import VectorStore
from scriptify.service.generator.flashcard_generator import FlashcardsGenerator
from scriptify.service.generator.generator import Generator
from scriptify.service.generator.markdown_generator import MarkdownGenerator
from scriptify.service.generator.quarkdown_generator import QuarkdownGenerator
from scriptify.utils.logging import get_logger

# Get logger for this module
logger = get_logger(__name__)

GENERATORS: dict[
    str, Callable[[str, BaseChatModel, Optional[VectorStore], int, float], Generator]
] = {
    "quarkdown": lambda tag, chat_model, vector_store, max_sources, source_threshold: QuarkdownGenerator(
        tag=tag,
        chat_model=chat_model,
        vector_store=vector_store,
        max_sources=max_sources,
        source_threshold=source_threshold,
    ),
    "flashcards": lambda tag, chat_model, vector_store, max_sources, source_threshold: FlashcardsGenerator(
        tag=tag,
        chat_model=chat_model,
        vector_store=vector_store,
        max_sources=max_sources,
        source_threshold=source_threshold,
    ),
    "markdown": lambda tag, chat_model, vector_store, max_sources, source_threshold: MarkdownGenerator(
        tag=tag,
        chat_model=chat_model,
        vector_store=vector_store,
        max_sources=max_sources,
        source_threshold=source_threshold,
    ),
}

logger.debug(f"Registered generators: {', '.join(GENERATORS.keys())}")
