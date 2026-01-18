"""Generate RAG queries from slide content and retrieve relevant materials."""

from langchain_core.language_models.chat_models import BaseChatModel
from tenacity import retry, stop_after_attempt, wait_exponential

from scriptify.core.llm.prompts import PROMPT_GENERATE_RAG_QUERIES
from scriptify.core.llm.rag.vector_store import VectorStore
from scriptify.model.slide import Slide
from scriptify.service.slide_service import format_slides
from scriptify.utils.logging import get_logger

logger = get_logger(__name__)


class RAGQueryGenerator:
    """Generate RAG queries from slide content and retrieve relevant materials."""

    def __init__(
        self, tag: str, chat_model: BaseChatModel, vector_store: VectorStore
    ) -> None:
        """Initialize the RAG query generator.

        :param tag: Identifier for the vector store
        :param chat_model: Language model for query generation
        """
        self.tag = tag
        self.vector_store = vector_store
        self.chat_model = chat_model
        self.languages = self.vector_store.get_available_languages()
        if not self.languages:
            self.languages = ["en"]

    def generate_rag_queries_and_retrieve(
        self,
        slides: list[Slide],
        max_sources: int,
        score_threshold: float,
    ) -> list[str]:
        """Generate RAG queries from slide content and retrieve relevant materials.

        :param slides: List of slide objects to generate queries from
        :param max_sources: Maximum number of sources to retrieve (used for both per-query and total limits)
        :param score_threshold: Minimum similarity score threshold
        :return: List of unique retrieved text chunks
        :raises ValueError: If query generation fails after all retries
        """
        if not slides:
            return []

        try:
            # Create content string from slide markdown and summaries
            slide_content = format_slides(slides)
            if not slide_content.strip():
                return []

            all_queries: list[str] = []
            for lang in self.languages:
                # Generate RAG queries using LLM with retries for each language
                queries = self._generate_queries(slide_content, lang)
                all_queries.extend(queries)

            if not all_queries:
                return []

            # Query vector store for each generated query
            all_results: list[tuple[str, float]] = []
            for query in all_queries:
                try:
                    # Use max_sources to limit results per query
                    results = self.vector_store.query(
                        query=query, k=max_sources, score_threshold=score_threshold
                    )
                    all_results.extend(results)
                except Exception as e:
                    logger.warning(
                        "Failed to query vector store with '%s': %s", query, e
                    )
                    continue

            # Remove duplicates by text content while preserving order and keeping highest scores
            seen_texts: set[str] = set()
            unique_results: list[tuple[str, float]] = []
            for text, score in all_results:
                if text not in seen_texts:
                    unique_results.append((text, score))
                    seen_texts.add(text)

            # Sort and take top max_sources results
            unique_results.sort(key=lambda x: x[1], reverse=True)
            unique_results = unique_results[:max_sources]

            return [result[0] for result in unique_results]

        except Exception as e:
            logger.warning("RAG query generation failed: %s", e)
            return []

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=2, max=16),
        reraise=True,
    )
    def _generate_queries(self, slide_content: str, language: str) -> list[str]:
        """Generate RAG queries using the LLM with retry logic.

        :param slide_content: Combined slide content string
        :param language: The language for the queries.
        :return: List of generated queries
        :raises ValueError: If response format is invalid
        """
        if not slide_content.strip():
            return []

        prompt = PROMPT_GENERATE_RAG_QUERIES.format(
            slide_content=slide_content, language=language
        )
        response = self.chat_model.invoke(prompt)

        # Handle different response types
        response_text = ""
        content_handled = False

        if hasattr(response, "content"):
            content = getattr(response, "content", None)
            if content is not None:
                response_text = str(content)
                content_handled = True

        if not content_handled and hasattr(response, "text"):
            text_attr = response.text
            response_text = text_attr() if callable(text_attr) else str(text_attr)
        elif not content_handled:
            response_text = str(response)

        if not response_text or not response_text.strip():
            return []

        # Split response into individual queries and clean them
        try:
            queries: list[str] = [
                query.strip() for query in response_text.split("\n") if query.strip()
            ]
        except (TypeError, AttributeError):
            # Handle case where response_text is not a string or doesn't have split method
            return []

        # Ensure we have not more than 3 queries
        if len(queries) > 6:
            queries = queries[:3]

        logger.info(f"Generated RAG queries in {language}: {queries}")
        return queries
