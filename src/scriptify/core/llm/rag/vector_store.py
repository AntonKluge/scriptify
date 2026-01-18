"""Vector store for document storage and retrieval."""

import os
import sys
from pathlib import Path
from time import time
from typing import Any, Optional, cast

from langdetect import LangDetectException, detect  # type: ignore
from tenacity import retry, stop_after_attempt, wait_exponential

# Override SQLite to use pysqlite3-binary for Chroma compatibility
__import__("pysqlite3")
sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")

from langchain.embeddings.base import Embeddings  # noqa: E402
from langchain_chroma import Chroma  # noqa: E402
from langchain_community.document_loaders import (  # noqa: E402
    PyPDFLoader,
    UnstructuredMarkdownLoader,
)
from langchain_core.documents import Document  # noqa: E402
from langchain_text_splitters import RecursiveCharacterTextSplitter  # noqa: E402

from scriptify.utils.logging import get_logger  # noqa: E402

logger = get_logger(__name__)
supported_extensions = {".pdf", ".md"}


class VectorStore:
    """Vector store for document embedding and similarity search."""

    def __init__(
        self,
        tag: str,
        embeddings: Embeddings,
        persist_directory: str = "./.cache/vector",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> None:
        """Initialize the VectorStore with configurable parameters.

        :param tag: Identifier for this vector store instance
        :param embeddings: Embedding model to use (defaults to OpenAI)
        :param persist_directory: Directory to persist the vector store
        :param chunk_size: Size of text chunks for splitting documents
        :param chunk_overlap: Overlap between chunks
        :raises ValueError: If tag is empty or invalid
        """
        logger.debug(
            f"Starting VectorStore initialization with tag='{tag}', persist_directory='{persist_directory}', chunk_size={chunk_size}, chunk_overlap={chunk_overlap}"
        )

        if not tag:
            logger.error("VectorStore initialization failed: empty tag provided")
            raise ValueError("Tag must be a non-empty string")

        self.tag = tag
        original_chunk_size = chunk_size
        original_chunk_overlap = chunk_overlap

        self.chunk_size = max(100, chunk_size)  # Minimum chunk size
        self.chunk_overlap = min(
            chunk_overlap, self.chunk_size // 2
        )  # Reasonable overlap

        if self.chunk_size != original_chunk_size:
            logger.info(
                f"Adjusted chunk_size from {original_chunk_size} to {self.chunk_size} (minimum: 100)"
            )
        if self.chunk_overlap != original_chunk_overlap:
            logger.info(
                f"Adjusted chunk_overlap from {original_chunk_overlap} to {self.chunk_overlap} (max: {self.chunk_size // 2})"
            )

        self.persist_directory = persist_directory
        logger.debug(f"Creating persist directory: {persist_directory}")
        try:
            os.makedirs(persist_directory, exist_ok=True)
            logger.debug(
                f"Successfully created/verified persist directory: {persist_directory}"
            )
        except OSError as e:
            logger.error(
                f"Failed to create persist directory '{persist_directory}': {e}"
            )
            raise ValueError(f"Cannot create persist directory: {e}") from e

        # Initialize Chroma vector store with error handling
        self.collection_name = f"collection_{tag}"
        logger.debug(
            f"Initializing Chroma vector store with collection_name='{self.collection_name}'"
        )
        try:
            self.vectorstore = Chroma(
                collection_name=self.collection_name,
                embedding_function=embeddings,
                persist_directory=persist_directory,
            )
            logger.debug(
                f"Successfully initialized Chroma vector store for collection '{self.collection_name}'"
            )
        except Exception as e:
            logger.error(
                f"Failed to initialize Chroma vector store for collection '{self.collection_name}': {e}"
            )
            raise ValueError(f"Failed to initialize vector store: {e}") from e

        # Text splitter for chunking documents
        logger.debug(
            f"Initializing text splitter with chunk_size={self.chunk_size}, chunk_overlap={self.chunk_overlap}"
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
            length_function=len,
        )

        logger.info(
            f"Successfully initialized VectorStore '{tag}' with collection '{self.collection_name}', chunk_size={self.chunk_size}, chunk_overlap={self.chunk_overlap}, persist_directory='{persist_directory}'"
        )

    def add_material(self, material_path: Path, skip_existing: bool = True) -> None:
        """Add material to the vector store with retry logic.

        :param material_path: Path to folder containing PDFs or markdown files
        :param skip_existing: Whether to skip files that have already been processed
        :raises FileNotFoundError: If material path doesn't exist
        :raises ValueError: If no documents can be processed
        """
        start_time = time()
        logger.info(f"Starting material processing for: {material_path}")

        if not material_path.exists():
            logger.error(f"Material path does not exist: {material_path}")
            raise FileNotFoundError(f"Material path does not exist: {material_path}")

        documents: list[Document] = []
        skipped_files: list[Path] = []

        # Document loading phase
        load_start_time = time()
        if material_path.is_file():
            logger.debug(f"Processing single file: {material_path}")
            documents, skipped_files = self._process_single_file(
                material_path, skip_existing
            )
        else:
            logger.debug(f"Processing directory: {material_path}")
            documents, skipped_files = self._process_directory(
                material_path, skip_existing
            )

        load_time = time() - load_start_time
        logger.info(
            f"Document loading completed in {load_time:.2f}s - loaded {len(documents)} documents, skipped {len(skipped_files)} files"
        )

        if skipped_files:
            logger.info(f"Skipped {len(skipped_files)} already processed files")

        if not documents:
            if skipped_files:
                logger.info("All files were already processed, no new documents to add")
                return
            raise ValueError(f"No supported documents found in {material_path}")

        # Document splitting phase
        split_start_time = time()
        logger.debug(f"Splitting {len(documents)} documents into chunks")
        try:
            chunks = self.text_splitter.split_documents(documents)
            if not chunks:
                raise ValueError("Document splitting produced no chunks")
        except Exception as e:
            logger.error(f"Failed to split documents: {e}")
            raise ValueError(f"Failed to split documents: {e}") from e

        split_time = time() - split_start_time
        logger.info(
            f"Document splitting completed in {split_time:.2f}s - created {len(chunks)} chunks"
        )

        # Add metadata about source and processing
        metadata_start_time = time()
        for chunk in chunks:
            # Get properly typed metadata
            metadata = cast(dict[str, Any], chunk.metadata)
            metadata.update(
                {
                    "vector_store_tag": self.tag,
                    "chunk_size": self.chunk_size,
                    "chunk_overlap": self.chunk_overlap,
                }
            )

        metadata_time = time() - metadata_start_time
        logger.debug(f"Metadata processing completed in {metadata_time:.2f}s")

        # Add to vector store in batches
        self._add_chunks_to_vectorstore(chunks)

        total_time = time() - start_time
        logger.info(
            f"Material processing completed in {total_time:.2f}s for {material_path} - added {len(chunks)} chunks from {len(documents)} documents"
        )

    def _is_material_already_added(self, file_path: Path) -> bool:
        """Check if a specific file has already been added to this vector store.

        :param file_path: Path to the file to check
        :return: True if the file has already been processed, False otherwise
        """
        logger.debug(f"Checking if material already exists: {file_path}")
        try:
            # Search for documents with matching source file first
            # Then filter results by vector store tag to work around Chroma filter limitations
            filter_metadata = {"source_file": str(file_path)}
            logger.debug(f"Using filter metadata: {filter_metadata}")

            # Use similarity search with a dummy query and metadata filter
            results = self.vectorstore.similarity_search(
                query="dummy", k=10, filter=filter_metadata
            )
            logger.debug(
                f"Initial search returned {len(results)} results for {file_path}"
            )

            # Manually filter by vector store tag since Chroma has issues with complex filters
            matching_results = [
                doc
                for doc in results
                if cast(dict[str, Any], doc.metadata).get("vector_store_tag")
                == self.tag
            ]

            exists = len(matching_results) > 0
            if exists:
                logger.info(
                    f"Material already exists in vector store '{self.tag}': {file_path} ({len(matching_results)} chunks found)"
                )
            else:
                logger.debug(
                    f"Material not found in vector store '{self.tag}': {file_path}"
                )

            return exists

        except Exception as e:
            logger.warning(
                f"Could not check if material exists for {file_path} in vector store '{self.tag}': {e}"
            )
            # If we can't check, assume it doesn't exist to be safe
            return False

    def _process_single_file(
        self, material_path: Path, skip_existing: bool
    ) -> tuple[list[Document], list[Path]]:
        """Process a single file and return documents and skipped files."""
        documents: list[Document] = []
        skipped_files: list[Path] = []

        if skip_existing and self._is_material_already_added(material_path):
            logger.info(f"Skipping already processed file: {material_path}")
            skipped_files.append(material_path)
        else:
            documents.extend(self._load_document(material_path))

        return documents, skipped_files

    def _process_directory(
        self, material_path: Path, skip_existing: bool
    ) -> tuple[list[Document], list[Path]]:
        """Process a directory and return documents and skipped files."""
        documents: list[Document] = []
        skipped_files: list[Path] = []

        for file_path in material_path.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in supported_extensions:
                if skip_existing and self._is_material_already_added(file_path):
                    skipped_files.append(file_path)
                    continue

                try:
                    documents.extend(self._load_document(file_path))
                    logger.info(f"Loaded document: {file_path}")
                except Exception as e:
                    logger.error(f"Failed to load document {file_path}: {e}")
                    continue

        return documents, skipped_files

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=2, max=16),
        reraise=True,
    )
    def _add_chunks_to_vectorstore(self, chunks: list[Document]) -> None:
        """Add chunks to vector store in batches with retry logic."""
        batch_size = 100  # Conservative batch size to avoid OpenAI API limits
        total_chunks = len(chunks)
        total_batches = (total_chunks + batch_size - 1) // batch_size

        for i in range(0, total_chunks, batch_size):
            batch = chunks[i : i + batch_size]
            batch_num = (i // batch_size) + 1

            logger.info(
                f"Processing batch {batch_num}/{total_batches} ({len(batch)} chunks)"
            )

            try:
                self.vectorstore.add_documents(batch)
                logger.info(f"Successfully added batch {batch_num}/{total_batches}")
            except Exception as e:
                logger.warning(f"Batch {batch_num} failed, retrying: {e}")
                raise

        logger.info(
            f"Added {len(chunks)} chunks from documents to vector store in {total_batches} batches"
        )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
    )
    def _execute_query(
        self,
        query: str,
        k: int,
        score_threshold: float,
        filter_metadata: Optional[dict[str, Any]],
        start_time: float,
    ) -> list[tuple[str, float]]:
        """Execute query with retry logic."""
        # Use similarity search with score to get relevance scores
        search_start_time = time()
        results_with_scores = self.vectorstore.similarity_search_with_score(
            query=query, k=k, filter=filter_metadata
        )
        search_time = time() - search_start_time
        logger.debug(
            f"Vector search completed in {search_time:.2f}s, found {len(results_with_scores)} raw results"
        )

        # Filter by score threshold and extract content
        filter_start_time = time()
        filtered_results: list[tuple[str, float]] = []
        score_stats = {"min": float("inf"), "max": float("-inf"), "avg": 0.0}
        similarities: list[float] = []

        for doc, score in results_with_scores:
            # Note: Chroma returns distance, lower is better
            # Convert to similarity: similarity = 1 - distance
            similarity = 1 - score
            similarities.append(similarity)

            # Update score statistics
            score_stats["min"] = min(score_stats["min"], similarity)
            score_stats["max"] = max(score_stats["max"], similarity)

            if similarity >= score_threshold and doc.page_content.strip():
                # Include metadata in the result for context
                metadata = cast(dict[str, Any], doc.metadata)
                source_file: str = metadata.get("source_file", "Unknown")
                content_with_metadata = f"[Source: {source_file}]\n{doc.page_content}"
                filtered_results.append((content_with_metadata, similarity))

        if similarities:
            score_stats["avg"] = sum(similarities) / len(similarities)
        else:
            score_stats = {"min": 0.0, "max": 0.0, "avg": 0.0}

        filter_time = time() - filter_start_time
        total_time = time() - start_time

        logger.debug(f"Result filtering completed in {filter_time:.2f}s")
        logger.debug(
            f"Score statistics - min: {score_stats['min']:.3f}, max: {score_stats['max']:.3f}, avg: {score_stats['avg']:.3f}"
        )
        logger.info(
            f"Query '{query}' completed successfully in {total_time:.2f}s - returned {len(filtered_results)} results (filtered from {len(results_with_scores)})"
        )
        return filtered_results

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
    )
    def _load_document(self, file_path: Path) -> list[Document]:
        """Load a single document based on its file extension with retry logic.

        :param file_path: Path to the document file
        :return: List of Document objects
        :raises ValueError: If file type is unsupported or loading fails
        """
        start_time = time()
        logger.debug(f"Loading document: {file_path}")

        if not file_path.exists():
            logger.error(f"File does not exist: {file_path}")
            raise FileNotFoundError(f"File does not exist: {file_path}")

        file_extension = file_path.suffix.lower()
        if file_extension not in supported_extensions:
            logger.error(
                f"Unsupported file type '{file_extension}' for file: {file_path}"
            )
            raise ValueError(f"Unsupported file type: {file_extension}")

        try:
            # Initialize loader based on file type
            loader_start_time = time()
            if file_extension == ".pdf":
                logger.debug(f"Using PyPDFLoader for: {file_path}")
                loader = PyPDFLoader(str(file_path))
            elif file_extension == ".md":
                logger.debug(f"Using UnstructuredMarkdownLoader for: {file_path}")
                loader = UnstructuredMarkdownLoader(str(file_path))
            else:
                raise ValueError(f"Unsupported file type: {file_extension}")

            # Load documents
            documents = loader.load()
            load_time = time() - loader_start_time
            logger.debug(
                f"Loader completed in {load_time:.2f}s, loaded {len(documents)} raw documents from {file_path}"
            )

            if not documents:
                raise ValueError(f"No content loaded from {file_path}")

            # Process metadata and language detection
            metadata_start_time = time()
            processed_docs = 0
            for doc in documents:
                if doc.page_content.strip():  # Only process non-empty documents
                    processed_docs += 1
                    # Detect language
                    try:
                        language = detect(doc.page_content)  # type: ignore
                        logger.debug(
                            f"Detected language '{language}' for document from {file_path}"
                        )
                    except LangDetectException:
                        logger.warning(
                            f"Could not detect language for {file_path}, defaulting to 'en'"
                        )
                        language = "en"

                    # Get properly typed metadata
                    metadata = cast(dict[str, Any], doc.metadata)
                    metadata.update(
                        {
                            "source_file": str(file_path),
                            "file_type": file_extension,
                            "file_name": file_path.name,
                            "language": language,
                        }
                    )

            metadata_time = time() - metadata_start_time
            logger.debug(
                f"Metadata processing completed in {metadata_time:.2f}s for {processed_docs} documents"
            )

            # Filter out empty documents
            documents = [doc for doc in documents if doc.page_content.strip()]
            if not documents:
                raise ValueError(f"No non-empty content in {file_path}")

            total_time = time() - start_time
            total_content_length = sum(len(doc.page_content) for doc in documents)
            logger.info(
                f"Successfully loaded {file_path} in {total_time:.2f}s - {len(documents)} documents, {total_content_length} total characters"
            )

            return documents

        except Exception as e:
            total_time = time() - start_time
            logger.error(
                f"Error loading document {file_path} after {total_time:.2f}s: {e}"
            )
            raise

    def query(
        self,
        query: str,
        k: int = 10,
        score_threshold: float = 0.0,
        filter_metadata: Optional[dict[str, Any]] = None,
    ) -> list[tuple[str, float]]:
        """Query the vector store for relevant material with retry logic.

        :param query: The search query
        :param k: Number of results to return (pagination)
        :param score_threshold: Minimum similarity score threshold
        :param filter_metadata: Optional metadata filters
        :return: List of relevant text chunks
        :raises ValueError: If query is empty or all retries fail
        """
        start_time = time()
        logger.info(
            f"Starting query in vector store '{self.tag}': '{query}' (k={k}, score_threshold={score_threshold})"
        )

        if not query or not query.strip():
            logger.error("Empty query provided")
            raise ValueError("Query cannot be empty")

        original_k = k
        query = query.strip()
        k = max(1, min(k, 100))  # Reasonable bounds

        if k != original_k:
            logger.debug(f"Adjusted k parameter from {original_k} to {k}")

        if filter_metadata:
            logger.debug(f"Using metadata filters: {filter_metadata}")

        return self._execute_query(
            query, k, score_threshold, filter_metadata, start_time
        )

    def get_available_languages(self) -> list[str]:
        """Get a list of unique languages present in the vector store.

        :return: A list of unique language codes.
        """
        try:
            # Access the underlying collection
            collection = getattr(self.vectorstore, "_collection", None)
            if not collection:
                logger.warning("Could not access the collection to get languages.")
                return []

            # Fetch all metadata, which might be memory-intensive for large collections
            # For Chroma, there isn't a direct "distinct" query on metadata fields.
            metadatas = collection.get(include=["metadatas"])["metadatas"]
            if not metadatas:
                return []

            # Extract unique languages
            languages: list[str | None] = cast(
                list[str | None],
                [
                    cast(dict[str, Any], metadata).get("language")
                    for metadata in metadatas
                    if metadata and cast(dict[str, Any], metadata).get("language")
                ],
            )

            # Filter out None values, rare languages and sort
            unique_languages = sorted([lang for lang in languages if lang is not None])

            # Filter out languages that only appear in less than 10% of the documents
            appearance_threshold = 0.1
            total_languages = len(languages)
            appearance_counter: dict[str, int] = {}
            for lang in unique_languages:
                appearance_counter[lang] = 0
            for lang in languages:
                if lang is not None:
                    appearance_counter[lang] += 1

            # Filter out languages that appear less than 5% of the time
            unique_languages = {
                lang
                for lang in unique_languages
                if appearance_counter[lang] / total_languages >= appearance_threshold
            }

            logger.info(f"Available languages in vector store: {unique_languages}")
            return list(unique_languages)

        except Exception as e:
            logger.error(f"Error getting available languages: {e}")
            return []

    def get_collection_stats(self) -> dict[str, Any]:
        """Get statistics about the vector store collection.

        :return: Dictionary with collection statistics
        """
        try:
            # Access collection stats through available methods
            collection = getattr(self.vectorstore, "_collection", None)
            count = 0
            if collection and hasattr(collection, "count"):
                try:
                    count = collection.count()
                except Exception as e:
                    logger.warning(f"Could not get collection count: {e}")

            return {
                "document_count": count,
                "collection_name": self.collection_name,
                "tag": self.tag,
                "persist_directory": self.persist_directory,
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
            }
        except Exception as e:
            logger.error(f"Error getting collection stats: {e}")
            return {"error": str(e)}

    def delete_collection(self) -> None:
        """Delete the entire collection and its data.

        :raises ValueError: If deletion fails
        """
        try:
            self.vectorstore.delete_collection()
            logger.info(f"Deleted collection '{self.collection_name}'")
        except Exception as e:
            logger.error(f"Error deleting collection: {e}")
            raise ValueError(f"Failed to delete collection: {e}") from e
