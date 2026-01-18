"""Configuration dataclasses for LLM providers."""

from dataclasses import dataclass


@dataclass
class ProviderConfig:
    """Configuration for the chat model provider.

    :param provider: Provider name (openai, ollama)
    :param model: Model name (uses provider default if None)
    :param api_base: API base URL (uses provider default if None)
    """

    provider: str
    model: str | None = None
    api_base: str | None = None


@dataclass
class EmbeddingConfig:
    """Configuration for the embedding provider.

    :param provider: Provider name (if None, uses chat provider)
    :param model: Embedding model name (uses provider default if None)
    :param api_base: API base URL (uses provider default if None)
    """

    provider: str | None = None
    model: str | None = None
    api_base: str | None = None
