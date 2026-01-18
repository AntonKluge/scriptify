"""Factory functions for creating LLM chat models and embeddings."""

import os
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import SecretStr

from scriptify.core.llm.providers.config import EmbeddingConfig, ProviderConfig
from scriptify.core.llm.providers.defaults import PROVIDER_DEFAULTS, SUPPORTED_PROVIDERS
from scriptify.utils.logging import get_logger

logger = get_logger(__name__)


def create_chat_model(config: ProviderConfig) -> BaseChatModel:
    """Create a chat model based on provider configuration.

    :param config: Provider configuration with provider name, model, and API base
    :return: Configured chat model instance
    :raises ValueError: If provider is not supported or configuration is invalid
    """
    if config.provider not in SUPPORTED_PROVIDERS:
        raise ValueError(
            f"Unsupported provider: {config.provider}. "
            f"Supported providers: {', '.join(SUPPORTED_PROVIDERS)}"
        )

    defaults = PROVIDER_DEFAULTS[config.provider]
    model = config.model or defaults["model"]
    api_base = config.api_base or defaults["api_base"]

    logger.debug(
        "Creating chat model: provider=%s, model=%s, api_base=%s",
        config.provider,
        model,
        api_base,
    )

    if config.provider == "openai":
        api_key_env = defaults["api_key_env"]
        api_key = os.getenv(api_key_env) if api_key_env else None

        if not api_key:
            logger.warning(
                "No API key found for provider '%s' (env: %s)",
                config.provider,
                api_key_env,
            )

        openai_kwargs: dict[str, Any] = {"model": model}
        if api_key:
            openai_kwargs["api_key"] = SecretStr(api_key)
        if api_base:
            openai_kwargs["base_url"] = api_base

        return ChatOpenAI(**openai_kwargs)

    if config.provider == "ollama":
        ollama_kwargs: dict[str, Any] = {"model": model}
        if api_base:
            ollama_kwargs["base_url"] = api_base

        return ChatOllama(**ollama_kwargs)

    raise ValueError(f"Unsupported provider: {config.provider}")


def create_embeddings(
    config: EmbeddingConfig,
    fallback_provider: str,
    fallback_api_base: str | None = None,
) -> Embeddings:
    """Create an embeddings model based on configuration.

    :param config: Embedding configuration with provider, model, and API base
    :param fallback_provider: Provider to use if config.provider is None
    :param fallback_api_base: API base to use if config.api_base is None
    :return: Configured embeddings instance
    :raises ValueError: If provider is not supported or configuration is invalid
    """
    provider = config.provider or fallback_provider

    if provider not in SUPPORTED_PROVIDERS:
        raise ValueError(
            f"Unsupported embedding provider: {provider}. "
            f"Supported providers: {', '.join(SUPPORTED_PROVIDERS)}"
        )

    defaults = PROVIDER_DEFAULTS[provider]
    model = config.model or defaults["embedding_model"]
    api_base = config.api_base or fallback_api_base or defaults["api_base"]

    logger.debug(
        "Creating embeddings: provider=%s, model=%s, api_base=%s",
        provider,
        model,
        api_base,
    )

    if provider == "openai":
        api_key_env = defaults["api_key_env"]
        api_key = os.getenv(api_key_env) if api_key_env else None

        if not api_key:
            logger.warning(
                "No API key found for embedding provider '%s' (env: %s)",
                provider,
                api_key_env,
            )

        openai_emb_kwargs: dict[str, Any] = {"model": model}
        if api_key:
            openai_emb_kwargs["api_key"] = SecretStr(api_key)
        if api_base:
            openai_emb_kwargs["base_url"] = api_base

        return OpenAIEmbeddings(**openai_emb_kwargs)

    if provider == "ollama":
        ollama_emb_kwargs: dict[str, Any] = {"model": model}
        if api_base:
            ollama_emb_kwargs["base_url"] = api_base

        return OllamaEmbeddings(**ollama_emb_kwargs)

    raise ValueError(f"Unsupported embedding provider: {provider}")
