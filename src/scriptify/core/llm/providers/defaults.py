"""Default configurations for LLM providers."""

from typing import TypedDict


class ProviderDefaults(TypedDict):
    """Default configuration values for a provider."""

    model: str
    embedding_model: str
    api_base: str | None
    api_key_env: str | None


PROVIDER_DEFAULTS: dict[str, ProviderDefaults] = {
    "openai": {
        "model": "gpt-5.2",
        "embedding_model": "text-embedding-3-large",
        "api_base": None,  # Uses OpenAI's default
        "api_key_env": "OPENAI_API_KEY",
    },
    "ollama": {
        "model": "qwen3:30b-a3b",
        "embedding_model": "bge-m3",
        "api_base": "http://localhost:11434",
        "api_key_env": None,  # Ollama doesn't require an API key
    },
}

SUPPORTED_PROVIDERS = list(PROVIDER_DEFAULTS.keys())
