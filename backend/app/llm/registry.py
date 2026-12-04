"""Provider registry: maps a provider name to a factory.

Built-in providers are registered lazily so that a missing optional SDK only fails
when that provider is selected. Extensions (for example a Pro package) can call
``register_provider`` to add their own.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from importlib import import_module

from app.config import Settings
from app.llm.base import LLMError, LLMProvider

ProviderFactory = Callable[[Settings], LLMProvider]

_BUILTINS: dict[str, str] = {
    "anthropic": "app.llm.anthropic_provider:AnthropicProvider",
    "openai": "app.llm.openai_provider:OpenAIProvider",
    "gemini": "app.llm.gemini_provider:GeminiProvider",
    "ollama": "app.llm.ollama_provider:OllamaProvider",
    "fake": "app.llm.fake_provider:FakeProvider",
}

_FACTORIES: dict[str, ProviderFactory] = {}


def register_provider(name: str, factory: ProviderFactory) -> None:
    """Register (or replace) a provider factory under ``name``."""
    _FACTORIES[name.lower()] = factory


def available_providers() -> list[str]:
    return sorted(set(_BUILTINS) | set(_FACTORIES))


def get_provider(settings: Settings, name: str | None = None) -> LLMProvider:
    key = (name or settings.llm_provider).lower()
    if key in _FACTORIES:
        return _FACTORIES[key](settings)
    target = _BUILTINS.get(key)
    if target is None:
        raise LLMError(
            f"Unknown LLM provider {key!r}. Available: {', '.join(available_providers())}"
        )
    module_name, class_name = target.split(":")
    try:
        cls = getattr(import_module(module_name), class_name)
        return cls.from_settings(settings)
    except LLMError:
        raise
    except Exception as exc:  # missing SDK, missing credentials, bad options
        raise LLMError(f"Could not start the {key} provider: {exc}") from exc


# Providers that need a key, the setting that holds it and the env vars the SDK reads.
_KEYS: dict[str, tuple[str, tuple[str, ...]]] = {
    "anthropic": ("anthropic_api_key", ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")),
    "openai": ("openai_api_key", ("OPENAI_API_KEY",)),
    "gemini": ("gemini_api_key", ("GEMINI_API_KEY", "GOOGLE_API_KEY")),
}


def resolve_provider(settings: Settings) -> tuple[LLMProvider, str | None]:
    """Build the configured provider. If its API key is missing (or it fails to start)
    and LLM_FALLBACK_TO_FAKE is on, use the offline fake provider and return a notice
    that the UI shows, so a demo never pretends to be a real model."""
    name = settings.llm_provider
    if name in _KEYS:
        attr, env_vars = _KEYS[name]
        has_key = bool(getattr(settings, attr)) or any(os.environ.get(v) for v in env_vars)
        if not has_key and settings.llm_fallback_to_fake:
            return get_provider(settings, "fake"), (
                f"No {env_vars[0]} is set, so the offline demo provider is answering with "
                f"scripted analyses. Set {env_vars[0]} for real answers from {name}."
            )
    try:
        return get_provider(settings), None
    except LLMError as exc:
        if not settings.llm_fallback_to_fake:
            raise
        return get_provider(settings, "fake"), f"{exc} Using the offline demo provider instead."
