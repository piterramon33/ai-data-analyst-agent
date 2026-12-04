"""Provider registry: maps a provider name to a factory.

Built-in providers are registered lazily so that a missing optional SDK only fails
when that provider is selected. Extensions (for example a Pro package) can call
``register_provider`` to add their own.
"""

from __future__ import annotations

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
    cls = getattr(import_module(module_name), class_name)
    return cls.from_settings(settings)
