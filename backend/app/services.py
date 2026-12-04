"""The long-lived objects the API needs, built once at startup.

This is also the main seam for extensions: a Pro package can build ``Services``
with its own provider, tool registry (extra tools), sandbox (for example a
container sandbox) or source manager, and pass it to ``create_app``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.agent.conversations import ConversationStore
from app.agent.tools import ToolRegistry, default_registry
from app.config import Settings
from app.data.manager import SourceManager
from app.llm.base import LLMProvider
from app.llm.registry import resolve_provider
from app.safety.sandbox import PythonSandbox, SubprocessSandbox


@dataclass
class Services:
    settings: Settings
    provider: LLMProvider
    sources: SourceManager
    sandbox: PythonSandbox
    registry: ToolRegistry
    conversations: ConversationStore = field(default_factory=ConversationStore)
    provider_notice: str | None = None

    @classmethod
    def build(cls, settings: Settings) -> Services:
        provider, notice = resolve_provider(settings)
        data_dir = settings.data_dir.resolve()
        sandbox = SubprocessSandbox(
            timeout_seconds=settings.python_timeout_seconds,
            startup_timeout_seconds=settings.python_startup_timeout_seconds,
            memory_mb=settings.python_memory_mb,
            max_output_bytes=settings.python_max_output_bytes,
            base_dir=data_dir / "sandbox",
        )
        return cls(
            settings=settings,
            provider=provider,
            sources=SourceManager(settings),
            sandbox=sandbox,
            registry=default_registry(),
            provider_notice=notice,
        )
