"""Expose native AstrBot tools backed by the shared Seedream service."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from astrbot.api import FunctionTool
from astrbot.core.agent.run_context import ContextWrapper
from astrbot.core.astr_agent_context import AstrAgentContext

from .generate import TOOL_SCHEMAS

if TYPE_CHECKING:
    from .service import ImageService


class SeedreamImageTool(FunctionTool[AstrAgentContext]):
    """Submit a generation or edit request using its native tool description."""

    def __init__(self, service: ImageService, name: str) -> None:
        """Register a Seedream tool with its Markdown description and schema.

        Args:
            service: Service handling admission, image generation and delivery.
            name: Name of the tool and of its Markdown file without the suffix.
        """
        description = Path(__file__).with_name(f"{name}.md").read_text(encoding="utf-8")
        super().__init__(
            name=name,
            description=description.strip().replace(
                "{{ARCHIVE_DIR}}", str(service.output_dir.resolve())
            ),
            parameters=TOOL_SCHEMAS[name],
        )
        self.service = service

    async def call(
        self, context: ContextWrapper[AstrAgentContext], **kwargs: Any
    ) -> str:
        """Forward the current event and original arguments to the service.

        Args:
            context: AstrBot agent context containing the original message.
            **kwargs: Image arguments supplied by the agent.

        Returns:
            Transmission acknowledgement or a pre-submission error.
        """
        session = context.context.agent_session
        return await self.service.generate(
            context.context.event,
            kwargs,
            agent_session_id=session.session_id if session is not None else None,
            tool_name=self.name,
        )
