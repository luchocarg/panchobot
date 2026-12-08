"""Motor conversacional, perfil de estilo, pool 0-token y redacción Flash-Lite."""

from panchobot.agent.engine import PanchobotAgent
from panchobot.agent.llm import (
    GeminiLLMProvider,
    LLMProvider,
    OpenAICompatibleProvider,
    build_llm_provider,
)
from panchobot.agent.models import (
    AgentResponse,
    AgentTurnResult,
    AnnouncementRequest,
    PersonaPhrasePool,
    StyleStats,
)
from panchobot.agent.profile import (
    build_default_phrase_pool,
    compute_style_stats,
    load_phrase_pool,
    render_persona_profile_markdown,
    save_phrase_pool,
)

__all__ = [
    "AgentResponse",
    "AgentTurnResult",
    "AnnouncementRequest",
    "GeminiLLMProvider",
    "LLMProvider",
    "OpenAICompatibleProvider",
    "PanchobotAgent",
    "PersonaPhrasePool",
    "StyleStats",
    "build_default_phrase_pool",
    "build_llm_provider",
    "compute_style_stats",
    "load_phrase_pool",
    "render_persona_profile_markdown",
    "save_phrase_pool",
]
