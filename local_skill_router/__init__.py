"""local_skill_router — 4-stage local Skill Router & stdio MCP server."""

from .config import RouterConfig
from .router import SkillRouter

__all__ = ["RouterConfig", "SkillRouter"]
__version__ = "0.1.0"
