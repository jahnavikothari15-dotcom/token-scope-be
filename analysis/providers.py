"""Model / provider abstraction so TokenScope isn't hardcoded to one LLM.

Tiers:
  - "local"     : no LLM. Handled by analysis.local — this module never used.
  - "cheap"     : small, fast, low-cost model (default for semantic analysis).
  - "standard"  : capable model for optimization and behavior validation.
  - "premium"   : top-tier model for critical/high-stakes optimizations.

All keys stay server-side. The frontend only sees tier names.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional, Any

from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage as UserMessage


@dataclass(frozen=True)
class ProviderConfig:
    tier: str
    provider: str  # "anthropic" | "openai" | "gemini"
    model: str
    display_name: str


# Cheap-first defaults. Haiku for semantic; Sonnet 4.6 for optimize/validate.
# These are chosen so TokenScope itself uses minimal tokens by default.
TIERS: Dict[str, ProviderConfig] = {
    "cheap": ProviderConfig(
        tier="cheap",
        provider="anthropic",
        model="claude-haiku-4-5-20251001",
        display_name="Claude Haiku 4.5",
    ),
    "standard": ProviderConfig(
        tier="standard",
        provider="anthropic",
        model="claude-sonnet-4-6",
        display_name="Claude Sonnet 4.6",
    ),
    "premium": ProviderConfig(
        tier="premium",
        provider="anthropic",
        model="claude-sonnet-5",
        display_name="Claude Sonnet 5",
    ),
}

# Which tier each task uses by default.
TASK_DEFAULTS = {
    "semantic": os.environ.get("TOKENSCOPE_SEMANTIC_TIER", "cheap"),
    "optimize": os.environ.get("TOKENSCOPE_OPTIMIZE_TIER", "standard"),
    "validate": os.environ.get("TOKENSCOPE_VALIDATE_TIER", "standard"),
}


def get_config(task: str, tier: Optional[str] = None) -> ProviderConfig:
    resolved = tier or TASK_DEFAULTS.get(task, "cheap")
    if resolved not in TIERS:
        resolved = "cheap"
    return TIERS[resolved]


def public_tiers() -> Dict:
    """Frontend-safe metadata about available tiers (no API details)."""
    return {
        "tasks": TASK_DEFAULTS,
        "tiers": {
            name: {"display_name": c.display_name} for name, c in TIERS.items()
        },
    }


def build_chat(system: str, session_id: str, task: str, tier: Optional[str] = None) -> Any:
    api_key = os.environ.get("LLM_API_KEY")
    if not api_key:
        raise RuntimeError("LLM_API_KEY is not configured")
    cfg = get_config(task, tier)
    # Select appropriate LangChain chat model based on provider
    if cfg.provider == "anthropic":
        chat = ChatAnthropic(model=cfg.model, api_key=api_key)
    else:
        # Default to OpenAI compatible provider
        chat = ChatOpenAI(model=cfg.model, api_key=api_key)
    return chat


async def call_llm(
    system: str,
    user: str,
    task: str,
    session_id: str,
    tier: Optional[str] = None,
) -> str:
    chat = build_chat(system=system, session_id=session_id, task=task, tier=tier)
    resp = await chat.ainvoke([UserMessage(text=user)])
    return resp if isinstance(resp, str) else str(resp)
