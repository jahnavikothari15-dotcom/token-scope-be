"""Target model catalog: encoding + input price + display name.

Prices are approximate public list prices per 1M input tokens (USD). They can
be overridden by the user in the UI, so this is a starting point — not truth.
Do not treat these as authoritative.
"""
from __future__ import annotations

from typing import Dict, Optional


# encoding names as understood by tiktoken; if the encoding is unavailable we
# fall back to cl100k_base at runtime.
MODEL_CATALOG: Dict[str, Dict] = {
    # OpenAI
    "gpt-5.6-terra": {
        "provider": "openai",
        "encoding": "o200k_base",
        "input_per_1m": 3.00,
        "display": "GPT 5.6 Terra",
        "exact_tokenizer": True,
    },
    "gpt-5.4": {
        "provider": "openai",
        "encoding": "o200k_base",
        "input_per_1m": 2.50,
        "display": "GPT 5.4",
        "exact_tokenizer": True,
    },
    "gpt-4o": {
        "provider": "openai",
        "encoding": "o200k_base",
        "input_per_1m": 2.50,
        "display": "GPT-4o",
        "exact_tokenizer": True,
    },
    "gpt-4o-mini": {
        "provider": "openai",
        "encoding": "o200k_base",
        "input_per_1m": 0.15,
        "display": "GPT-4o Mini",
        "exact_tokenizer": True,
    },
    "gpt-4.1": {
        "provider": "openai",
        "encoding": "o200k_base",
        "input_per_1m": 2.00,
        "display": "GPT-4.1",
        "exact_tokenizer": True,
    },

    # Anthropic (approximate — Anthropic uses its own tokenizer; cl100k_base is
    # a reasonable order-of-magnitude estimator).
    "claude-sonnet-5": {
        "provider": "anthropic",
        "encoding": "cl100k_base",
        "input_per_1m": 3.00,
        "display": "Claude Sonnet 5",
        "exact_tokenizer": False,
    },
    "claude-sonnet-4-6": {
        "provider": "anthropic",
        "encoding": "cl100k_base",
        "input_per_1m": 3.00,
        "display": "Claude Sonnet 4.6",
        "exact_tokenizer": False,
    },
    "claude-haiku-4-5": {
        "provider": "anthropic",
        "encoding": "cl100k_base",
        "input_per_1m": 1.00,
        "display": "Claude Haiku 4.5",
        "exact_tokenizer": False,
    },

    # Gemini (approximate for same reason as Anthropic)
    "gemini-3.1-pro": {
        "provider": "gemini",
        "encoding": "cl100k_base",
        "input_per_1m": 1.25,
        "display": "Gemini 3.1 Pro",
        "exact_tokenizer": False,
    },
    "gemini-3-flash": {
        "provider": "gemini",
        "encoding": "cl100k_base",
        "input_per_1m": 0.075,
        "display": "Gemini 3 Flash",
        "exact_tokenizer": False,
    },
}

DEFAULT_MODEL = "gpt-5.4"

# Which catalog model each TokenScope stage uses (for cost estimation of
# TokenScope's own AI usage).
TIER_TO_MODEL = {
    "cheap": "claude-haiku-4-5",
    "standard": "claude-sonnet-4-6",
    "premium": "claude-sonnet-5",
}


def resolve_model(model_id: Optional[str]) -> Dict:
    if model_id and model_id in MODEL_CATALOG:
        return {"id": model_id, **MODEL_CATALOG[model_id]}
    return {"id": DEFAULT_MODEL, **MODEL_CATALOG[DEFAULT_MODEL]}


def catalog_public() -> Dict:
    """Frontend-safe view of the catalog."""
    return {
        "default_model": DEFAULT_MODEL,
        "tier_to_model": TIER_TO_MODEL,
        "models": {
            mid: {
                "provider": m["provider"],
                "display": m["display"],
                "input_per_1m": m["input_per_1m"],
                "exact_tokenizer": m["exact_tokenizer"],
            }
            for mid, m in MODEL_CATALOG.items()
        },
    }
