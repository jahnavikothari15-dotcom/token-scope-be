"""TokenScope backend — hybrid analysis architecture.

Pipeline:
  USER PASTES PROMPT
      → LOCAL / DETERMINISTIC ANALYSIS   (POST /api/analyze — no LLM, $0)
      → OPTIONAL SEMANTIC ANALYSIS       (POST /api/semantic-analyze — cheap LLM, targeted)
      → OPTIONAL OPTIMIZATION            (POST /api/optimize — guided rewrite)
      → BEHAVIOR VALIDATION              (POST /api/validate — AI-based assessment)

Local is always available even when the AI provider is down.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Literal, Optional

from dotenv import load_dotenv
from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from motor.motor_asyncio import AsyncIOMotorClient
from pydantic import BaseModel, Field
from starlette.middleware.cors import CORSMiddleware

from analysis.local import analyze_locally
from analysis.llm import optimize_with_context, semantic_analyze, validate_behavior
from analysis.providers import public_tiers
from analysis.pricing import catalog_public, resolve_model, TIER_TO_MODEL, MODEL_CATALOG

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / ".env")

# Mongo (template compatibility only; TokenScope does not persist prompts).
mongo_url = os.environ["MONGO_URL"]
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ["DB_NAME"]]

MAX_PROMPT_CHARS = 60000

app = FastAPI(title="TokenScope API")
api_router = APIRouter(prefix="/api")

logger = logging.getLogger("tokenscope")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


# ---------------------------- Models ----------------------------
class PromptIn(BaseModel):
    prompt: str = Field(..., min_length=1)
    model: Optional[str] = None
    near_dup_threshold: Optional[float] = None


class SemanticIn(BaseModel):
    prompt: str = Field(..., min_length=1)
    local: Optional[dict] = None  # optional cached local analysis
    tier: Optional[str] = None
    model: Optional[str] = None
    near_dup_threshold: Optional[float] = None


class OptimizeIn(BaseModel):
    prompt: str = Field(..., min_length=1)
    mode: Literal["conservative", "balanced", "aggressive"] = "balanced"
    local: Optional[dict] = None
    semantic: Optional[dict] = None
    tier: Optional[str] = None
    model: Optional[str] = None
    near_dup_threshold: Optional[float] = None


class ValidateIn(BaseModel):
    original: str = Field(..., min_length=1)
    optimized: str = Field(..., min_length=1)
    tier: Optional[str] = None
    model: Optional[str] = None


# ---------------------------- Helpers ----------------------------
def _guard_length(*texts: str) -> None:
    for t in texts:
        if len(t) > MAX_PROMPT_CHARS:
            raise HTTPException(
                status_code=413,
                detail=f"Prompt exceeds {MAX_PROMPT_CHARS} character limit",
            )


def _local_payload(text: str, model_id: Optional[str] = None, near_dup_threshold: Optional[float] = None) -> dict:
    m = resolve_model(model_id)
    la = analyze_locally(text, encoding_name=m["encoding"], near_dup_threshold=near_dup_threshold)
    return {
        "metrics": la.metrics,
        "findings": la.findings,
        "suspicious_sections": la.suspicious_sections,
        "engine": "local-deterministic",
        "ai_used": False,
        "estimated_cost_usd": 0.0,
        "model": {
            "id": m["id"],
            "display": m["display"],
            "provider": m["provider"],
            "encoding": m["encoding"],
            "input_per_1m": m["input_per_1m"],
            "exact_tokenizer": m["exact_tokenizer"],
        },
    }


def _stage_cost(tier: str, tokens: int) -> dict:
    """Cost estimate for a single TokenScope LLM stage."""
    model_id = TIER_TO_MODEL.get(tier, "claude-haiku-4-5")
    if model_id not in MODEL_CATALOG:
        return {"tokens": tokens, "price_per_1m": None, "cost_usd": None}
    price = MODEL_CATALOG[model_id]["input_per_1m"]
    return {
        "tokens": tokens,
        "price_per_1m": price,
        "cost_usd": round((tokens / 1_000_000.0) * price, 6),
        "model_id": model_id,
    }


# ---------------------------- Routes ----------------------------
@api_router.get("/")
async def root():
    return {"service": "tokenscope", "status": "ok"}


@api_router.get("/config")
async def config():
    return {**public_tiers(), "catalog": catalog_public()}


@api_router.get("/pricing")
async def pricing():
    return catalog_public()


@api_router.post("/metrics")
async def metrics(payload: PromptIn):
    _guard_length(payload.prompt)
    m = resolve_model(payload.model)
    la = analyze_locally(payload.prompt, encoding_name=m["encoding"], near_dup_threshold=payload.near_dup_threshold)
    return la.metrics


@api_router.post("/analyze")
async def analyze(payload: PromptIn):
    """Local, deterministic analysis. Always $0. No LLM calls."""
    _guard_length(payload.prompt)
    return JSONResponse(_local_payload(payload.prompt, payload.model, payload.near_dup_threshold))


@api_router.post("/semantic-analyze")
async def semantic(payload: SemanticIn):
    """Optional deep semantic pass. Uses the CHEAP tier by default."""
    _guard_length(payload.prompt)
    local = payload.local or _local_payload(payload.prompt, payload.model)
    try:
        semantic_result = await semantic_analyze(payload.prompt, local, tier=payload.tier)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("semantic analysis failed")
        raise HTTPException(
            status_code=502,
            detail="AI semantic analysis is currently unavailable. Your local prompt analysis is still available.",
        ) from e

    tier = payload.tier or "cheap"
    est_tokens_in = local.get("metrics", {}).get("estimated_tokens", 0)
    return JSONResponse(
        {
            "semantic": semantic_result,
            "engine_tier": tier,
            "ai_used": True,
            "cost_estimate": _stage_cost(tier, est_tokens_in),
        }
    )


@api_router.post("/semantic-analyze/stream")
async def semantic_stream(payload: SemanticIn):
    """SSE variant of /semantic-analyze that emits progress stages while the
    LLM is in flight. Frontend reads the stream to render an "instant" progress
    UI even though the underlying LLM call is a single request.
    """
    import asyncio
    import json as _json

    _guard_length(payload.prompt)
    local = payload.local or _local_payload(payload.prompt, payload.model)
    tier = payload.tier or "cheap"
    est_tokens_in = local.get("metrics", {}).get("estimated_tokens", 0)

    async def gen():
        def _fmt(event: str, data: dict) -> str:
            return f"event: {event}\ndata: {_json.dumps(data)}\n\n"

        stages = [
            ("Preparing targeted request", 0),
            ("Reviewing flagged sections", 1),
            ("Awaiting semantic model", 2),
        ]
        # Emit initial stages up-front so the client shows progress immediately.
        for label, step in stages:
            yield _fmt("stage", {"label": label, "step": step, "status": "active"})
            await asyncio.sleep(0.15)

        # Kick off the real LLM call.
        task = asyncio.create_task(semantic_analyze(payload.prompt, local, tier=payload.tier))

        # While waiting, advance a heartbeat stage every ~1.5s.
        heartbeat_stages = [
            "Checking semantic redundancy",
            "Assessing clarity & contradictions",
            "Scoring efficiency",
        ]
        step = 3
        for label in heartbeat_stages:
            if task.done():
                break
            yield _fmt("stage", {"label": label, "step": step, "status": "active"})
            step += 1
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=1.5)
                break
            except asyncio.TimeoutError:
                continue

        try:
            semantic_result = await task
        except HTTPException as e:  # pragma: no cover
            yield _fmt("error", {"detail": e.detail})
            return
        except Exception as e:
            logger.exception("semantic stream failed")
            yield _fmt(
                "error",
                {
                    "detail": "AI semantic analysis is currently unavailable. Your local prompt analysis is still available.",
                    "message": str(e),
                },
            )
            return

        yield _fmt("stage", {"label": "Parsing structured response", "step": step, "status": "active"})
        payload_out = {
            "semantic": semantic_result,
            "engine_tier": tier,
            "ai_used": True,
            "cost_estimate": _stage_cost(tier, est_tokens_in),
        }
        yield _fmt("result", payload_out)
        yield _fmt("done", {})

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@api_router.post("/optimize")
async def optimize(payload: OptimizeIn):
    _guard_length(payload.prompt)
    local = payload.local or _local_payload(payload.prompt, payload.model)
    try:
        opt = await optimize_with_context(
            prompt=payload.prompt,
            mode=payload.mode,
            local=local,
            semantic=payload.semantic,
            tier=payload.tier,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("optimization failed")
        raise HTTPException(
            status_code=502,
            detail="Optimization is currently unavailable. Please try again shortly.",
        ) from e

    m = resolve_model(payload.model)
    # Reuse the metrics we already computed inside `local` when possible.
    if isinstance(local, dict) and local.get("metrics", {}).get("encoding") == m["encoding"]:
        orig_metrics = local["metrics"]
    else:
        orig_metrics = analyze_locally(payload.prompt, encoding_name=m["encoding"]).metrics
    opt_metrics = analyze_locally(opt["optimized_prompt"], encoding_name=m["encoding"]).metrics
    saved = max(0, orig_metrics["estimated_tokens"] - opt_metrics["estimated_tokens"])
    reduction = (
        round((saved / orig_metrics["estimated_tokens"]) * 1000) / 10
        if orig_metrics["estimated_tokens"] > 0
        else 0.0
    )
    tier = payload.tier or "standard"
    return JSONResponse(
        {
            "optimization": opt,
            "original_metrics": orig_metrics,
            "optimized_metrics": opt_metrics,
            "tokens_saved": saved,
            "reduction_percent": reduction,
            "engine_tier": tier,
            "ai_used": True,
            "cost_estimate": _stage_cost(tier, orig_metrics["estimated_tokens"]),
            "target_model": {
                "id": m["id"],
                "display": m["display"],
                "input_per_1m": m["input_per_1m"],
            },
        }
    )


@api_router.post("/validate")
async def validate(payload: ValidateIn):
    _guard_length(payload.original, payload.optimized)
    try:
        res = await validate_behavior(payload.original, payload.optimized, tier=payload.tier)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("validation failed")
        raise HTTPException(
            status_code=502,
            detail="Behavior validation is currently unavailable.",
        ) from e
    tier = payload.tier or "standard"
    m = resolve_model(payload.model)
    approx_tokens = (
        analyze_locally(payload.original, encoding_name=m["encoding"]).metrics["estimated_tokens"]
        + analyze_locally(payload.optimized, encoding_name=m["encoding"]).metrics["estimated_tokens"]
    )
    return JSONResponse(
        {
            **res,
            "engine_tier": tier,
            "ai_used": True,
            "cost_estimate": _stage_cost(tier, approx_tokens),
        }
    )


# ---------------------------- Wiring ----------------------------
app.include_router(api_router)
app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get("CORS_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()
