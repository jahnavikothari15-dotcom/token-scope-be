"""Tests for the new pricing catalog + per-model cost estimation (iteration 4)."""
import os
import pytest
import requests

BASE_URL = os.environ.get("REACT_APP_BACKEND_URL", "").rstrip("/")
if not BASE_URL:
    with open("/app/frontend/.env") as f:
        for line in f:
            if line.startswith("REACT_APP_BACKEND_URL="):
                BASE_URL = line.split("=", 1)[1].strip().rstrip("/")
API = f"{BASE_URL}/api"


@pytest.fixture(scope="module")
def s():
    sess = requests.Session()
    sess.headers.update({"Content-Type": "application/json"})
    return sess


OPENAI_MODELS = ["gpt-5.6-terra", "gpt-5.4", "gpt-4o", "gpt-4o-mini", "gpt-4.1"]
ANTHROPIC_MODELS = ["claude-sonnet-5", "claude-sonnet-4-6", "claude-haiku-4-5"]
GEMINI_MODELS = ["gemini-3.1-pro", "gemini-3-flash"]
ALL_MODELS = OPENAI_MODELS + ANTHROPIC_MODELS + GEMINI_MODELS


def test_pricing_endpoint(s):
    r = s.get(f"{API}/pricing", timeout=15)
    assert r.status_code == 200
    j = r.json()
    assert j["default_model"] == "gpt-5.4"
    assert j["tier_to_model"] == {
        "cheap": "claude-haiku-4-5",
        "standard": "claude-sonnet-4-6",
        "premium": "claude-sonnet-5",
    }
    models = j["models"]
    for m in ALL_MODELS:
        assert m in models, f"Missing model {m}"
        assert "provider" in models[m]
        assert "display" in models[m]
        assert "input_per_1m" in models[m]
        assert "exact_tokenizer" in models[m]
    for m in OPENAI_MODELS:
        assert models[m]["provider"] == "openai"
        assert models[m]["exact_tokenizer"] is True
    for m in ANTHROPIC_MODELS:
        assert models[m]["provider"] == "anthropic"
        assert models[m]["exact_tokenizer"] is False
    for m in GEMINI_MODELS:
        assert models[m]["provider"] == "gemini"
        assert models[m]["exact_tokenizer"] is False


def test_config_has_catalog(s):
    r = s.get(f"{API}/config", timeout=15)
    assert r.status_code == 200
    j = r.json()
    assert "catalog" in j
    cat = j["catalog"]
    assert cat["default_model"] == "gpt-5.4"
    assert "models" in cat and "gpt-4o" in cat["models"]


def test_analyze_with_gpt4o(s):
    r = s.post(f"{API}/analyze", json={"prompt": "Hello world test", "model": "gpt-4o"}, timeout=15)
    assert r.status_code == 200
    j = r.json()
    assert j["metrics"]["encoding"] == "o200k_base"
    assert j["model"] == {
        "id": "gpt-4o",
        "display": "GPT-4o",
        "provider": "openai",
        "encoding": "o200k_base",
        "input_per_1m": 2.5,
        "exact_tokenizer": True,
    }


def test_analyze_with_claude_haiku(s):
    r = s.post(f"{API}/analyze", json={"prompt": "Hello", "model": "claude-haiku-4-5"}, timeout=15)
    assert r.status_code == 200
    j = r.json()
    assert j["metrics"]["encoding"] == "cl100k_base"
    assert j["model"]["input_per_1m"] == 1.0
    assert j["model"]["exact_tokenizer"] is False


def test_analyze_default_model(s):
    r = s.post(f"{API}/analyze", json={"prompt": "Hello world"}, timeout=15)
    assert r.status_code == 200
    j = r.json()
    assert j["model"]["id"] == "gpt-5.4"
    assert j["metrics"]["encoding"] == "o200k_base"


def test_semantic_returns_cost_estimate(s):
    r = s.post(f"{API}/semantic-analyze", json={"prompt": "Please always be polite. Always be polite. Always be polite."}, timeout=120)
    assert r.status_code == 200, r.text
    j = r.json()
    ce = j["cost_estimate"]
    assert ce["model_id"] == "claude-haiku-4-5"
    assert ce["price_per_1m"] == 1.0
    assert isinstance(ce["tokens"], int)
    assert isinstance(ce["cost_usd"], float)


def test_optimize_returns_cost_and_target_model(s):
    r = s.post(f"{API}/optimize", json={"prompt": "Please always be polite. Always be polite.", "mode": "balanced", "model": "gpt-4o"}, timeout=120)
    assert r.status_code == 200, r.text
    j = r.json()
    ce = j["cost_estimate"]
    assert ce["model_id"] == "claude-sonnet-4-6"
    assert ce["price_per_1m"] == 3.0
    tm = j["target_model"]
    assert tm == {"id": "gpt-4o", "display": "GPT-4o", "input_per_1m": 2.5}


def test_validate_returns_cost_estimate(s):
    r = s.post(f"{API}/validate", json={"original": "Please be polite always.", "optimized": "Be polite."}, timeout=120)
    assert r.status_code == 200, r.text
    j = r.json()
    ce = j["cost_estimate"]
    assert ce["model_id"] == "claude-sonnet-4-6"
    assert ce["price_per_1m"] == 3.0
