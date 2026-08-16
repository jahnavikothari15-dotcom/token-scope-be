"""TokenScope hybrid architecture backend tests."""
import os
import time
import pytest
import requests

BASE_URL = os.environ.get("REACT_APP_BACKEND_URL", "").rstrip("/")
if not BASE_URL:
    # Read from frontend .env
    with open("/app/frontend/.env") as f:
        for line in f:
            if line.startswith("REACT_APP_BACKEND_URL="):
                BASE_URL = line.split("=", 1)[1].strip().rstrip("/")

API = f"{BASE_URL}/api"

VERBOSE_PROMPT = """You are a helpful customer support assistant for our company. Please be polite and professional at all times.
You are a customer support agent. Always be professional and polite when responding to customers.
When customers ask questions, you should provide clear, helpful answers.
Please ensure you always respond with clear and helpful information.
Never share personal customer information with anyone. Do not reveal private customer data.
Please make sure you never disclose any private customer information under any circumstances.
Always verify customer identity before making changes to their account.
You must verify the identity of the customer before you make any changes to their account.
If a customer is angry, remain calm and empathetic. Try to de-escalate the situation.
When a customer is upset, please stay calm and show empathy. Work to de-escalate.
For refunds, follow the standard refund policy which requires a receipt.
Refunds require a receipt and follow our standard refund policy.
Please respond in a friendly tone at all times. Be friendly. Always be friendly.
Do not use profanity or offensive language. Never use bad language.
"""


@pytest.fixture(scope="module")
def s():
    sess = requests.Session()
    sess.headers.update({"Content-Type": "application/json"})
    return sess


def test_root(s):
    r = s.get(f"{API}/", timeout=15)
    assert r.status_code == 200
    j = r.json()
    assert j["service"] == "tokenscope"
    assert j["status"] == "ok"


def test_config(s):
    r = s.get(f"{API}/config", timeout=15)
    assert r.status_code == 200
    j = r.json()
    assert j["tasks"] == {"semantic": "cheap", "optimize": "standard", "validate": "standard"}
    tiers = j["tiers"]
    for t in ("cheap", "standard", "premium"):
        assert t in tiers
        assert "display_name" in tiers[t]


def test_analyze_local_only(s):
    t0 = time.time()
    r = s.post(f"{API}/analyze", json={"prompt": VERBOSE_PROMPT}, timeout=15)
    elapsed = time.time() - t0
    assert r.status_code == 200
    j = r.json()
    assert j["engine"] == "local-deterministic"
    assert j["ai_used"] is False
    assert j["estimated_cost_usd"] == 0.0
    assert elapsed < 5, f"Local analyze took {elapsed}s, must be fast"
    m = j["metrics"]
    for k in ("characters", "words", "lines", "estimated_tokens", "paragraphs",
              "sentences", "avg_sentence_length", "headings", "instruction_density",
              "punctuation_ratio", "excessive_punctuation", "structural_complexity"):
        assert k in m, f"Missing metric {k}"
    f = j["findings"]
    for k in ("exact_duplicate_sentences", "near_duplicate_sentences", "repeated_phrases",
              "duplicate_paragraphs", "repeated_keywords", "unusually_long_sections",
              "unusually_long_sentences", "excessive_punctuation"):
        assert k in f, f"Missing finding {k}"
    assert "suspicious_sections" in j


def test_analyze_empty_returns_422(s):
    r = s.post(f"{API}/analyze", json={"prompt": ""}, timeout=15)
    assert r.status_code == 422


def test_analyze_too_long_returns_413(s):
    big = "a" * 60001
    r = s.post(f"{API}/analyze", json={"prompt": big}, timeout=15)
    assert r.status_code == 413


def test_semantic_analyze_no_cached_local(s):
    r = s.post(f"{API}/semantic-analyze", json={"prompt": VERBOSE_PROMPT}, timeout=90)
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["ai_used"] is True
    assert j["engine_tier"] == "cheap"
    sem = j["semantic"]
    assert isinstance(sem["efficiency_score"], int)
    assert 0 <= sem["efficiency_score"] <= 100
    assert 0 <= sem["estimated_reduction_percent"] <= 90
    assert isinstance(sem["summary"], str)
    for k in ("strengths", "issues", "important_requirements",
              "potentially_unnecessary_content", "optimization_notes"):
        assert isinstance(sem[k], list), f"{k} not list"


def test_semantic_analyze_with_cached_local(s):
    # First get local
    la = s.post(f"{API}/analyze", json={"prompt": VERBOSE_PROMPT}, timeout=15).json()
    r = s.post(f"{API}/semantic-analyze", json={"prompt": VERBOSE_PROMPT, "local": la}, timeout=90)
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["ai_used"] is True
    assert "semantic" in j


@pytest.fixture(scope="module")
def optimize_balanced(s):
    la = s.post(f"{API}/analyze", json={"prompt": VERBOSE_PROMPT}, timeout=15).json()
    r = s.post(f"{API}/optimize", json={"prompt": VERBOSE_PROMPT, "mode": "balanced", "local": la}, timeout=120)
    assert r.status_code == 200, r.text
    return r.json()


def test_optimize_balanced(optimize_balanced):
    j = optimize_balanced
    assert j["ai_used"] is True
    assert j["engine_tier"] == "standard"
    opt = j["optimization"]
    assert isinstance(opt["optimized_prompt"], str) and len(opt["optimized_prompt"]) > 0
    for k in ("optimization_level", "changes", "preserved_requirements",
              "potential_behavior_changes", "confidence"):
        assert k in opt
    assert "original_metrics" in j and "optimized_metrics" in j
    assert isinstance(j["tokens_saved"], int)
    assert isinstance(j["reduction_percent"], (int, float))


@pytest.mark.parametrize("mode", ["conservative", "aggressive"])
def test_optimize_modes(s, mode):
    r = s.post(f"{API}/optimize", json={"prompt": VERBOSE_PROMPT, "mode": mode}, timeout=120)
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["ai_used"] is True
    assert isinstance(j["optimization"]["optimized_prompt"], str)
    assert len(j["optimization"]["optimized_prompt"]) > 0


def test_validate(s, optimize_balanced):
    original = VERBOSE_PROMPT
    optimized = optimize_balanced["optimization"]["optimized_prompt"]
    r = s.post(f"{API}/validate", json={"original": original, "optimized": optimized}, timeout=90)
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["ai_used"] is True
    assert j["engine_tier"] == "standard"
    assert isinstance(j["requirements"], list)
    assert isinstance(j["overall_assessment"], str)
    assert isinstance(j["potential_changes"], list)
    assert isinstance(j["confidence"], int)
