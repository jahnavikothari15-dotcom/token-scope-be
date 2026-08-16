"""Iteration 6 tests: near_dup_threshold routing + tier routing on /api/optimize."""
import os
import requests
import pytest

BASE_URL = os.environ.get("REACT_APP_BACKEND_URL", "").rstrip("/")
if not BASE_URL:
    # fallback: read frontend/.env
    from pathlib import Path
    envf = Path("/app/frontend/.env")
    if envf.exists():
        for line in envf.read_text().splitlines():
            if line.startswith("REACT_APP_BACKEND_URL="):
                BASE_URL = line.split("=", 1)[1].strip().rstrip("/")
                break

API = f"{BASE_URL}/api"

VERBOSE_PROMPT = """
You are a customer support assistant. Please be helpful and polite to all customers at all times.
Always greet the customer warmly and use their name if possible.
Make sure to greet each customer in a warm and friendly manner and address them by name when you can.
When responding, always be respectful and courteous to the customer.
Be polite and respectful to every customer in all your responses.
If a customer asks about a refund, escalate to a manager.
When a refund is requested by a customer, please escalate that request to a manager immediately.
Always confirm the order number before providing any information.
Before giving any information, make sure you confirm the customer's order number.
Do not share internal company information with customers.
Never disclose internal company details to any customer under any circumstances.
Thank the customer at the end of every conversation.
At the conclusion of each conversation, remember to thank the customer for reaching out.
""".strip()


class TestNearDupThreshold:
    def _analyze(self, thr=None):
        body = {"prompt": VERBOSE_PROMPT}
        if thr is not None:
            body["near_dup_threshold"] = thr
        r = requests.post(f"{API}/analyze", json=body, timeout=30)
        assert r.status_code == 200, r.text
        return r.json()

    def test_default_threshold(self):
        data = self._analyze()
        assert data["metrics"]["near_dup_threshold"] == 0.55

    def test_low_threshold_more_sensitive(self):
        default = self._analyze()
        low = self._analyze(0.30)
        assert low["metrics"]["near_dup_threshold"] == 0.30
        low_count = len(low["findings"]["near_duplicate_sentences"])
        def_count = len(default["findings"]["near_duplicate_sentences"])
        assert low_count >= def_count, f"expected low>=default, got {low_count} vs {def_count}"

    def test_high_threshold_less_sensitive(self):
        default = self._analyze()
        high = self._analyze(0.90)
        assert high["metrics"]["near_dup_threshold"] == 0.90
        high_count = len(high["findings"]["near_duplicate_sentences"])
        def_count = len(default["findings"]["near_duplicate_sentences"])
        assert high_count <= def_count

    def test_clamp_low(self):
        data = self._analyze(0.10)
        assert data["metrics"]["near_dup_threshold"] == 0.30

    def test_clamp_high(self):
        data = self._analyze(1.50)
        assert data["metrics"]["near_dup_threshold"] == 0.95


class TestConfigRegression:
    def test_config(self):
        r = requests.get(f"{API}/config", timeout=15)
        assert r.status_code == 200
        d = r.json()
        assert "catalog" in d
        assert "tiers" in d

    def test_pricing(self):
        r = requests.get(f"{API}/pricing", timeout=15)
        assert r.status_code == 200
        assert "models" in r.json()


class TestOptimizeTierRouting:
    def test_optimize_cheap_tier_routes_to_haiku(self):
        body = {"prompt": VERBOSE_PROMPT, "tier": "cheap", "mode": "balanced"}
        r = requests.post(f"{API}/optimize", json=body, timeout=120)
        assert r.status_code == 200, r.text
        d = r.json()
        assert d["engine_tier"] == "cheap"
        assert d["cost_estimate"]["model_id"] == "claude-haiku-4-5"

    def test_optimize_default_tier_is_standard(self):
        body = {"prompt": VERBOSE_PROMPT, "mode": "balanced"}
        r = requests.post(f"{API}/optimize", json=body, timeout=120)
        assert r.status_code == 200, r.text
        d = r.json()
        assert d["engine_tier"] == "standard"
        assert d["cost_estimate"]["model_id"] == "claude-sonnet-4-6"


class TestValidateRegression:
    def test_validate_ok(self):
        body = {
            "original": "Please always greet customers politely. Always be polite when greeting customers.",
            "optimized": "Greet customers politely.",
        }
        r = requests.post(f"{API}/validate", json=body, timeout=120)
        assert r.status_code == 200, r.text
        d = r.json()
        assert "confidence" in d
        assert d["engine_tier"] == "standard"
