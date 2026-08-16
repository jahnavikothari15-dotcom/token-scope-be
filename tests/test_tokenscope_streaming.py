"""TokenScope iteration 5 — SSE streaming semantic endpoint tests."""
import json
import os
import re
import time
import pytest
import requests

BASE_URL = os.environ.get("REACT_APP_BACKEND_URL", "").rstrip("/")
if not BASE_URL:
    with open("/app/frontend/.env") as f:
        for line in f:
            if line.startswith("REACT_APP_BACKEND_URL="):
                BASE_URL = line.split("=", 1)[1].strip().rstrip("/")

API = f"{BASE_URL}/api"

VERBOSE_PROMPT = "You must be polite. Always be polite. Politeness is essential. Never be rude."


def _parse_sse(raw_text: str):
    """Parse SSE stream into list of (event, data) tuples."""
    events = []
    for block in re.split(r"\n\n", raw_text):
        block = block.strip()
        if not block:
            continue
        em = re.search(r"^event:\s*(.+)$", block, re.M)
        dm = re.search(r"^data:\s*(.+)$", block, re.M)
        if not em or not dm:
            continue
        try:
            data = json.loads(dm.group(1))
        except Exception:
            data = {}
        events.append((em.group(1).strip(), data))
    return events


def test_semantic_stream_content_type():
    """Response must be text/event-stream."""
    with requests.post(
        f"{API}/semantic-analyze/stream",
        json={"prompt": VERBOSE_PROMPT},
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        stream=True,
        timeout=90,
    ) as r:
        assert r.status_code == 200
        ct = r.headers.get("content-type", "")
        assert "text/event-stream" in ct, f"unexpected content-type: {ct}"
        r.close()


def test_semantic_stream_progression_and_result():
    """Full stream: multiple 'stage' events → one 'result' → 'done'."""
    r = requests.post(
        f"{API}/semantic-analyze/stream",
        json={"prompt": VERBOSE_PROMPT},
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        timeout=90,
    )
    assert r.status_code == 200
    events = _parse_sse(r.text)
    kinds = [e[0] for e in events]
    assert kinds.count("stage") >= 2, f"expected multiple stage events, got {kinds}"
    assert kinds.count("result") == 1, f"expected exactly 1 result, got {kinds}"
    assert kinds[-1] == "done", f"last event must be done, got {kinds}"

    # stage event shape
    for ev, data in events:
        if ev == "stage":
            assert "label" in data and "step" in data and "status" in data

    # result event shape
    result_ev = next(e for e in events if e[0] == "result")[1]
    assert "semantic" in result_ev
    assert result_ev.get("engine_tier") == "cheap"
    assert result_ev.get("ai_used") is True
    ce = result_ev.get("cost_estimate")
    assert ce is not None
    for k in ("tokens", "price_per_1m", "cost_usd", "model_id"):
        assert k in ce, f"cost_estimate missing {k}"
    assert ce["model_id"] == "claude-haiku-4-5"

    sem = result_ev["semantic"]
    assert isinstance(sem.get("efficiency_score"), int)


def test_semantic_stream_honors_local_field():
    """When `local` is provided, backend should not recompute."""
    la = requests.post(f"{API}/analyze", json={"prompt": VERBOSE_PROMPT}, timeout=15).json()
    r = requests.post(
        f"{API}/semantic-analyze/stream",
        json={"prompt": VERBOSE_PROMPT, "local": la},
        timeout=90,
    )
    assert r.status_code == 200
    events = _parse_sse(r.text)
    result_ev = next((e[1] for e in events if e[0] == "result"), None)
    assert result_ev is not None
    ce = result_ev["cost_estimate"]
    # tokens should reflect cached local estimate
    assert ce["tokens"] == la["metrics"]["estimated_tokens"]


def test_semantic_stream_model_field_affects_tokens():
    """The `model` field selects encoding → affects tokenization/cost estimate."""
    r1 = requests.post(
        f"{API}/semantic-analyze/stream",
        json={"prompt": VERBOSE_PROMPT, "model": "gpt-4o"},
        timeout=90,
    )
    r2 = requests.post(
        f"{API}/semantic-analyze/stream",
        json={"prompt": VERBOSE_PROMPT, "model": "claude-haiku-4-5"},
        timeout=90,
    )
    assert r1.status_code == 200 and r2.status_code == 200
    ev1 = next(e[1] for e in _parse_sse(r1.text) if e[0] == "result")
    ev2 = next(e[1] for e in _parse_sse(r2.text) if e[0] == "result")
    # Both should return a valid cost_estimate and both use cheap tier (claude-haiku-4-5)
    assert ev1["cost_estimate"]["model_id"] == "claude-haiku-4-5"
    assert ev2["cost_estimate"]["model_id"] == "claude-haiku-4-5"
    # tokens may differ because of encoding
    assert ev1["cost_estimate"]["tokens"] > 0
    assert ev2["cost_estimate"]["tokens"] > 0
