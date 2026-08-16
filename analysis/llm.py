"""JSON-based semantic + optimizer + validator flows.

These call LLMs, but only when explicitly requested. They receive the local
findings and (for the semantic step) a compact list of suspicious sections
rather than blindly forwarding the whole prompt.
"""
from __future__ import annotations

import json
import re
import uuid
from typing import Dict, List, Optional

from .providers import call_llm

# ------------------------ JSON extractor ------------------------
def extract_json(raw: str) -> Dict:
    if not raw:
        raise ValueError("empty response")
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    candidate = fence.group(1) if fence else None
    if not candidate:
        start = raw.find("{")
        end = raw.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("no JSON object found in response")
        candidate = raw[start : end + 1]
    return json.loads(candidate)


async def _call_json(system: str, user: str, task: str, tier: Optional[str] = None, retries: int = 1) -> Dict:
    last_err: Optional[Exception] = None
    for _ in range(retries + 1):
        raw = await call_llm(system, user, task=task, session_id=f"ts-{uuid.uuid4()}", tier=tier)
        try:
            return extract_json(raw)
        except Exception as e:  # pragma: no cover
            last_err = e
    raise ValueError(f"Invalid LLM JSON response: {last_err}")


# ============================================================
# SEMANTIC ANALYSIS — targeted, guided by local findings
# ============================================================
SEMANTIC_SYSTEM = """You are TokenScope's semantic analyst.
You receive:
  1) A short list of important requirements extracted locally.
  2) A compact list of "suspicious sections" that a deterministic analyzer flagged for potential redundancy, verbosity, or contradiction.
  3) The FULL prompt only if broader context is required to judge the sections.

Your job is to add SEMANTIC insight the deterministic analyzer cannot: semantic redundancy, contradictions, ambiguity, unclear expectations. Focus on the flagged sections. If a section is fine, say so — do not manufacture issues.

Never label domain context as waste just because it is long.

Return STRICT JSON only. No prose, no code fences.

Schema:
{
  "efficiency_score": 0-100 integer,
  "estimated_reduction_percent": 0-90 integer,
  "summary": "2-3 sentences, hedged",
  "strengths": ["short bullet"],
  "issues": [
    {
      "type": "redundancy|verbosity|clarity|structure|contradiction|unnecessary_context",
      "severity": "critical|high|medium|low",
      "description": "what is semantically wrong",
      "suggestion": "how to improve",
      "section_id": "s3 (optional, only if scoped to one flagged section)"
    }
  ],
  "important_requirements": ["short bullet — critical items to preserve"],
  "potentially_unnecessary_content": ["short bullet"],
  "optimization_notes": ["short bullet"]
}"""


def _summarize_findings_for_prompt(findings: Dict) -> str:
    """Turn the local findings dict into a compact text block for the LLM."""
    parts: List[str] = []
    if findings.get("exact_duplicate_sentences"):
        parts.append("EXACT DUPLICATE SENTENCES:")
        for d in findings["exact_duplicate_sentences"][:6]:
            parts.append(f'  - repeats {d["count"]}x: "{d["text"][:180]}"')
    if findings.get("near_duplicate_sentences"):
        parts.append("NEAR-DUPLICATE SENTENCES:")
        for d in findings["near_duplicate_sentences"][:6]:
            parts.append(
                f'  - similarity={d["similarity"]}:\n    A: "{d["a"][:140]}"\n    B: "{d["b"][:140]}"'
            )
    if findings.get("repeated_phrases"):
        parts.append("REPEATED PHRASES:")
        for p in findings["repeated_phrases"][:6]:
            parts.append(f'  - "{p["phrase"]}" x{p["count"]}')
    if findings.get("duplicate_paragraphs"):
        parts.append("DUPLICATE PARAGRAPHS:")
        for d in findings["duplicate_paragraphs"][:4]:
            parts.append(f'  - repeats {d["count"]}x: "{d["text"][:200]}"')
    if findings.get("unusually_long_sections"):
        parts.append("UNUSUALLY LONG SECTIONS:")
        for lp in findings["unusually_long_sections"][:4]:
            parts.append(f'  - paragraph #{lp["index"]} ({lp["words"]} words)')
    return "\n".join(parts) if parts else "(no notable local findings)"


def _build_sections_block(suspicious: List[Dict]) -> str:
    if not suspicious:
        return "(no suspicious sections; provide a brief general assessment based on the full prompt)"
    out: List[str] = []
    for s in suspicious[:8]:
        reasons = ", ".join(s.get("reasons", []))
        out.append(f'--- Section {s["id"]} (paragraph #{s["paragraph_index"]}, {reasons}) ---')
        out.append(s["text"])
    return "\n".join(out)


async def semantic_analyze(prompt: str, local: Dict, tier: Optional[str] = None) -> Dict:
    """Targeted semantic pass. Sends findings + flagged sections + prompt for context.

    We still include the full prompt as context because behavior-preserving
    optimization requires it, but the model is DIRECTED at the flagged sections.
    """
    findings_block = _summarize_findings_for_prompt(local.get("findings", {}))
    sections_block = _build_sections_block(local.get("suspicious_sections", []))
    metrics = local.get("metrics", {})

    user_msg = (
        f"LOCAL METRICS: {metrics.get('estimated_tokens', 0)} est. tokens, "
        f"{metrics.get('paragraphs', 0)} paragraphs, "
        f"{metrics.get('sentences', 0)} sentences, "
        f"instruction density={metrics.get('instruction_density', 0)}.\n\n"
        f"LOCAL FINDINGS:\n{findings_block}\n\n"
        f"FLAGGED SECTIONS:\n{sections_block}\n\n"
        f"FULL PROMPT (context only, focus on the flagged sections above):\n"
        f"<PROMPT>\n{prompt}\n</PROMPT>"
    )

    data = await _call_json(SEMANTIC_SYSTEM, user_msg, task="semantic", tier=tier, retries=1)

    data.setdefault("efficiency_score", 60)
    data.setdefault("estimated_reduction_percent", 0)
    data.setdefault("summary", "")
    data.setdefault("strengths", [])
    data.setdefault("issues", [])
    data.setdefault("important_requirements", [])
    data.setdefault("potentially_unnecessary_content", [])
    data.setdefault("optimization_notes", [])
    return data


# ============================================================
# OPTIMIZER — guided by local + optional semantic findings
# ============================================================
OPTIMIZE_SYSTEM = """You are TokenScope's prompt optimizer.

You will receive:
  1) LOCAL findings from a deterministic analyzer (duplicates, phrases, long sections).
  2) OPTIONAL semantic findings.
  3) The FULL prompt.

Rewrite the prompt to be more token-efficient WHILE preserving intended behavior.

RULES:
- REMOVE OR REDUCE: redundant wording, duplicate instructions, repeated constraints, filler, verbose phrasing, duplicate examples, unnecessary formatting instructions.
- PRESERVE: safety, security, privacy, output schemas, tool/function instructions, domain-specific info, required examples, legal/compliance, explicit user requirements.
- If uncertain whether something matters, KEEP it and note it in potential_behavior_changes.
- SHORTER IS NOT ALWAYS BETTER. Aim for efficiency + preserved behavior + reliable output. Do not over-shorten to inflate percentages.

Modes:
- conservative: minimal edits, preserve wording where possible.
- balanced: remove clear redundancy and filler, keep structure/intent.
- aggressive: rewrite for maximum efficiency while preserving essential requirements.

Return STRICT JSON only. No prose, no code fences.

Schema:
{
  "optimized_prompt": "the full rewritten prompt (single string)",
  "optimization_level": "conservative|balanced|aggressive",
  "changes": [{"kind":"removed|condensed|rewritten|reordered","description":"..."}],
  "preserved_requirements": ["..."],
  "potential_behavior_changes": ["..."],
  "confidence": 0-100 integer
}"""


async def optimize_with_context(
    prompt: str,
    mode: str,
    local: Optional[Dict] = None,
    semantic: Optional[Dict] = None,
    tier: Optional[str] = None,
) -> Dict:
    findings_block = (
        _summarize_findings_for_prompt(local.get("findings", {}))
        if local
        else "(no local findings provided)"
    )
    semantic_block = ""
    if semantic:
        top_issues = semantic.get("issues", [])[:6]
        req = semantic.get("important_requirements", [])[:8]
        semantic_block = (
            "SEMANTIC ISSUES:\n"
            + "\n".join(
                f"  - [{i.get('severity','medium')}] {i.get('type','issue')}: {i.get('description','')}"
                for i in top_issues
            )
            + "\nIMPORTANT REQUIREMENTS (from semantic pass):\n"
            + "\n".join(f"  - {r}" for r in req)
        )

    user_msg = (
        f"OPTIMIZATION MODE: {mode}\n\n"
        f"LOCAL FINDINGS:\n{findings_block}\n\n"
        + (f"{semantic_block}\n\n" if semantic_block else "")
        + f"PROMPT TO OPTIMIZE:\n<PROMPT>\n{prompt}\n</PROMPT>"
    )

    data = await _call_json(OPTIMIZE_SYSTEM, user_msg, task="optimize", tier=tier, retries=1)

    if not data.get("optimized_prompt") or not isinstance(data["optimized_prompt"], str):
        raise ValueError("Optimizer returned no prompt")

    data.setdefault("optimization_level", mode)
    data.setdefault("changes", [])
    data.setdefault("preserved_requirements", [])
    data.setdefault("potential_behavior_changes", [])
    data.setdefault("confidence", 70)
    return data


# ============================================================
# BEHAVIOR VALIDATION
# ============================================================
VALIDATE_SYSTEM = """You are TokenScope's behavior-preservation validator.
Given an ORIGINAL prompt and an OPTIMIZED prompt, extract important requirements from the ORIGINAL, then assess whether each appears preserved in the OPTIMIZED version.

Never claim perfect equivalence. Use hedged wording: "appears preserved", "AI-based assessment", "potential change".

Return STRICT JSON only. No prose, no code fences.

Schema:
{
  "requirements": [
    {"requirement":"short label","status":"preserved|partial|changed|missing","explanation":"one sentence"}
  ],
  "overall_assessment": "hedged paragraph",
  "potential_changes": [{"description":"...","severity":"low|medium|high"}],
  "confidence": 0-100 integer
}"""


async def validate_behavior(original: str, optimized: str, tier: Optional[str] = None) -> Dict:
    user_msg = (
        f"<ORIGINAL>\n{original}\n</ORIGINAL>\n\n"
        f"<OPTIMIZED>\n{optimized}\n</OPTIMIZED>"
    )
    data = await _call_json(VALIDATE_SYSTEM, user_msg, task="validate", tier=tier, retries=1)
    data.setdefault("requirements", [])
    data.setdefault("overall_assessment", "")
    data.setdefault("potential_changes", [])
    data.setdefault("confidence", 70)
    return data
