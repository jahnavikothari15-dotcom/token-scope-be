"""Local, deterministic prompt analysis. No LLM calls. Cost: $0.

Everything a normal counting/regex/similarity algorithm can compute goes here.
The output structure feeds both the free "local analysis" surface and the
optional "deep semantic analysis" step (which uses these findings to send only
the relevant sections to an LLM).
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Dict, List, Optional, Tuple

try:
    import tiktoken  # type: ignore
except Exception:  # pragma: no cover
    tiktoken = None  # type: ignore

_ENC_CACHE: Dict[str, "object"] = {}
if tiktoken is not None:
    try:
        _ENC_CACHE["cl100k_base"] = tiktoken.get_encoding("cl100k_base")
    except Exception:  # pragma: no cover
        pass


def _get_encoding(name: str):
    if tiktoken is None:
        return None
    if name in _ENC_CACHE:
        return _ENC_CACHE[name]
    try:
        enc = tiktoken.get_encoding(name)
        _ENC_CACHE[name] = enc
        return enc
    except Exception:
        return _ENC_CACHE.get("cl100k_base")

# --------------------------- config knobs ---------------------------
NEAR_DUP_THRESHOLD = 0.55          # combined sim (max of char-ratio, token-jaccard)
MIN_SENTENCE_WORDS = 4             # ignore tiny sentences for duplicate detection
NGRAM_MIN, NGRAM_MAX = 3, 5        # repeated-phrase n-gram sizes
NGRAM_MIN_COUNT = 2                # phrase must appear >=2 times to be reported
KEYWORD_TOP_N = 8                  # top keywords to surface
LONG_PARAGRAPH_WORDS = 120         # paragraph is "unusually long" beyond this
LONG_SENTENCE_WORDS = 40           # sentence is "unusually long" beyond this
EXCESS_PUNCT_RATIO = 0.06          # >6% punctuation chars = excessive

STOPWORDS = {
    "a","an","the","and","or","but","if","then","else","when","while","of","to","in","on","for","at","by","from","with","as","is","are","was","were","be","been","being","this","that","these","those","it","its","you","your","yours","we","our","ours","they","them","their","i","me","my","not","no","yes","do","does","did","done","doing","have","has","had","having","will","would","should","can","could","may","might","must","so","than","too","very","just","also","only","any","some","all","each","every","other","such","own","same","more","most","few","less","least","because","about","into","out","up","down","over","under","again","further","here","there","where","how","what","which","who","whom","whose","why",
}

INSTRUCTION_MARKERS = re.compile(
    r"\b(please|always|never|do not|don't|must|should|shall|make sure|ensure|remember|keep|avoid|refrain|prefer|use|only|return|respond|reply|output|format|include|omit|do)\b",
    re.IGNORECASE,
)

HEADING_LINE = re.compile(
    r"^\s*(?:#{1,6}\s+.+|[A-Z][A-Z0-9 \-_/]{2,}\s*:?\s*|Example\s*\d*\s*:.*|Step\s*\d+.*|\d+\.\s+[A-Z].*)$"
)


# --------------------------- basic tokenization helpers ---------------------------
def _split_sentences(text: str) -> List[str]:
    # Split on . ! ? followed by whitespace, but keep list items reasonable.
    # We intentionally keep it simple: this is a heuristic, not linguistic NLP.
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'\[])|\n{2,}", text)
    out: List[str] = []
    for p in parts:
        s = p.strip()
        if s:
            out.append(s)
    return out


def _split_paragraphs(text: str) -> List[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def _tokens_alpha(text: str) -> List[str]:
    return [t.lower() for t in re.findall(r"[A-Za-z][A-Za-z0-9\-']{1,}", text)]


def _normalize_for_compare(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _estimate_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    if not text:
        return 0
    enc = _get_encoding(encoding_name)
    if enc is not None:
        return len(enc.encode(text))
    # Fallback heuristic
    by_chars = len(text) / 4
    by_words = len(re.findall(r"\S+", text)) * 1.33
    return max(1, round((by_chars + by_words) / 2))


# --------------------------- redundancy detection ---------------------------
def _exact_duplicate_sentences(sentences: List[str]) -> List[Dict]:
    norm_to_indices: Dict[str, List[int]] = {}
    for i, s in enumerate(sentences):
        if len(s.split()) < MIN_SENTENCE_WORDS:
            continue
        norm = _normalize_for_compare(s)
        norm_to_indices.setdefault(norm, []).append(i)
    out = []
    for norm, indices in norm_to_indices.items():
        if len(indices) >= 2:
            out.append(
                {
                    "text": sentences[indices[0]],
                    "count": len(indices),
                    "indices": indices,
                }
            )
    out.sort(key=lambda x: -x["count"])
    return out[:20]


def _content_tokens(text: str) -> set:
    return {t for t in _tokens_alpha(text) if t not in STOPWORDS and len(t) > 2}


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b) or 1
    return inter / union


def _near_duplicate_sentences(sentences: List[str], exact_ids: set, threshold: float = NEAR_DUP_THRESHOLD) -> List[Dict]:
    # Only compare non-exact-duplicate, reasonably-sized sentences.
    candidates: List[Tuple[int, str, set]] = []
    for i, s in enumerate(sentences):
        if i in exact_ids:
            continue
        if len(s.split()) < MIN_SENTENCE_WORDS:
            continue
        tokens = _content_tokens(s)
        if len(tokens) < 2:
            continue
        candidates.append((i, _normalize_for_compare(s), tokens))

    out: List[Dict] = []
    for x in range(len(candidates)):
        i, si, ti = candidates[x]
        for y in range(x + 1, len(candidates)):
            j, sj, tj = candidates[y]
            la, lb = len(si), len(sj)
            if la == 0 or lb == 0:
                continue
            # Length pre-filter is loose to allow paraphrases.
            if min(la, lb) / max(la, lb) < 0.3:
                continue
            jac = _jaccard(ti, tj)
            seq = SequenceMatcher(None, si, sj).ratio()
            sim = max(jac, seq)
            if sim >= threshold:
                out.append(
                    {
                        "a": sentences[i],
                        "b": sentences[j],
                        "similarity": round(sim, 2),
                        "indices": [i, j],
                    }
                )
        if len(out) > 80:
            break
    out.sort(key=lambda x: -x["similarity"])
    return out[:15]


def _repeated_phrases(words: List[str]) -> List[Dict]:
    # Word-level n-gram counts across the alpha-only token stream.
    if len(words) < NGRAM_MIN:
        return []
    counts: Counter = Counter()
    for n in range(NGRAM_MIN, NGRAM_MAX + 1):
        for i in range(len(words) - n + 1):
            gram = tuple(words[i : i + n])
            # Skip grams that are mostly stopwords — those tend to be noise.
            if sum(1 for w in gram if w in STOPWORDS) >= n - 1:
                continue
            counts[gram] += 1
    out = []
    for gram, c in counts.most_common(30):
        if c >= NGRAM_MIN_COUNT:
            out.append({"phrase": " ".join(gram), "count": c, "n": len(gram)})
    # Prefer longer phrases when counts tie.
    out.sort(key=lambda x: (-x["count"], -x["n"]))
    return out[:15]


def _duplicate_paragraphs(paragraphs: List[str]) -> List[Dict]:
    seen: Dict[str, List[int]] = {}
    for i, p in enumerate(paragraphs):
        norm = _normalize_for_compare(p)
        if len(norm) < 30:
            continue
        seen.setdefault(norm, []).append(i)
    out = []
    for norm, indices in seen.items():
        if len(indices) >= 2:
            out.append(
                {
                    "text": paragraphs[indices[0]][:400],
                    "count": len(indices),
                    "indices": indices,
                }
            )
    out.sort(key=lambda x: -x["count"])
    return out[:10]


def _repeated_keywords(words: List[str]) -> List[Dict]:
    filtered = [w for w in words if w not in STOPWORDS and len(w) > 2]
    total = len(filtered) or 1
    counts = Counter(filtered).most_common(20)
    out = []
    for word, c in counts:
        if c >= 4:
            out.append(
                {"word": word, "count": c, "frequency": round(c / total, 3)}
            )
    return out[:KEYWORD_TOP_N]


# --------------------------- structural analysis ---------------------------
def _count_headings(text: str) -> int:
    return sum(1 for line in text.splitlines() if HEADING_LINE.match(line))


def _instruction_density(sentences: List[str]) -> float:
    if not sentences:
        return 0.0
    n = sum(1 for s in sentences if INSTRUCTION_MARKERS.search(s))
    return round(n / len(sentences), 3)


def _unusually_long_sections(paragraphs: List[str]) -> List[Dict]:
    out = []
    for i, p in enumerate(paragraphs):
        wc = len(re.findall(r"\S+", p))
        if wc > LONG_PARAGRAPH_WORDS:
            out.append(
                {
                    "index": i,
                    "words": wc,
                    "preview": p[:200] + ("..." if len(p) > 200 else ""),
                }
            )
    return out[:10]


def _long_sentences(sentences: List[str]) -> List[Dict]:
    out = []
    for i, s in enumerate(sentences):
        wc = len(s.split())
        if wc > LONG_SENTENCE_WORDS:
            out.append(
                {"index": i, "words": wc, "preview": s[:200]}
            )
    return out[:10]


def _excessive_punctuation(text: str) -> Dict:
    total = len(text) or 1
    punct = len(re.findall(r"[!?.,;:\-\—]", text))
    ratio = punct / total
    return {"ratio": round(ratio, 4), "excessive": ratio > EXCESS_PUNCT_RATIO}


def _structural_complexity(metrics: Dict) -> str:
    score = 0
    if metrics["paragraphs"] > 25:
        score += 1
    if metrics["headings"] > 6:
        score += 1
    if metrics["sentences"] > 80:
        score += 1
    if metrics["avg_sentence_length"] > 22:
        score += 1
    if metrics["instruction_density"] > 0.6:
        score += 1
    if score >= 4:
        return "high"
    if score >= 2:
        return "medium"
    return "low"


# --------------------------- suspicious sections for LLM ---------------------------
def _suspicious_sections(
    paragraphs: List[str],
    exact_dups: List[Dict],
    near_dups: List[Dict],
    long_paras: List[Dict],
) -> List[Dict]:
    """Pick paragraph indices that the semantic step should focus on."""
    suspect_indices: set = set()

    # Paragraph indices for exact / near duplicate sentences → find the paragraph
    # that contains each sentence.
    def _find_para_containing(sentence_text: str) -> Optional[int]:
        norm = _normalize_for_compare(sentence_text)
        if not norm:
            return None
        for i, p in enumerate(paragraphs):
            if norm[:80] in _normalize_for_compare(p):
                return i
        return None

    for d in exact_dups:
        idx = _find_para_containing(d["text"])
        if idx is not None:
            suspect_indices.add(idx)
    for d in near_dups:
        for txt in (d["a"], d["b"]):
            idx = _find_para_containing(txt)
            if idx is not None:
                suspect_indices.add(idx)
    for lp in long_paras:
        suspect_indices.add(lp["index"])

    out = []
    for i in sorted(suspect_indices):
        if i < 0 or i >= len(paragraphs):
            continue
        text = paragraphs[i]
        reasons = []
        if any(_find_para_containing(d["text"]) == i for d in exact_dups):
            reasons.append("contains repeated exact sentence")
        if any(_find_para_containing(d["a"]) == i or _find_para_containing(d["b"]) == i for d in near_dups):
            reasons.append("contains near-duplicate sentence")
        if any(lp["index"] == i for lp in long_paras):
            reasons.append("unusually long section")
        if not reasons:
            reasons.append("flagged by local analysis")
        out.append(
            {
                "id": f"s{i}",
                "paragraph_index": i,
                "reasons": reasons,
                "text": text[:1200],
                "word_count": len(text.split()),
            }
        )
    return out[:12]


# --------------------------- public entrypoint ---------------------------
@dataclass
class LocalAnalysis:
    metrics: Dict
    findings: Dict
    suspicious_sections: List[Dict]


def analyze_locally(
    text: str,
    encoding_name: str = "cl100k_base",
    near_dup_threshold: Optional[float] = None,
) -> LocalAnalysis:
    """Deterministic, no-LLM analysis. Always safe to call; costs $0.

    `encoding_name` controls the tokenizer used for the estimated_tokens count.
    `near_dup_threshold` overrides the default sentence-similarity threshold
    (float in [0.3, 0.95]). Lower = more sensitive.
    """
    text = text or ""
    thr = NEAR_DUP_THRESHOLD
    if isinstance(near_dup_threshold, (int, float)):
        thr = max(0.30, min(0.95, float(near_dup_threshold)))

    sentences = _split_sentences(text)
    paragraphs = _split_paragraphs(text)
    words = _tokens_alpha(text)

    # Basic counts
    metrics: Dict = {
        "characters": len(text),
        "words": len(re.findall(r"\S+", text)),
        "lines": text.count("\n") + 1 if text else 0,
        "estimated_tokens": _estimate_tokens(text, encoding_name),
        "encoding": encoding_name,
        "paragraphs": len(paragraphs),
        "sentences": len(sentences),
        "avg_sentence_length": (
            round(sum(len(s.split()) for s in sentences) / len(sentences), 1)
            if sentences
            else 0.0
        ),
        "headings": _count_headings(text),
        "instruction_density": _instruction_density(sentences),
        "near_dup_threshold": thr,
    }

    # Redundancy
    exact_dups = _exact_duplicate_sentences(sentences)
    exact_ids: set = set()
    for d in exact_dups:
        for idx in d["indices"]:
            exact_ids.add(idx)
    near_dups = _near_duplicate_sentences(sentences, exact_ids, threshold=thr)
    phrases = _repeated_phrases(words)
    dup_paras = _duplicate_paragraphs(paragraphs)
    keywords = _repeated_keywords(words)

    # Structure
    long_paras = _unusually_long_sections(paragraphs)
    long_sents = _long_sentences(sentences)
    punct = _excessive_punctuation(text)
    metrics["excessive_punctuation"] = punct["excessive"]
    metrics["punctuation_ratio"] = punct["ratio"]
    metrics["structural_complexity"] = _structural_complexity(metrics)

    findings: Dict = {
        "exact_duplicate_sentences": exact_dups,
        "near_duplicate_sentences": near_dups,
        "repeated_phrases": phrases,
        "duplicate_paragraphs": dup_paras,
        "repeated_keywords": keywords,
        "unusually_long_sections": long_paras,
        "unusually_long_sentences": long_sents,
        "excessive_punctuation": punct,
    }

    suspicious = _suspicious_sections(paragraphs, exact_dups, near_dups, long_paras)

    return LocalAnalysis(metrics=metrics, findings=findings, suspicious_sections=suspicious)
