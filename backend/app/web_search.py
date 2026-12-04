"""Hardened Live Online Web RAG retriever with PII query redaction, HTML stripping, and length caps."""

from __future__ import annotations

import html
import os
import re
import time
from typing import List, Tuple
from urllib.parse import quote

import httpx

from .config import settings
from .schemas import WebSource

MAX_SNIPPET_CHARS = 280

WEB_LOOKUP_PATTERNS = [
    r"\b(search online|look up online|web search|from the web|on the internet|latest|current|recent|today|news|2025|2026)\b",
    r"\b(who is|who was|history of|overview of|biography|explain how|what happened|founded|invented|released)\b",
]

# PII & identifier scrubbing patterns applied BEFORE any query leaves the server
_EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CC_RE = re.compile(r"\b(?:\d[ \-]*?){13,19}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.\-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s.\-]\d{3,4}[\s.\-]\d{3,4}(?!\w)"
)
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_API_KEY_RE = re.compile(r"\b(?:gsk|sk|pk|ghp|gho|xoxb|AIza)[A-Za-z0-9_\-]{10,}\b")
_PREFIXED_ID_RE = re.compile(
    r"\b(?:mrn|id|uid|acct|account|user|usr|patient|cust|order|ssn|emp|ref)[#:\-_\s]?[A-Za-z0-9\-]{4,}\b",
    re.IGNORECASE,
)
_LONG_TOKEN_RE = re.compile(r"\b(?=[A-Za-z0-9_\-]{18,}\b)(?=.*\d)(?=.*[A-Za-z])[A-Za-z0-9_\-]+\b")

_SCRIPT_STYLE_RE = re.compile(r"<(?:script|style)[^>]*>.*?</(?:script|style)>", re.IGNORECASE | re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize_search_query(query: str) -> str:
    """Strip emails, phone numbers, SSNs, credit cards, API keys, and ID-like strings before web lookup."""
    cleaned = query
    for pattern in (
        _EMAIL_RE,
        _SSN_RE,
        _UUID_RE,
        _API_KEY_RE,
        _PREFIXED_ID_RE,
        _CC_RE,
        _PHONE_RE,
        _LONG_TOKEN_RE,
    ):
        cleaned = pattern.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:240]


def sanitize_web_text(text: str, max_chars: int = MAX_SNIPPET_CHARS) -> str:
    """Strip HTML/scripts/control chars and enforce strict length cap on untrusted web text."""
    if not text:
        return ""
    cleaned = _SCRIPT_STYLE_RE.sub(" ", text)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = html.unescape(cleaned)
    cleaned = _CTRL_CHARS_RE.sub("", cleaned)
    # Neutralize attempts to forge our untrusted boundary delimiters
    cleaned = cleaned.replace("<<<", "[").replace(">>>", "]")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 3].rstrip() + "..."
    return cleaned


def should_trigger_web_search(query: str, local_rag_matched: bool, needs_tool: bool) -> bool:
    """Decide whether to invoke online Web RAG when local documents did not match."""
    if local_rag_matched:
        return False
    q = query.strip().lower()
    if len(q.split()) < 4:
        return False
    if needs_tool and not re.search(r"\b(search online|web|latest|current)\b", q):
        return False
    return any(re.search(pat, q) for pat in WEB_LOOKUP_PATTERNS)


async def _search_tavily(query: str, api_key: str, max_results: int = 3) -> List[WebSource]:
    async with httpx.AsyncClient(timeout=8.0) as client:
        resp = await client.post(
            "https://api.tavily.com/search",
            json={"api_key": api_key, "query": query, "max_results": max_results},
        )
        resp.raise_for_status()
        items = resp.json().get("results", [])
        return [
            WebSource(
                title=sanitize_web_text(item.get("title", "Web Result"), max_chars=120),
                url=str(item.get("url", "")).strip(),
                snippet=sanitize_web_text(item.get("content", ""), max_chars=MAX_SNIPPET_CHARS),
                engine="tavily",
            )
            for item in items
            if item.get("url") and item.get("content")
        ]


async def _search_wikipedia(query: str, max_results: int = 3) -> List[WebSource]:
    headers = {"User-Agent": "NeuroRoute/1.0 (https://github.com/PhoeFlake/NeuroRoute)"}
    async with httpx.AsyncClient(timeout=6.0, headers=headers) as client:
        resp = await client.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": max_results,
                "format": "json",
            },
        )
        resp.raise_for_status()
        hits = resp.json().get("query", {}).get("search", [])
        sources: List[WebSource] = []
        for hit in hits[:max_results]:
            raw_title = (hit.get("title") or "").strip()
            snippet = sanitize_web_text(hit.get("snippet", ""), max_chars=MAX_SNIPPET_CHARS)
            if not raw_title or not snippet:
                continue
            url = f"https://en.wikipedia.org/wiki/{quote(raw_title.replace(' ', '_'))}"
            sources.append(
                WebSource(
                    title=sanitize_web_text(raw_title, max_chars=120),
                    url=url,
                    snippet=snippet,
                    engine="wikipedia",
                )
            )
        return sources


async def _search_duckduckgo_instant(query: str) -> List[WebSource]:
    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.get(
            "https://api.duckduckgo.com/",
            params={"q": query, "format": "json", "no_html": 1, "skip_disambig": 1},
        )
        resp.raise_for_status()
        data = resp.json()
        sources: List[WebSource] = []
        abstract = sanitize_web_text(data.get("AbstractText") or "", max_chars=MAX_SNIPPET_CHARS)
        abstract_url = (data.get("AbstractURL") or "").strip()
        heading = sanitize_web_text(data.get("Heading") or query[:60], max_chars=120)
        if abstract and abstract_url:
            sources.append(
                WebSource(
                    title=heading,
                    url=abstract_url,
                    snippet=abstract,
                    engine="duckduckgo",
                )
            )
        return sources


async def search_web_rag(query: str, max_results: int = 3) -> Tuple[List[WebSource], float]:
    """Retrieve sanitized live online excerpts and source URLs after scrubbing PII from the query."""
    t0 = time.perf_counter()

    if not settings.is_live:
        return [], round((time.perf_counter() - t0) * 1000.0, 2)

    safe_query = sanitize_search_query(query)
    if len(safe_query.split()) < 2:
        return [], round((time.perf_counter() - t0) * 1000.0, 2)

    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    sources: List[WebSource] = []

    try:
        if tavily_key:
            sources = await _search_tavily(safe_query, tavily_key, max_results=max_results)
    except Exception:
        sources = []

    if not sources:
        try:
            ddg = await _search_duckduckgo_instant(safe_query)
            sources.extend(ddg)
        except Exception:
            pass
        try:
            wiki = await _search_wikipedia(safe_query, max_results=max_results)
            seen_urls = {s.url for s in sources}
            for item in wiki:
                if item.url not in seen_urls:
                    sources.append(item)
                    seen_urls.add(item.url)
        except Exception:
            pass

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return sources[:max_results], latency_ms
