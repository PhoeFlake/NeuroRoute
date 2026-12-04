"""Live Online Web RAG retriever using documented open APIs (Tavily optional, Wikipedia API, DuckDuckGo Instant API)."""

from __future__ import annotations

import os
import re
import time
from typing import List, Tuple
from urllib.parse import quote

import httpx

from .config import settings
from .schemas import WebSource

WEB_LOOKUP_PATTERNS = [
    r"\b(search online|look up online|web search|from the web|on the internet|latest|current|recent|today|news|2025|2026)\b",
    r"\b(who is|who was|history of|overview of|biography|explain how|what happened|founded|invented|released)\b",
]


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


def _clean_html(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text or "").replace("&quot;", '"').replace("&amp;", "&").strip()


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
                title=item.get("title", "Web Result"),
                url=item.get("url", ""),
                snippet=(item.get("content") or "")[:360].strip(),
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
            title = hit.get("title", "").strip()
            snippet = _clean_html(hit.get("snippet", ""))
            if not title:
                continue
            url = f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"
            sources.append(
                WebSource(
                    title=title,
                    url=url,
                    snippet=snippet[:320],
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
        abstract = (data.get("AbstractText") or "").strip()
        abstract_url = (data.get("AbstractURL") or "").strip()
        heading = (data.get("Heading") or query[:60]).strip()
        if abstract and abstract_url:
            sources.append(
                WebSource(
                    title=heading,
                    url=abstract_url,
                    snippet=abstract[:340],
                    engine="duckduckgo",
                )
            )
        return sources


async def search_web_rag(query: str, max_results: int = 3) -> Tuple[List[WebSource], float]:
    """Retrieve live online excerpts and source URLs to ground answers like RAG."""
    t0 = time.perf_counter()

    # In forced simulation mode (offline tests / demo mode), return transparent simulated note without network calls
    if not settings.is_live:
        return [], round((time.perf_counter() - t0) * 1000.0, 2)

    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    sources: List[WebSource] = []

    try:
        if tavily_key:
            sources = await _search_tavily(query, tavily_key, max_results=max_results)
    except Exception:
        sources = []

    if not sources:
        try:
            ddg = await _search_duckduckgo_instant(query)
            sources.extend(ddg)
        except Exception:
            pass
        try:
            wiki = await _search_wikipedia(query, max_results=max_results)
            seen_urls = {s.url for s in sources}
            for item in wiki:
                if item.url not in seen_urls:
                    sources.append(item)
                    seen_urls.add(item.url)
        except Exception:
            pass

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return sources[:max_results], latency_ms
