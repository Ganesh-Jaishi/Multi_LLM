"""
utils/search_utils.py — Live web search integration.

Primary : DuckDuckGo (free, no API key required)
Fallback : SerpAPI (requires SERPAPI_KEY in config)

Returns a list of {"title", "link", "snippet"} dicts.
"""

import logging
from typing import List, Dict

from config.config import SERPAPI_KEY, TAVILY_API_KEY

logger = logging.getLogger(__name__)

MAX_RESULTS = 5


# ── DuckDuckGo Search ─────────────────────────────────────────────────────────

def _search_duckduckgo(query: str, max_results: int = MAX_RESULTS) -> List[Dict]:
    """
    Use the duckduckgo_search library for free, key-less web search.
    """
    try:
        from duckduckgo_search import DDGS
        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append({
                    "title":   r.get("title", ""),
                    "link":    r.get("href",  ""),
                    "snippet": r.get("body",  ""),
                })
        return results
    except ImportError:
        raise ImportError(
            "duckduckgo_search not installed. Run: pip install duckduckgo-search"
        )
    except Exception as e:
        logger.error("DuckDuckGo search error: %s", e)
        return []


# ── SerpAPI Search ────────────────────────────────────────────────────────────

def _search_serpapi(query: str, max_results: int = MAX_RESULTS) -> List[Dict]:
    """
    Use SerpAPI for Google Search results (requires SERPAPI_KEY).
    """
    try:
        import requests
        params = {
            "q":       query,
            "api_key": SERPAPI_KEY,
            "num":     max_results,
            "engine":  "google",
        }
        resp = requests.get("https://serpapi.com/search", params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()

        results = []
        for item in data.get("organic_results", [])[:max_results]:
            results.append({
                "title":   item.get("title",   ""),
                "link":    item.get("link",    ""),
                "snippet": item.get("snippet", ""),
            })
        return results
    except Exception as e:
        logger.error("SerpAPI search error: %s", e)
        return []


# ── Tavily Search ─────────────────────────────────────────────────────────────

def _search_tavily(query: str, max_results: int = MAX_RESULTS) -> List[Dict]:
    """
    Use Tavily for Web Search (requires TAVILY_API_KEY).
    """
    try:
        import requests
        payload = {
            "api_key": TAVILY_API_KEY,
            "query": query,
            "search_depth": "basic",
            "max_results": max_results
        }
        resp = requests.post("https://api.tavily.com/search", json=payload, timeout=10)
        resp.raise_for_status()
        data = resp.json()

        results = []
        for item in data.get("results", [])[:max_results]:
            results.append({
                "title":   item.get("title",   ""),
                "link":    item.get("url",     ""),
                "snippet": item.get("content", ""),
            })
        return results
    except Exception as e:
        logger.error("Tavily search error: %s", e)
        return []


# ── Public Interface ──────────────────────────────────────────────────────────

def web_search(query: str, max_results: int = MAX_RESULTS) -> List[Dict]:
    """
    Perform a live web search.
    Tries DuckDuckGo first; falls back to Tavily or SerpAPI.
    Returns a list of {"title", "link", "snippet"} dicts.
    """
    logger.info("Web search: '%s'", query)

    results = _search_duckduckgo(query, max_results)
    if results:
        return results

    if TAVILY_API_KEY:
        logger.info("DuckDuckGo returned 0 results; falling back to Tavily.")
        results = _search_tavily(query, max_results)
        if results:
            return results

    if SERPAPI_KEY:
        logger.info("Falling back to SerpAPI.")
        return _search_serpapi(query, max_results)

    logger.warning("No search results found and no available fallback keys are set.")
    return []


def format_search_context(results: List[Dict]) -> str:
    """
    Format search results into a readable context block for the LLM.
    """
    if not results:
        return "No web search results found."

    lines = ["## Live Web Search Results\n"]
    for i, r in enumerate(results, 1):
        lines.append(
            f"[{i}] **{r['title']}**\n"
            f"{r['snippet']}\n"
            f"Source: {r['link']}\n"
        )
    return "\n".join(lines)
