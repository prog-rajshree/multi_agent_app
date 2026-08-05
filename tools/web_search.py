"""
tools/web_search.py

Real-Time Web Search tool powered by duckduckgo_search.
Executes live web queries and returns structured metadata (title, snippet, url).
"""

import logging
from typing import Any, Dict, List
from duckduckgo_search import DDGS

logger = logging.getLogger("WebSearchTool")


def search_web(query: str, max_results: int = 8) -> List[Dict[str, str]]:
    """Performs real-time web search using DuckDuckGo.

    Args:
        query (str): The search query string.
        max_results (int): Number of top search results to retrieve.

    Returns:
        List[Dict[str, str]]: List of dicts containing 'title', 'snippet', 'url'.
    """
    results: List[Dict[str, str]] = []
    logger.info(f"Executing web search for query: '{query}'")

    try:
        with DDGS() as ddgs:
            # Fetch text search results
            ddg_gen = ddgs.text(query, max_results=max_results)
            if ddg_gen:
                for item in ddg_gen:
                    title = item.get("title", "No Title Available")
                    snippet = item.get("body") or item.get("snippet", "")
                    url = item.get("href") or item.get("link", "")

                    if url:  # Ensure URL exists
                        results.append(
                            {
                                "title": title.strip(),
                                "snippet": snippet.strip(),
                                "url": url.strip(),
                            }
                        )
    except Exception as e:
        logger.error(f"Error performing DuckDuckGo search for '{query}': {e}")

    logger.info(f"Retrieved {len(results)} search results for '{query}'.")
    return results