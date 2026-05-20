import time
from typing import Any

import httpx


class GoogleCSEClient:
    """Small Google Custom Search JSON API client."""

    def __init__(self, key: str, cx: str, timeout: float = 12.0):
        self.key = key
        self.cx = cx
        self.client = httpx.Client(timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})

    def search(self, query: str, k: int = 10, retry: int = 3, backoff: float = 1.0):
        """Search a query and return normalized search results."""
        results: list[dict[str, Any]] = []
        start = 1

        while len(results) < k:
            num = min(10, k - len(results))
            try:
                r = self.client.get(
                    "https://www.googleapis.com/customsearch/v1",
                    params={"key": self.key, "cx": self.cx, "q": query, "start": start, "num": num},
                )
                if r.status_code == 429:
                    if retry <= 0:
                        break
                    time.sleep(backoff)
                    backoff *= 2
                    retry -= 1
                    continue
                r.raise_for_status()
                data = r.json()
            except Exception:
                if retry <= 0:
                    break
                time.sleep(backoff)
                backoff *= 2
                retry -= 1
                continue

            for it in data.get("items") or []:
                results.append(
                    {
                        "title": it.get("title", ""),
                        "url": it.get("link", ""),
                        "snippet": it.get("snippet", "") or it.get("htmlSnippet", ""),
                        "displayLink": it.get("displayLink", ""),
                        "cacheId": it.get("cacheId", ""),
                    }
                )
                if len(results) >= k:
                    break

            next_page = data.get("queries", {}).get("nextPage", [])
            if not next_page:
                break
            start = next_page[0].get("startIndex", start + 10)

        for i, item in enumerate(results, start=1):
            item["rank"] = i
        return results
