import os
import re
import urllib.parse
import urllib.request
from typing import Dict, Iterable, Optional

from .brands import find_brand_mentions


class WebBrandResolver:
    def __init__(self) -> None:
        self.enabled = os.getenv("ENABLE_WEB_SEARCH", "").strip().lower() in {"1", "true", "yes"}
        self.cache: Dict[str, str] = {}

    def resolve(self, text: str, brands: Iterable[str]) -> Optional[str]:
        if not self.enabled:
            return None
        query = " ".join((text or "").split())[:220]
        if not query:
            return None
        if query in self.cache:
            return self.cache[query] or None
        url = "https://duckduckgo.com/html/?" + urllib.parse.urlencode({"q": query + " brand product"})
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(request, timeout=8) as response:
                body = response.read(120000).decode("utf-8", errors="ignore")
        except Exception:
            self.cache[query] = ""
            return None
        plain = re.sub(r"<[^>]+>", " ", body)
        matches = find_brand_mentions(plain, brands)
        brand = matches[0][0] if matches else ""
        self.cache[query] = brand
        return brand or None
