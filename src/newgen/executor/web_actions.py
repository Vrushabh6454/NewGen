"""Web lookup tool (`web.search`): live information without opening a browser.

- Weather questions use wttr.in (free, no key): current conditions + today's forecast.
- Everything else uses DuckDuckGo Lite results, with Bing as a fallback.

Results come back as short text the model can summarise truthfully, plus the
links so the notch can show them. Read-only and network-only, so LOW risk.
"""

from __future__ import annotations

import html
import logging
import re
from typing import Any

from newgen.core.contracts import ResultKind, RiskTier, ToolDescriptor, ToolResult
from newgen.core.tool_registry import ToolError

logger = logging.getLogger(__name__)

_UA = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/130.0 Safari/537.36"),
    "Accept-Language": "en-US,en;q=0.9",
}
_WEATHER = re.compile(r"\b(weather|wheather|temperature|forecast|rain(ing|fall)?|humid(ity)?|hot|cold|sunny|snow)\b", re.I)
_PLACE = re.compile(r"\b(?:in|at|for|of)\s+([A-Za-z][A-Za-z .'-]{1,40}?)(?:\s+(?:today|tomorrow|now|right now|this week|tonight))?\s*[?.!]*$", re.I)
_TAGS = re.compile(r"<[^>]+>")


def _clean(fragment: str) -> str:
    text = re.sub(r"\s+", " ", html.unescape(_TAGS.sub("", fragment))).strip()
    return text if _readable(text) else ""


def _readable(text: str) -> bool:
    """False for binary junk shown as text (seen: a WOFF2 font, "wOF2OTTO‹È â Š²·Å...", in a snippet).

    Real text in any language is mostly letters, digits, spaces and punctuation; decoded binary
    has control characters, U+FFFD and runs of Latin-1 symbols (¥ © ‹ ...)."""
    if not text:
        return True
    odd = sum(1 for ch in text
              if ch == "�" or (ord(ch) < 32 and ch not in "\t\n\r") or 0x7F <= ord(ch) <= 0xBF
              or ch in "¼½¾×÷")
    return odd / len(text) < 0.05


def is_weather_query(text: str) -> bool:
    return bool(_WEATHER.search(text or ""))


def weather_place(text: str) -> str:
    """'whats the weather today in pune' -> 'pune'. Empty = let wttr.in use the IP location."""
    m = _PLACE.search((text or "").strip())
    if not m:
        return ""
    place = re.sub(r"\b(today|tomorrow|now|tonight|right now|this week)\b", "", m.group(1), flags=re.I)
    return place.strip(" .?!")


class WebSearch:
    """`web.search` tool."""

    def __init__(self, timeout: float = 10.0, client_factory: Any = None) -> None:
        self._timeout = timeout
        self._client_factory = client_factory  # tests inject a fake httpx-like client

    def get_tool_descriptors(self) -> list[ToolDescriptor]:
        return [
            ToolDescriptor(
                name="web.search",
                description=("Look up live information on the internet: weather, news, prices, scores, "
                             "facts (target = the question or search terms)"),
                risk_tier=RiskTier.LOW,
                inputs=["target"],
                required_inputs=["target"],
            )
        ]

    def _client(self) -> Any:
        if self._client_factory is not None:
            return self._client_factory()
        import httpx

        return httpx.Client(timeout=self._timeout, headers=_UA, follow_redirects=True)

    # ------------------------------------------------------------------ tool

    def search_tool(self, target: str = "", value: str = "") -> ToolResult:
        query = (target or value).strip()
        if not query:
            raise ToolError("Error: nothing to search for")
        if is_weather_query(query):
            try:
                return self.weather(weather_place(query), query)
            except Exception as e:
                logger.warning("Weather lookup failed (%s); falling back to web search", e)
        results = self.search(query)
        if not results:
            raise ToolError(f"Error: no web results for '{query}' (search service unreachable?)")
        lines = [f"Web results for '{query}':"]
        for i, r in enumerate(results, 1):
            lines.append(f"{i}. {r['title']} — {r['snippet']} ({r['url']})")
        return ToolResult(
            text="\n".join(lines),
            kind=ResultKind.TEXT,
            title=f"Web: {query[:60]}",
            data={"query": query, "results": results, "source": results[0].get("source", "web")},
        )

    # ------------------------------------------------------------------ weather

    def weather(self, place: str, question: str = "") -> ToolResult:
        with self._client() as client:
            r = client.get(f"https://wttr.in/{place}", params={"format": "j1"})
            r.raise_for_status()
            data = r.json()
        now = data["current_condition"][0]
        area = (data.get("nearest_area") or [{}])[0]
        name = ", ".join(x[0]["value"] for x in (area.get("areaName"), area.get("country")) if x) or place or "your area"
        today = (data.get("weather") or [{}])[0]
        hourly = today.get("hourly") or []
        rain = max((int(h.get("chanceofrain", 0) or 0) for h in hourly), default=0)
        desc = now["weatherDesc"][0]["value"].strip()
        text = (
            f"Weather in {name} (live, from wttr.in): {desc}, {now['temp_C']}°C "
            f"(feels like {now['FeelsLikeC']}°C), humidity {now['humidity']}%, wind {now['windspeedKmph']} km/h. "
            f"Today: high {today.get('maxtempC', '?')}°C, low {today.get('mintempC', '?')}°C, "
            f"chance of rain up to {rain}%."
        )
        return ToolResult(
            text=text,
            kind=ResultKind.TEXT,
            title=f"Weather · {name}",
            data={"place": name, "temp_c": now["temp_C"], "description": desc, "rain_chance": rain,
                  "source": "wttr.in", "url": f"https://wttr.in/{place}"},
        )

    # ------------------------------------------------------------------ search

    def search(self, query: str, limit: int = 5) -> list[dict[str, str]]:
        for backend in (self._duckduckgo, self._bing):
            try:
                results = backend(query, limit)
                if results:
                    return results
            except Exception as e:
                logger.warning("%s search failed: %s", backend.__name__.strip("_"), e)
        return []

    def _duckduckgo(self, query: str, limit: int) -> list[dict[str, str]]:
        with self._client() as client:
            page = client.post("https://lite.duckduckgo.com/lite/", data={"q": query}).text
        links = re.findall(r"<a[^>]+href=\"([^\"]+)\"[^>]*class=['\"]result-link['\"][^>]*>(.*?)</a>", page, re.S)
        snippets = re.findall(r"<td class=['\"]result-snippet['\"]>(.*?)</td>", page, re.S)
        out = []
        for i, (url, title) in enumerate(links[:limit]):
            out.append({"title": _clean(title), "url": html.unescape(url),
                        "snippet": _clean(snippets[i]) if i < len(snippets) else "", "source": "duckduckgo"})
        return out

    def _bing(self, query: str, limit: int) -> list[dict[str, str]]:
        with self._client() as client:
            page = client.get("https://www.bing.com/search", params={"q": query, "setlang": "en"}).text
        out = []
        for block in re.findall(r'<li class="b_algo".*?</li>', page, re.S)[:limit]:
            m = re.search(r'<h2[^>]*>\s*<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', block, re.S)
            if not m:
                continue
            snip = re.search(r"<p[^>]*>(.*?)</p>", block, re.S)
            out.append({"title": _clean(m.group(2)), "url": html.unescape(m.group(1)),
                        "snippet": _clean(snip.group(1)) if snip else "", "source": "bing"})
        return out
