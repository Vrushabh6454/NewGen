"""web.fetch — download one web page and return its readable text.

Text types only (HTML, plain text, JSON, XML), ~3 MB max. The main text is
extracted with trafilatura, or a small stdlib tag stripper when trafilatura is
missing or finds nothing. The handler is blocking; run it in a worker thread.
"""

from __future__ import annotations

import html
import logging
import re
from collections.abc import Callable
from html.parser import HTMLParser
from urllib.parse import urlparse

import httpx

from newgen.core.contracts import ResultKind, RiskTier, ToolDescriptor, ToolResult
from newgen.core.tool_registry import ToolError

logger = logging.getLogger(__name__)

MAX_PAGE_BYTES = 3 * 1024 * 1024
MAX_TEXT_CHARS = 12_000

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,text/plain;q=0.8,*/*;q=0.5",
    "Accept-Language": "en-US,en;q=0.9",
}
# Wikimedia (and some others) reject browser-like and anonymous UAs from scripts; its
# robot policy (https://w.wiki/4wJS) wants "client/version (contact URL) library/version".
CLIENT_USER_AGENT = f"NewGen/1.0 (https://github.com/Vrushabh6454/NewGen) httpx/{httpx.__version__}"

_TEXT_TYPES = ("text/", "html", "xml", "json", "javascript")


# ---------------------------------------------------------------------------
# HTML helpers
# ---------------------------------------------------------------------------


def _describe(e: BaseException) -> str:
    return str(e) or type(e).__name__


def _strip_tags(fragment: str) -> str:
    text = re.sub(r"<[^>]+>", " ", fragment or "")
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def page_title(markup: str) -> str:
    m = re.search(r"<title[^>]*>(.*?)</title\s*>", markup, re.IGNORECASE | re.DOTALL)
    return _strip_tags(m.group(1))[:200] if m else ""


class _TextExtractor(HTMLParser):
    """Visible text with line breaks at block elements; skips scripts, styles, nav chrome."""

    SKIP = {
        "script", "style", "noscript", "svg", "template", "head", "iframe", "canvas",
        "nav", "footer",
    }
    BLOCK = {
        "p", "div", "br", "li", "ul", "ol", "tr", "table", "section", "article", "main", "header",
        "h1", "h2", "h3", "h4", "h5", "h6", "pre", "blockquote", "dd", "dt", "hr", "form",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "body":  # </head> is optional in HTML5; the body always ends it
            self._skip_depth = 0
        elif tag in self.SKIP:
            self._skip_depth += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self.BLOCK:  # <br/>, <hr/> — never opens a skipped region
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self.parts.append(data)

    def text(self) -> str:
        lines = (re.sub(r"[ \t\r\f\v]+", " ", ln).strip() for ln in "".join(self.parts).split("\n"))
        return "\n".join(ln for ln in lines if ln)


def simple_extract(markup: str) -> str:
    """Fallback main-text extraction: all visible text, one block per line."""
    parser = _TextExtractor()
    try:
        parser.feed(markup)
        parser.close()
    except Exception as e:  # malformed markup: keep whatever was parsed
        logger.debug("HTML parse stopped early: %s", e)
    return parser.text()


def extract_text(markup: str, url: str = "") -> str:
    """Main text of an HTML page: trafilatura when available, else the simple extractor."""
    try:
        import trafilatura

        text = trafilatura.extract(
            markup, url=url or None, include_links=False, include_tables=True
        )
        if text and text.strip():
            return text.strip()
    except ImportError:
        logger.debug("trafilatura not installed; using the simple extractor")
    except Exception as e:
        logger.debug("trafilatura failed on %s: %s", url, e)
    return simple_extract(markup)


def _charset(content_type: str, head: bytes) -> str:
    m = re.search(r"charset=[\"']?([\w.:-]+)", content_type, re.IGNORECASE)
    if m:
        return m.group(1)
    meta = re.search(rb"<meta[^>]+charset=[\"']?([\w.:-]+)", head[:4096], re.IGNORECASE)
    if meta:
        return meta.group(1).decode("ascii", errors="ignore") or "utf-8"
    return "utf-8"


def _decode(body: bytes, content_type: str) -> str:
    try:
        return body.decode(_charset(content_type, body), errors="replace")
    except LookupError:  # unknown charset name
        return body.decode("utf-8", errors="replace")


def normalize_url(raw: str) -> str:
    url = (raw or "").strip().strip("<>\"'")
    if not url:
        raise ToolError("No URL given (target = the page address).")
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        url = "https://" + url.lstrip("/")
    parsed = urlparse(url)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ToolError(f"Only http(s) pages can be fetched, not {parsed.scheme}:// URLs.")
    if not parsed.netloc:
        raise ToolError(f"'{raw}' is not a valid web address.")
    return url


# ---------------------------------------------------------------------------
# Tool
# ---------------------------------------------------------------------------


class WebFetch:
    """`web.fetch` handler (sync; run it in a worker thread)."""

    def __init__(
        self, timeout: float = 15.0, transport: httpx.BaseTransport | None = None
    ) -> None:
        self.timeout = timeout
        self._transport = transport  # tests inject httpx.MockTransport here

    def get_tool_descriptors(self) -> list[ToolDescriptor]:
        return [
            ToolDescriptor(
                name="web.fetch",
                description=(
                    "Download a web page and return its main readable text (target = the URL). "
                    "Text/HTML/JSON pages only, no PDFs or images; long pages are truncated."
                ),
                risk_tier=RiskTier.LOW,
                inputs=["target"],
                required_inputs=["target"],
                expected_postcondition="page text returned",
            )
        ]

    def handlers(self) -> dict[str, Callable[..., ToolResult]]:
        return {"web.fetch": self.fetch}

    def fetch(self, target: str = "", value: str = "") -> ToolResult:
        """Tool handler for web.fetch."""
        url = normalize_url(target or value)
        status, reason, final_url, content_type, body = self._download(url, BROWSER_HEADERS)
        if status == 403:
            # Some sites refuse browser-like UAs from scripts but accept an honest
            # client UA with contact info. Try that once.
            status, reason, final_url, content_type, body = self._download(
                url, {**BROWSER_HEADERS, "User-Agent": CLIENT_USER_AGENT}
            )
        if status >= 400:
            raise ToolError(f"HTTP {status}{' ' + reason if reason else ''} fetching {final_url}")

        markup = _decode(body, content_type)
        looks_like_html = re.search(r"<(?:html|body|p|div)\b", markup[:5000], re.IGNORECASE)
        is_html = "html" in content_type or (not content_type and looks_like_html is not None)
        if is_html or "xml" in content_type:
            title = page_title(markup)
            text = extract_text(markup, final_url)
        else:  # plain text / JSON: already readable
            title = ""
            text = markup.strip()

        total = len(text)
        truncated = total > MAX_TEXT_CHARS
        if truncated:
            text = (
                text[:MAX_TEXT_CHARS].rstrip()
                + f"\n\n(truncated — showing {MAX_TEXT_CHARS:,} of {total:,} characters)"
            )
        if not text.strip():
            text = "(No readable text found on this page — it may need JavaScript or a login.)"
        return ToolResult(
            kind=ResultKind.WEB,
            title=title or final_url,
            text=text,
            data={"url": final_url, "title": title, "truncated": truncated, "chars": total},
        )

    def _download(self, url: str, headers: dict[str, str]) -> tuple[int, str, str, str, bytes]:
        """GET a text page: (status, reason, final url, content type, body). The body is
        only read for successful responses; non-text and oversized pages raise ToolError."""
        try:
            with httpx.Client(
                timeout=self.timeout, follow_redirects=True, headers=headers,
                transport=self._transport,
            ) as client, client.stream("GET", url) as resp:
                final_url = str(resp.url)
                if resp.status_code >= 400:
                    return resp.status_code, resp.reason_phrase or "", final_url, "", b""
                content_type = resp.headers.get("content-type", "").lower()
                if content_type and not any(t in content_type for t in _TEXT_TYPES):
                    raise ToolError(
                        f"{final_url} is '{content_type.split(';')[0]}', not a web page — "
                        "web.fetch only reads text, HTML or JSON."
                    )
                declared = resp.headers.get("content-length", "")
                if declared.isdigit() and int(declared) > MAX_PAGE_BYTES:
                    raise ToolError(self._too_big(final_url))
                chunks: list[bytes] = []
                size = 0
                for chunk in resp.iter_bytes():
                    size += len(chunk)
                    if size > MAX_PAGE_BYTES:
                        raise ToolError(self._too_big(final_url))
                    chunks.append(chunk)
                body = b"".join(chunks)
                return resp.status_code, resp.reason_phrase or "", final_url, content_type, body
        except httpx.TimeoutException as e:
            raise ToolError(f"Timed out after {self.timeout:.0f} s fetching {url}") from e
        except httpx.HTTPError as e:
            raise ToolError(f"Couldn't fetch {url}: {_describe(e)}") from e

    @staticmethod
    def _too_big(url: str) -> str:
        limit_mb = MAX_PAGE_BYTES // (1024 * 1024)
        return f"{url} is larger than {limit_mb} MB; refusing to download it."
