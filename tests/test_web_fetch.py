"""web.fetch — no network: httpx runs on a MockTransport."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator

import httpx
import pytest

import newgen.executor.web_fetch as wf
from newgen.core.contracts import ResultKind, RiskTier
from newgen.core.tool_registry import ToolError
from newgen.executor.web_fetch import WebFetch, simple_extract

Handler = Callable[[httpx.Request], httpx.Response]


def make_fetch(handler: Handler | None = None) -> tuple[WebFetch, list[httpx.Request]]:
    """WebFetch whose HTTP goes to `handler`; with no handler any request fails the test."""
    seen: list[httpx.Request] = []

    def _handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if handler is None:
            raise AssertionError(f"unexpected HTTP request: {request.url}")
        return handler(request)

    return WebFetch(timeout=5, transport=httpx.MockTransport(_handle)), seen


ARTICLE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Brewing Tea &amp; Coffee</title>
<style>body { color: red }</style><script>var tracking = "SECRET_SCRIPT";</script></head>
<body>
<nav><a href="/">Home</a> | <a href="/about">About</a></nav>
<article>
<h1>How to brew green tea</h1>
<p>Green tea should be brewed with water at about 80 degrees Celsius, never boiling, because
boiling water scorches the leaves and makes the cup bitter and astringent.</p>
<p>Steep the leaves for two to three minutes. Longer steeping extracts more tannins, which also
adds bitterness, so taste the tea after two minutes and decide from there.</p>
<p>Good loose-leaf tea can be steeped two or three times; each infusion tastes different.</p>
</article>
<footer>Copyright 2026</footer>
</body></html>"""


def html_response(body: str, status: int = 200) -> httpx.Response:
    headers = {"content-type": "text/html; charset=utf-8"}
    return httpx.Response(status, headers=headers, content=body.encode("utf-8"))


def offline(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("connection refused", request=request)


def test_extracts_text_and_title() -> None:
    fetch, requests = make_fetch(lambda r: html_response(ARTICLE))
    result = fetch.fetch("https://tea.example/green")
    assert result.kind == ResultKind.WEB
    assert result.title == "Brewing Tea & Coffee"
    assert result.data["url"] == "https://tea.example/green"
    assert result.data["title"] == "Brewing Tea & Coffee"
    assert result.data["truncated"] is False
    assert "80 degrees Celsius" in result.text
    assert "two to three minutes" in result.text
    assert "SECRET_SCRIPT" not in result.text and "color: red" not in result.text
    assert "Mozilla" in requests[0].headers["user-agent"]


def test_adds_https_and_follows_redirects() -> None:
    def site(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/old":
            return httpx.Response(301, headers={"location": "https://tea.example/new"})
        return html_response(ARTICLE)

    fetch, requests = make_fetch(site)
    result = fetch.fetch("tea.example/old")
    assert str(requests[0].url) == "https://tea.example/old"
    assert result.data["url"] == "https://tea.example/new"


def test_long_pages_are_truncated() -> None:
    body = ("word " * 10_000).strip()  # 49,999 characters of plain text
    fetch, _ = make_fetch(
        lambda r: httpx.Response(200, headers={"content-type": "text/plain"}, text=body)
    )
    result = fetch.fetch("https://example.com/big.txt")
    assert result.data["truncated"] is True
    assert result.data["chars"] == len(body)
    note = f"(truncated — showing {wf.MAX_TEXT_CHARS:,} of {len(body):,} characters)"
    assert result.text.endswith(note)
    assert len(result.text) < wf.MAX_TEXT_CHARS + 100
    assert result.title == "https://example.com/big.txt"  # no <title>: falls back to the URL


def test_json_is_returned_as_is() -> None:
    fetch, _ = make_fetch(lambda r: httpx.Response(200, json={"temperature": 21.5}))
    result = fetch.fetch("https://api.example.com/weather")
    assert '"temperature"' in result.text and "21.5" in result.text


def test_http_error_raises_with_status() -> None:
    fetch, _ = make_fetch(lambda r: httpx.Response(404))
    with pytest.raises(ToolError, match="HTTP 404"):
        fetch.fetch("https://example.com/missing")


def test_403_is_retried_once_with_client_user_agent() -> None:
    def picky(request: httpx.Request) -> httpx.Response:
        if "Mozilla" in request.headers["user-agent"]:
            return httpx.Response(403, text="Please respect our robot policy")
        return html_response(ARTICLE)

    fetch, requests = make_fetch(picky)
    result = fetch.fetch("https://wiki.example/Tea")
    assert len(requests) == 2
    assert requests[1].headers["user-agent"] == wf.CLIENT_USER_AGENT
    assert "NewGen" in wf.CLIENT_USER_AGENT
    assert result.title == "Brewing Tea & Coffee"


def test_403_twice_raises() -> None:
    fetch, requests = make_fetch(lambda r: httpx.Response(403))
    with pytest.raises(ToolError, match="HTTP 403"):
        fetch.fetch("https://example.com/private")
    assert len(requests) == 2


def test_non_text_content_is_refused() -> None:
    pdf = httpx.Response(200, headers={"content-type": "application/pdf"}, content=b"%PDF-1.7")
    fetch, _ = make_fetch(lambda r: pdf)
    with pytest.raises(ToolError, match="application/pdf.*not a web page"):
        fetch.fetch("https://example.com/report.pdf")


def test_declared_oversized_body_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wf, "MAX_PAGE_BYTES", 1000)
    fetch, _ = make_fetch(lambda r: html_response("<p>" + "x" * 5000 + "</p>"))
    with pytest.raises(ToolError, match="larger than"):
        fetch.fetch("https://example.com/huge")


def test_streamed_oversized_body_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wf, "MAX_PAGE_BYTES", 1000)

    def chunks() -> Iterator[bytes]:
        for _ in range(10):
            yield b"x" * 500

    # An iterator body has no Content-Length, so the limit is enforced while reading.
    fetch, _ = make_fetch(
        lambda r: httpx.Response(200, headers={"content-type": "text/plain"}, content=chunks())
    )
    with pytest.raises(ToolError, match="larger than"):
        fetch.fetch("https://example.com/stream")


def test_network_error_raises() -> None:
    fetch, _ = make_fetch(offline)
    with pytest.raises(ToolError, match="Couldn't fetch https://example.com/: connection refused"):
        fetch.fetch("example.com/")


@pytest.mark.parametrize("url", ["file:///C:/Windows/win.ini", "ftp://example.com/x", ""])
def test_bad_urls_are_rejected_without_a_request(url: str) -> None:
    fetch, requests = make_fetch()
    with pytest.raises(ToolError):
        fetch.fetch(url)
    assert requests == []


def test_simple_extractor_used_without_trafilatura(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "trafilatura", None)  # import now raises ImportError
    fetch, _ = make_fetch(lambda r: html_response(ARTICLE))
    result = fetch.fetch("https://tea.example/green")
    assert "How to brew green tea" in result.text
    assert "80 degrees Celsius" in result.text
    assert "SECRET_SCRIPT" not in result.text
    assert "Copyright 2026" not in result.text  # footer / nav chrome skipped


def test_page_without_text() -> None:
    page = (
        "<html><head><title>App</title></head><body>"
        "<div id='root'></div><script>x()</script></body></html>"
    )
    fetch, _ = make_fetch(lambda r: html_response(page))
    result = fetch.fetch("https://spa.example")
    assert result.title == "App"
    assert "No readable text" in result.text


def test_simple_extract_blocks_and_unclosed_head() -> None:
    html = "<html><head><title>T</title><body><h2>Heading</h2><p>One &amp; two</p>text<br>more"
    assert simple_extract(html) == "Heading\nOne & two\ntext\nmore"


def test_descriptor_and_handlers() -> None:
    fetch = WebFetch()
    [desc] = fetch.get_tool_descriptors()
    assert desc.name == "web.fetch"
    assert desc.risk_tier == RiskTier.LOW and not desc.requires_confirmation
    assert desc.inputs == ["target"] and desc.required_inputs == ["target"]
    assert fetch.handlers() == {"web.fetch": fetch.fetch}
