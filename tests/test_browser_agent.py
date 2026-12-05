"""Browser agent against a local test site (headless Chromium, temp profile)."""

from __future__ import annotations

import functools
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

import pytest

from newgen.core.contracts import RiskTier
from newgen.core.tool_registry import ToolError

pytest.importorskip("playwright")
from newgen.executor.browser_agent import BrowserAgent, format_item  # noqa: E402

SITE = Path(__file__).parent / "fixtures" / "browser_site"


class _Handler(SimpleHTTPRequestHandler):
    posts: list[dict[str, list[str]]] = []

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        _Handler.posts.append(parse_qs(self.rfile.read(length).decode()))
        body = b"<!doctype html><title>Thanks</title><h1>Thanks for signing up</h1>"
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture(scope="module")
def site():
    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Handler, directory=str(SITE)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


@pytest.fixture
async def browser(tmp_path):
    agent = BrowserAgent(profile_dir=tmp_path / "profile", channel=None, headless=True, idle_seconds=0)
    try:
        await agent._ensure()
    except ToolError as e:
        pytest.skip(f"Playwright's Chromium isn't installed: {e}")
    yield agent
    await agent.close()


def ref_of(text: str, needle: str) -> str:
    line = next(ln for ln in text.splitlines() if needle in ln)
    return line.split("]", 1)[0].lstrip("[")


# ------------------------------------------------------------------ reading


async def test_navigate_lists_controls_with_ids(browser, site):
    result = await browser.navigate(f"{site}/index.html")
    text = result.text
    assert text.splitlines()[0].startswith("[page] Test home · http://127.0.0.1")
    assert "# Test home" in text
    assert '] searchbox "Search the site"' in text
    assert '] button "Search" submits search' in text
    assert '] link "Sign-up form" → /form.html' in text
    assert result.data["title"] == "Test home"


async def test_ids_are_stable_between_reads(browser, site):
    first = (await browser.navigate(f"{site}/index.html")).text
    again = await browser.read_page()
    assert ref_of(first, "Delete account") == ref_of(again, "Delete account")


async def test_click_by_id_reports_the_new_page(browser, site):
    text = (await browser.navigate(f"{site}/index.html")).text
    report = await browser.click(ref_of(text, '"Sign-up form"'))
    assert report.startswith('Clicked "Sign-up form".')
    assert "Now on: Sign up" in report
    assert 'textbox "Full name" required' in report


async def test_click_by_text_falls_back(browser, site):
    await browser.navigate(f"{site}/index.html")
    report = await browser.click("Setup wizard")
    assert "Now on: Wizard" in report


async def test_page_change_without_navigation_is_reported(browser, site):
    text = (await browser.navigate(f"{site}/wizard.html")).text
    report = await browser.click(ref_of(text, '"Next"'))
    assert "Now on" not in report  # same URL
    assert "# Step 2 of 3" in report and '"Continue"' in report  # but the controls changed


async def test_stale_id_is_explained(browser, site):
    text = (await browser.navigate(f"{site}/wizard.html")).text
    next_ref = ref_of(text, '"Next"')
    await browser.click(next_ref)
    with pytest.raises(ToolError, match="no longer on the page"):
        await browser.click(next_ref)


async def test_new_tab_is_followed_and_listed(browser, site):
    text = (await browser.navigate(f"{site}/index.html")).text
    report = await browser.click(ref_of(text, "Form in a new tab"))
    assert "A new tab opened" in report
    tabs = await browser.tabs()
    assert "2. Sign up" in tabs and "(active)" in tabs.splitlines()[1]
    back = await browser.switch_tab("1")
    assert back.startswith("[page] Test home")


# ------------------------------------------------------------------ forms


async def test_fill_form_previews_and_refuses_sensitive_fields(browser, site):
    text = (await browser.navigate(f"{site}/form.html")).text
    preview = await browser.fill_form(
        '{"%s": "Asha Rao", "Email": "asha@example.com", "Country": "India", "I accept the terms": true, '
        '"Password": "hunter2", "Card number": "4111111111111111", "Nickname": "x"}' % ref_of(text, "Full name"))
    assert preview.startswith("Filled (preview, nothing was sent):")
    assert '"Full name" = "Asha Rao"' in preview
    assert '"Country" = "India"' in preview
    assert '"I accept the terms" = "ticked"' in preview
    assert "Password: not filled (sensitive" in preview
    assert "Card number: not filled (sensitive" in preview
    assert "Nickname: No element matches" in preview
    assert "call browser_submit with" in preview and '"Create account"' in preview
    assert _Handler.posts == [] or all("name" not in p for p in _Handler.posts)
    page = await browser.read_page()
    assert '"Password" type=password' in page and "value=" not in next(
        ln for ln in page.splitlines() if '"Password"' in ln)


async def test_submit_sends_the_form(browser, site):
    _Handler.posts.clear()
    text = (await browser.navigate(f"{site}/form.html")).text
    await browser.fill_form('{"Full name": "Asha Rao", "Email": "asha@example.com", "Country": "India", '
                            '"I accept the terms": true}')
    report = await browser.submit(ref_of(text, '"Create account"'))
    assert "Now on: Thanks" in report
    assert _Handler.posts[-1]["name"] == ["Asha Rao"] and _Handler.posts[-1]["country"] == ["in"]


async def test_invalid_field_is_reported(browser, site):
    text = (await browser.navigate(f"{site}/form.html")).text
    preview = await browser.fill_form('{"Email": "not-an-email"}')
    assert "Fields with problems:" in preview and '"Email"' in preview
    assert "Required fields still empty:" in preview
    assert ref_of(text, '"Email"')


async def test_typing_a_password_is_refused(browser, site):
    text = (await browser.navigate(f"{site}/form.html")).text
    with pytest.raises(ToolError, match="never types"):
        await browser.type_text(ref_of(text, '"Password"'), "hunter2")
    with pytest.raises(ToolError, match="never types"):
        await browser.type_text("Card number", "4111")


async def test_type_select_check_one_by_one(browser, site):
    text = (await browser.navigate(f"{site}/form.html")).text
    assert (await browser.type_text("Full name", "Asha")).startswith('Typed into "Full name"')
    assert "Chose \"USA\"" in await browser.select(ref_of(text, '"Country"'), "USA")
    assert (await browser.check("I accept the terms", "true")).startswith('Ticked "I accept the terms"')
    page = await browser.read_page()
    assert 'value="Asha"' in page and 'value="USA"' in page and "terms\" required checked" in page


# ------------------------------------------------------------------ safety rules


async def test_risk_rules(browser, site):
    text = (await browser.navigate(f"{site}/index.html")).text
    assert browser.risk("browser.click", ref_of(text, "Delete account"))[0] == RiskTier.HIGH
    assert browser.risk("browser.click", ref_of(text, '"Search"')) is None  # search forms are fine
    assert browser.risk("browser.click", ref_of(text, "Sign-up form")) is None
    await browser.type_text(ref_of(text, "Search the site"), "notebook")
    assert browser.risk("browser.press", "Enter") is None  # Enter in a search box

    text = (await browser.navigate(f"{site}/form.html")).text
    tier, reason = browser.risk("browser.click", ref_of(text, "Create account"))
    assert tier == RiskTier.HIGH and "sends a form" in reason
    await browser.type_text("Full name", "Asha")
    assert browser.risk("browser.press", "Enter")[0] == RiskTier.HIGH

    await browser.check("I accept the terms", "true")  # focus on a checkbox: Enter still sends the form
    assert browser.risk("browser.press", "Enter")[0] == RiskTier.HIGH
    assert browser.risk("browser.press", "space")[0] == RiskTier.HIGH
    assert browser.risk("browser.press", "Tab") is None

    text = (await browser.navigate(f"{site}/shop.html")).text
    assert '"Place order" (payment button: you can\'t click it' in text
    tier, reason = browser.risk("browser.click", ref_of(text, "Place order"))
    assert tier == RiskTier.CRITICAL and "Payments stay manual" in reason
    assert browser.risk("browser.submit", ref_of(text, "Place order"))[0] == RiskTier.CRITICAL
    assert browser.risk("browser.click", "Buy now")[0] == RiskTier.CRITICAL  # by text, too
    assert browser.risk("browser.click", ref_of(text, "Continue shopping")) is None
    assert browser.risk("browser.click", ref_of(text, "Donate to charity")) is None  # a link only navigates
    assert browser.risk("browser.click", ref_of(text, "Delete my data"))[0] == RiskTier.HIGH
    assert browser.risk("browser.click", ref_of(text, "Apply coupon"))[0] == RiskTier.HIGH


async def test_approval_details_list_the_filled_fields(browser, site):
    text = (await browser.navigate(f"{site}/form.html")).text
    await browser.fill_form('{"Full name": "Asha Rao", "Country": "India"}')
    reason, details = browser.approval_details("browser.submit", ref_of(text, "Create account"))
    assert reason == "Sends the form to the website."
    assert details["site"].startswith("127.0.0.1") and details["element"] == "Create account"
    assert details["fields"] == "Full name: Asha Rao\nCountry: India"
    assert details["command"] == "Site: " + details["site"] + "\nButton: Create account\n\n" + details["fields"]


# ------------------------------------------------------------------ profile


async def test_profile_keeps_cookies_between_launches(tmp_path, site):
    profile = tmp_path / "profile"
    first = BrowserAgent(profile_dir=profile, channel=None, headless=True, idle_seconds=0)
    await first.navigate(f"{site}/index.html")
    await first.page.evaluate("document.cookie = 'session=abc123; max-age=86400; path=/'")
    await first.close()
    second = BrowserAgent(profile_dir=profile, channel=None, headless=True, idle_seconds=0)
    try:
        await second.navigate(f"{site}/index.html")
        assert "session=abc123" in await second.page.evaluate("document.cookie")
    finally:
        await second.close()


def test_format_item_masks_nothing_it_was_not_given():
    line = format_item({"ref": "e4", "role": "textbox", "name": "Password", "type": "password",
                        "sensitive": True, "value": "(filled)"})
    assert line == '[e4] textbox "Password" type=password value="(filled)" (sensitive: only the user types this)'


# ------------------------------------------------------------------ through the kernel


@pytest.fixture
def browser_kernel(make_kernel, tmp_path):
    from newgen.core.contracts import ConfirmationResult
    from tests.test_agent_loop import FakeChat

    requests: list = []
    answers: list[bool] = []

    async def confirm(request):
        requests.append(request)
        return ConfirmationResult(allowed=answers.pop(0) if answers else False)

    def _make(script):
        kernel = make_kernel(confirm=confirm)
        agent = kernel._browser_executor
        agent.profile_dir, agent.channel, agent.headless, agent.idle_seconds = tmp_path / "bp", None, True, 0
        model = FakeChat(script)
        kernel.configure_chat_models(local=model)
        return kernel, model, requests, answers

    yield _make


async def _close(kernel):
    await kernel._browser_executor.close()


async def test_submit_asks_first_and_deny_sends_nothing(browser_kernel, site):
    from tests.test_agent_loop import call, tool_messages

    _Handler.posts.clear()
    kernel, model, requests, answers = browser_kernel([
        [call("browser_navigate", url=f"{site}/form.html")],
        [call("browser_fill_form", fields={"e1": "Asha Rao", "e3": "India", "e4": True})],
        [call("browser_submit", button="e7")],
        "I didn't send it.",
    ])
    answers.append(False)
    try:
        await kernel.process("sign me up on the test form as Asha Rao from India")
        assert len(requests) == 1
        req = requests[0]
        assert req.action == "browser.submit" and not req.allow_session
        assert req.details["fields"] == "Full name: Asha Rao\nCountry: India\nI accept the terms: ticked"
        assert _Handler.posts == []
        assert "denied" in tool_messages(model)[-1]
    finally:
        await _close(kernel)


async def test_approved_submit_is_sent(browser_kernel, site):
    from tests.test_agent_loop import call

    _Handler.posts.clear()
    kernel, model, requests, answers = browser_kernel([
        [call("browser_navigate", url=f"{site}/form.html")],
        [call("browser_fill_form", fields={"Full name": "Asha Rao", "Email": "asha@example.com", "e4": True})],
        [call("browser_submit", button="e7")],
        "Done, you're signed up.",
    ])
    answers.append(True)
    try:
        await kernel.process("sign me up")
        assert _Handler.posts and _Handler.posts[-1]["email"] == ["asha@example.com"]
    finally:
        await _close(kernel)


async def test_payment_click_is_blocked_without_asking(browser_kernel, site):
    from tests.test_agent_loop import call, tool_messages

    kernel, model, requests, _ = browser_kernel([
        [call("browser_navigate", url=f"{site}/shop.html")],
        [call("browser_click", element="Place order")],
        "Please click Place order yourself.",
    ])
    try:
        await kernel.process("order the notebook")
        assert requests == []  # not even an approval card
        last = tool_messages(model)[-1]
        assert "Blocked" in last and "Payments stay manual" in last
        assert await kernel._browser_executor.page.title() == "Checkout"  # not "Ordered"
    finally:
        await _close(kernel)


async def test_risky_click_asks_without_session_option(browser_kernel, site):
    from tests.test_agent_loop import call

    kernel, model, requests, answers = browser_kernel([
        [call("browser_navigate", url=f"{site}/index.html")],
        [call("browser_click", element="Delete account")],
        "Deleted.",
    ])
    answers.append(True)
    try:
        await kernel.process("delete my account on the test site")
        assert len(requests) == 1 and requests[0].action == "browser.click"
        assert requests[0].allow_session is False and "Delete account" in requests[0].reason
        assert "Deleted" in await kernel._browser_executor.page.inner_text("#msg")
    finally:
        await _close(kernel)


async def test_enter_after_ticking_a_box_asks_first(browser_kernel, site):
    from tests.test_agent_loop import call

    _Handler.posts.clear()
    kernel, model, requests, answers = browser_kernel([
        [call("browser_navigate", url=f"{site}/form.html")],
        [call("browser_type", field="e1", text="Asha Rao")],
        [call("browser_type", field="e2", text="asha@example.com")],
        [call("browser_check", field="e4", checked=True)],
        [call("browser_press", key="enter")],
        "Not sent.",
    ])
    answers.append(False)
    try:
        await kernel.process("fill the form and send it")
        assert [r.action for r in requests] == ["browser.press"]
        assert 'Action: Enter key on "I accept the terms"' in requests[0].details["command"]
        assert "Full name: Asha Rao\nEmail: asha@example.com\nI accept the terms: ticked" in requests[0].details["command"]
        assert requests[0].allow_session is False
        assert _Handler.posts == []
    finally:
        await _close(kernel)


# ------------------------------------------------------------------ robustness (B5)


async def test_cookie_banner_buttons_are_marked(browser, site):
    text = (await browser.navigate(f"{site}/banner.html")).text
    assert '] button "Reject all" (cookie banner)' in text
    report = await browser.click(ref_of(text, "Reject all"))
    assert "cookie banner" not in report


async def test_download_goes_to_downloads(browser, site, tmp_path):
    browser.downloads_dir = tmp_path / "Downloads"
    text = (await browser.navigate(f"{site}/banner.html")).text
    report = await browser.click(ref_of(text, "Download the report"))
    saved = tmp_path / "Downloads" / "report.csv"
    assert f"Downloaded: {saved}" in report
    assert saved.read_text().startswith("name,amount")
    report = await browser.click(ref_of(text, "Download the report"))
    assert "report (1).csv" in report  # never overwrites


def test_https_first():
    from newgen.executor.browser_agent import https_first

    assert https_first("http://example.com/a?b=1") == "https://example.com/a?b=1"
    assert https_first("http://127.0.0.1:8000/x") == "http://127.0.0.1:8000/x"
    assert https_first("http://192.168.1.5/") == "http://192.168.1.5/"
    assert https_first("https://x.com") == "https://x.com"


async def test_saved_sites_and_sign_out(tmp_path, site):
    from newgen.executor.browser_agent import saved_sign_in_sites

    profile = tmp_path / "profile"
    agent = BrowserAgent(profile_dir=profile, channel=None, headless=True, idle_seconds=0)
    await agent.navigate(f"{site}/index.html")
    await agent.page.evaluate("document.cookie = 'session=abc; max-age=86400; path=/'")
    await agent.close()
    assert saved_sign_in_sites(profile) == ["127.0.0.1"]
    await agent.clear_data()
    assert not profile.exists() and saved_sign_in_sites(profile) == []


async def test_highlight_hook_reports_the_element_box(browser, site):
    seen = []
    browser.on_target = lambda box, action: seen.append((box.label, action, box.w > 0, box.h > 0, box.source))
    browser.highlight_delay = 0
    text = (await browser.navigate(f"{site}/form.html")).text
    browser.headless = False  # pretend the window is visible (the hook is skipped when headless)
    await browser.type_text("Full name", "Asha")
    await browser.click(ref_of(text, "Create account"))
    assert seen == [("Full name", "type", True, True, "browser"), ("Create account", "click", True, True, "browser")]


async def test_youtube_style_combobox_search_needs_no_approval(browser, site):
    text = (await browser.navigate(f"{site}/video.html")).text
    await browser.type_text(ref_of(text, 'combobox "Search"'), "doomsday trailer")
    assert browser.risk("browser.press", "Enter") is None
    await browser.type_text("Add a comment", "nice")
    assert browser.risk("browser.press", "Enter")[0] == RiskTier.HIGH  # a comment box still asks
