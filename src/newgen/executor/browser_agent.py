"""The agent's browser: a persistent profile, numbered element ids, forms with approval.

* **Stays signed in.** One NewGen-only profile (~/.newgen/browser/profile) in Microsoft Edge,
  or Playwright's bundled Chromium if Edge is missing. The user's own browser profile is never
  touched. The window stays open between tasks and closes after 15 idle minutes.
* **Acts on structure.** `read_page` lists the page's controls with short ids:
      [page] Sign up · example.com/register
      [e3] textbox "Full name" required
      [e7] button "Create account" submits form
  `click` / `type` / `select` / `check` take an id (or visible text as a fallback), and every
  action reports what changed, so the model rarely needs to re-read the page.
* **Safe with forms.** `fill_form` fills several fields and returns a preview; nothing is sent.
  `submit` is HIGH risk (approval card, never "allow for session"). Fields for passwords,
  card numbers, security codes and one-time codes are never filled: the user types those.
* **Tool-boundary rules** (`risk()`, checked by the kernel before a call runs): clicking a
  button that pays, buys or places an order is blocked, since payments stay manual. Clicking
  one that sends, posts, deletes, confirms or submits a form needs approval.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable
from urllib.parse import urlparse

from newgen.core.contracts import ResultKind, RiskTier, ToolDescriptor, ToolResult
from newgen.core.tool_registry import ToolError

if TYPE_CHECKING:
    from playwright.async_api import BrowserContext, Locator, Page

logger = logging.getLogger(__name__)

PROFILE_DIR = Path.home() / ".newgen" / "browser" / "profile"
IDLE_CLOSE_SECONDS = 15 * 60
PAGE_ITEMS = 40            # controls per read_page page
REPORT_ITEMS = 25          # controls shown after an action that changed the page
TEXT_LIMIT = 15_000
ACTION_TIMEOUT_MS = 5_000

PLAYWRIGHT_MISSING = (
    "Browser tools need Playwright, which isn't installed in this Python environment. "
    "Run NewGen from the project's .venv, or install it: pip install playwright && playwright install chromium"
)

# Button names that pay or order: blocked. Payments stay manual (the user clicks them).
PAYMENT = re.compile(
    r"\b(pay|buy|purchase|place\s+(?:your\s+|the\s+)?order|complete\s+(?:your\s+|the\s+)?(?:order|purchase|payment)"
    r"|confirm\s+(?:and\s+pay|(?:your\s+|the\s+)?(?:order|purchase|payment))|donate|checkout\s+now)\b", re.I)
# Button names that send, publish or change something for the user: approval needed.
CONSEQUENTIAL = re.compile(
    r"\b(send|post|publish|tweet|share|reply|delete|remove|erase|submit|confirm|transfer|unsubscribe"
    r"|cancel\s+(?:my\s+|your\s+)?(?:subscription|account|order|booking)|sign\s+up|create\s+(?:an?\s+)?account"
    r"|register|apply|book|reserve)\b", re.I)
DESTRUCTIVE = re.compile(
    r"\b(delete|remove|erase|unsubscribe|cancel\s+(?:my\s+|your\s+)?(?:subscription|account|order|booking))\b", re.I)
SENSITIVE_NAME = re.compile(
    r"(password|passcode|passwort|card\s*number|credit\s*card|debit\s*card|card\s*no|cvv|cvc|csc|security\s*code"
    r"|one[-\s]?time|otp|verification\s*code|\bpin\b|iban|routing\s*number|account\s*number)", re.I)
_REF = re.compile(r"^\[?(e\d+)\]?$")
_CSS_HINT = re.compile(r"^[#.\[]|[>=~:]|^\w+\[")
KEYS = ("Enter", "Escape", "Tab", "PageDown", "PageUp", "ArrowDown", "ArrowUp", "Space")

_SNAPSHOT_JS = r"""
(opts) => {
  const clean = s => (s || '').replace(/\s+/g, ' ').trim();
  if (!window.__ngRefs) window.__ngRefs = 0;
  const SEL = 'a[href],button,input:not([type=hidden]),select,textarea,summary,[contenteditable="true"],'
    + '[role=button],[role=link],[role=checkbox],[role=radio],[role=tab],[role=menuitem],[role=switch],'
    + '[role=combobox],[role=textbox],[role=searchbox],[role=option],[role=dialog],[role=alertdialog],'
    + '[role=alert],h1,h2,h3,dialog[open]';
  const SENS_AC = /^(cc-|one-time-code|current-password|new-password)/;
  const BANNER = '[id*=cookie i],[class*=cookie i],[id*=consent i],[class*=consent i],[aria-label*=cookie i],'
    + '[aria-label*=consent i],[id*=gdpr i],[class*=gdpr i]';
  const SENS_TXT = new RegExp(opts.sensitive, 'i');
  const roleOf = el => {
    const r = el.getAttribute('role'); if (r) return r;
    const t = el.tagName.toLowerCase();
    if (t === 'a') return 'link';
    if (t === 'button' || t === 'summary') return 'button';
    if (t === 'select') return el.multiple ? 'listbox' : 'combobox';
    if (t === 'textarea') return 'textbox';
    if (/^h[1-3]$/.test(t)) return 'heading';
    if (t === 'dialog') return 'dialog';
    if (t === 'input') {
      const ty = (el.type || 'text').toLowerCase();
      if (ty === 'checkbox') return 'checkbox';
      if (ty === 'radio') return 'radio';
      if (['submit', 'button', 'reset', 'image'].includes(ty)) return 'button';
      if (ty === 'range') return 'slider';
      if (ty === 'search') return 'searchbox';
      return 'textbox';
    }
    if (el.isContentEditable) return 'textbox';
    return t;
  };
  const FIELD = ['textbox', 'searchbox', 'combobox', 'listbox', 'slider', 'checkbox', 'radio', 'switch'];
  const nameOf = (el, role) => {
    let n = el.getAttribute('aria-label');
    const by = el.getAttribute('aria-labelledby');
    if (!n && by) n = by.split(/\s+/).map(id => { const x = document.getElementById(id); return x ? x.innerText : ''; }).join(' ');
    if (!n && el.labels && el.labels.length) n = Array.from(el.labels).map(l => l.innerText).join(' ');
    if (!n && FIELD.includes(role)) n = el.getAttribute('placeholder') || el.getAttribute('title') || el.getAttribute('name');
    if (!n && el.tagName === 'INPUT' && ['submit', 'button', 'reset'].includes(el.type)) n = el.value || el.type;
    if (!n && el.tagName === 'INPUT' && el.type === 'image') n = el.alt;
    if (!n && !FIELD.includes(role)) n = el.innerText || el.textContent;
    if (!n) { const img = el.querySelector && el.querySelector('img[alt]'); if (img) n = img.alt; }
    if (!n) n = el.getAttribute('title') || '';
    return clean(n).slice(0, 80);
  };
  const shown = el => {
    const r = el.getBoundingClientRect();
    if (r.width === 0 && r.height === 0) return false;
    const st = getComputedStyle(el);
    if (st.visibility === 'hidden' || st.display === 'none') return false;
    // Custom checkboxes hide the real input with opacity 0 but keep it usable.
    if (st.opacity === '0' && !['checkbox', 'radio'].includes((el.type || '').toLowerCase())) return false;
    return true;
  };
  const isSearchForm = f => !!f && (f.getAttribute('role') === 'search'
    || !!f.querySelector('input[type=search],[role=searchbox]')
    || /search|query|\bq\b/i.test((f.getAttribute('action') || '') + ' ' + (f.id || '') + ' ' + (f.className || '')));
  const items = [];
  const seen = new Set();
  for (const el of document.querySelectorAll(SEL)) {
    const role = roleOf(el);
    const passive = ['heading', 'dialog', 'alertdialog', 'alert'].includes(role);
    if (!shown(el)) continue;
    if (!passive && el.parentElement && el.parentElement.closest('a[href],button') && el.tagName !== 'INPUT') continue;
    const r = el.getBoundingClientRect();
    const inView = r.bottom > 0 && r.top < window.innerHeight;
    if (opts.viewportOnly && !inView) continue;
    const it = { role, name: nameOf(el, role), inView };
    if (passive) {
      if (role === 'heading') it.level = Number(el.tagName[1]) || 2;
      if (role === 'alert') it.name = clean(el.innerText).slice(0, 160);
      if (role === 'dialog' || role === 'alertdialog') {
        const h = el.querySelector('h1,h2,h3,[role=heading]');
        it.name = clean(el.getAttribute('aria-label') || (h ? h.innerText : '') || el.innerText).slice(0, 80);
      }
      if (!it.name || seen.has(role + it.name)) continue;
      seen.add(role + it.name);
      items.push(it);
      continue;
    }
    if (!el.dataset.ngRef) el.dataset.ngRef = 'e' + (++window.__ngRefs);
    it.ref = el.dataset.ngRef;
    const tag = el.tagName.toLowerCase();
    const type = (el.type || '').toLowerCase();
    if (tag === 'input' && !['text', 'checkbox', 'radio', 'submit', 'button', 'search'].includes(type)) it.type = type;
    if (el.required || el.getAttribute('aria-required') === 'true') it.required = true;
    if (el.disabled || el.getAttribute('aria-disabled') === 'true') it.disabled = true;
    if (['checkbox', 'radio', 'switch'].includes(role)) it.checked = !!el.checked || el.getAttribute('aria-checked') === 'true';
    const ac = (el.getAttribute('autocomplete') || '').toLowerCase();
    const label = it.name + ' ' + (el.name || '') + ' ' + (el.id || '');
    if (type === 'password' || SENS_AC.test(ac) || (['textbox', 'combobox'].includes(role) && SENS_TXT.test(label))) it.sensitive = true;
    if (role === 'textbox' || role === 'searchbox') {
      const v = el.isContentEditable ? el.innerText : el.value;
      if (v) it.value = it.sensitive ? '(filled)' : clean(v).slice(0, 80);
    }
    if (tag === 'select') {
      it.options = Array.from(el.options).slice(0, 12).map(o => clean(o.text));
      if (el.options.length > 12) it.more_options = el.options.length - 12;
      const sel = el.options[el.selectedIndex];
      if (sel && sel.value !== '') it.value = clean(sel.text);  // a "Choose…" placeholder isn't a choice
    }
    if (tag === 'a') {
      try { const u = new URL(el.href); it.href = (u.host === location.host ? '' : u.host) + u.pathname.slice(0, 50); } catch (e) {}
    }
    const form = el.form || el.closest('form');
    if (role === 'button' && form && (tag === 'button' ? (type || 'submit') === 'submit' : ['submit', 'image'].includes(type))) {
      it.submits = true;
      if (isSearchForm(form)) it.search = true;
    }
    // Search fields: searchbox role, a search form, or a text/combobox field named like a search
    // (YouTube's box is role=combobox, name=search_query).
    const fieldName = ((el.name || '') + ' ' + (el.id || '') + ' ' + (el.getAttribute('placeholder') || '') + ' '
      + (el.getAttribute('aria-label') || '')).toLowerCase();
    if (role === 'searchbox' || (['textbox', 'combobox'].includes(role)
        && (isSearchForm(form) || /search|query|\bq\b/.test(fieldName)))) it.search = true;
    if (role === 'button' && el.closest(BANNER)) it.banner = true;
    if (el.getAttribute('aria-invalid') === 'true' || (el.willValidate && el.value && !el.checkValidity())) {
      it.invalid = clean(el.validationMessage || 'invalid').slice(0, 120);
    }
    items.push(it);
  }
  return { title: document.title, url: location.href, items,
           focused: document.activeElement && document.activeElement.dataset ? (document.activeElement.dataset.ngRef || '') : '' };
}
"""

_SETTLE_JS = r"""
() => new Promise(resolve => {
  let quiet;
  const done = () => { obs.disconnect(); resolve(true); };
  const obs = new MutationObserver(() => { clearTimeout(quiet); quiet = setTimeout(done, 400); });
  obs.observe(document, { subtree: true, childList: true, attributes: true, characterData: true });
  quiet = setTimeout(done, 400);
  setTimeout(done, 3000);
})
"""


def format_item(it: dict[str, Any]) -> str:
    role, name = it.get("role", ""), it.get("name", "")
    if role == "heading":
        return "#" * int(it.get("level") or 2) + " " + name
    if role in ("dialog", "alertdialog"):
        return f'[{role}] "{name}"'
    if role == "alert":
        return f'[alert] "{name}"'
    parts = [f"[{it.get('ref')}] {role}"]
    if name:
        parts.append(json.dumps(name, ensure_ascii=False))
    if it.get("type"):
        parts.append(f"type={it['type']}")
    if it.get("required"):
        parts.append("required")
    if it.get("disabled"):
        parts.append("disabled")
    if "checked" in it:
        parts.append("checked" if it["checked"] else "unchecked")
    if it.get("options"):
        more = f" (+{it['more_options']} more)" if it.get("more_options") else ""
        parts.append("options: " + ", ".join(it["options"]) + more)
    if it.get("value"):
        parts.append("value=" + json.dumps(it["value"], ensure_ascii=False))
    if it.get("href"):
        parts.append(f"→ {it['href']}")
    if it.get("submits"):
        parts.append("submits search" if it.get("search") else "submits form")
    if role == "button" and PAYMENT.search(name):
        parts.append("(payment button: you can't click it; tell the user it's ready for them to click)")
    if it.get("banner"):
        parts.append("(cookie banner)")
    if it.get("sensitive"):
        parts.append("(sensitive: only the user types this)")
    if it.get("invalid"):
        parts.append("invalid: " + json.dumps(it["invalid"], ensure_ascii=False))
    return " ".join(parts)


def _host(url: str) -> str:
    return urlparse(url).netloc or url


_LOCAL_HOST = re.compile(r"^(localhost|127\.\d+\.\d+\.\d+|10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+"
                         r"|172\.(1[6-9]|2\d|3[01])\.\d+\.\d+|::1|\[::1\])$", re.I)


def https_first(url: str) -> str:
    """Internet pages over https; plain http stays only for this PC and the local network."""
    parsed = urlparse(url)
    if parsed.scheme.lower() == "http" and not _LOCAL_HOST.match(parsed.hostname or ""):
        return "https://" + url.split("://", 1)[1]
    return url


def saved_sign_in_sites(profile_dir: Path) -> list[str]:
    """Sites with cookies in the NewGen browser profile (names only; values stay encrypted)."""
    import shutil
    import sqlite3
    import tempfile

    for rel in ("Default/Network/Cookies", "Default/Cookies"):
        db = profile_dir / rel
        if not db.exists():
            continue
        try:
            with tempfile.TemporaryDirectory() as tmp:  # the browser may hold the file open
                copy = Path(tmp) / "Cookies"
                shutil.copyfile(db, copy)
                conn = sqlite3.connect(copy)
                try:
                    hosts = {h.lstrip(".") for (h,) in conn.execute("SELECT DISTINCT host_key FROM cookies")}
                finally:
                    conn.close()
        except Exception as e:
            logger.debug("Couldn't read browser cookies: %s", e)
            return []
        sites = {".".join(h.split(".")[-2:]) if not _LOCAL_HOST.match(h) else h for h in hosts if h}
        return sorted(sites)
    return []


class BrowserAgent:
    """Browser tools for the agent (and the plan pipeline: same tool names as before)."""

    def __init__(self, profile_dir: Path | None = None, channel: str | None = "msedge", headless: bool = False,
                 idle_seconds: float = IDLE_CLOSE_SECONDS) -> None:
        self.profile_dir = Path(profile_dir) if profile_dir else PROFILE_DIR
        self.channel = channel
        self.headless = headless
        self.idle_seconds = idle_seconds
        self.playwright: Any = None
        self.context: BrowserContext | None = None
        self.page: Page | None = None
        self.engine = ""                   # "msedge" or "chromium", once started
        self._elements: dict[str, dict[str, Any]] = {}   # last snapshot, by id
        self._snapshot_url = ""
        self._last_items: list[dict[str, Any]] = []
        self._focused = ""
        self._idle: asyncio.TimerHandle | None = None
        self._lock = asyncio.Lock()
        self.downloads_dir = Path.home() / "Downloads"
        # on_target(box, action): show the on-screen highlight before acting (set by the kernel)
        self.on_target: Callable[[Any, str], None] | None = None
        self.highlight_delay = 0.35
        self._downloads: list[str] = []                  # saved since the last report
        self._pending_downloads: set[asyncio.Task[Any]] = set()

    # ------------------------------------------------------------ descriptors

    def get_tool_descriptors(self) -> list[ToolDescriptor]:
        def d(name: str, description: str, inputs: list[str] | None = None, required: list[str] | None = None,
              risk: RiskTier = RiskTier.LOW) -> ToolDescriptor:
            return ToolDescriptor(name=name, description=description, risk_tier=risk, inputs=inputs or [],
                                  required_inputs=required or [])

        return [
            d("browser.navigate", "Open a URL in the browser (target = URL).", ["target"], ["target"]),
            d("browser.read_page", "List the page's headings and controls with ids like e12 "
              "(target = page number, default 1).", ["target"]),
            d("browser.click", "Click an element (target = its id like e12, or its visible text).",
              ["target"], ["target"]),
            d("browser.type", "Type into a field, replacing its text (target = field id or label, value = text).",
              ["target", "value"], ["target", "value"]),
            d("browser.select", "Choose an option in a dropdown (target = id or label, value = option).",
              ["target", "value"], ["target", "value"]),
            d("browser.check", "Tick or untick a checkbox / radio button (target = id or label, "
              "value = true or false).", ["target", "value"], ["target"]),
            d("browser.press", "Press a key on the page (target = key, e.g. Enter).", ["target"], ["target"]),
            d("browser.scroll", "Scroll the page (target = up or down).", ["target"]),
            d("browser.back", "Go back to the previous page."),
            d("browser.tabs", "List the open tabs."),
            d("browser.switch_tab", "Switch to a tab (target = its number from browser_tabs).", ["target"],
              ["target"]),
            d("browser.fill_form", "Fill several form fields at once and preview them; nothing is sent "
              "(target = JSON object of field id or label to value).", ["target"], ["target"]),
            d("browser.submit", "Submit a form by clicking its submit button, after the user approves "
              "(target = the button's id).", ["target"], ["target"], risk=RiskTier.HIGH),
            d("browser.extract_text", "Get the visible text of the page."),
            d("browser.close", "Close the browser."),
        ]

    def handlers(self) -> dict[str, Callable[..., Any]]:
        return {
            "browser.navigate": self.navigate, "browser.read_page": self.read_page, "browser.click": self.click,
            "browser.type": self.type_text, "browser.select": self.select, "browser.check": self.check,
            "browser.press": self.press, "browser.scroll": self.scroll, "browser.back": self.back,
            "browser.tabs": self.tabs, "browser.switch_tab": self.switch_tab, "browser.fill_form": self.fill_form,
            "browser.submit": self.submit, "browser.extract_text": self.extract_text, "browser.close": self.close,
        }

    # ------------------------------------------------------------ safety rules

    def risk(self, action: str, target: str, value: str = "") -> tuple[RiskTier, str] | None:
        """Tool-boundary rule, checked before the call runs. Returns (tier, reason) when the call
        is riskier than its tool's tier: CRITICAL = blocked, HIGH = needs approval."""
        if action == "browser.press":
            key = target.strip().lower()
            if key not in ("enter", "space"):
                return None
            # Enter (or Space on a focused button) can send a form from any field, checkbox or
            # button. It is only safe in a search box or on a link.
            el = self._elements.get(self._focused) or {}
            if el.get("search") or el.get("role") == "link":
                return None
            name = el.get("name") or "the focused element"
            if el.get("role") == "button" and PAYMENT.search(name):
                return (RiskTier.CRITICAL, f'"{name}" looks like a payment or order button. Payments stay manual: '
                        f'tell the user everything is ready and ask them to click "{name}" themselves.')
            return RiskTier.HIGH, f'Pressing {target.strip().capitalize()} on "{name}" may send the form.'
        if action not in ("browser.click", "browser.submit"):
            return None
        el = self._element_for(target)
        name = (el.get("name") if el else "") or target
        site = _host(self.page.url) if self.page is not None else "the site"
        if el and el.get("role") == "link" and action == "browser.click":
            # Links only navigate ("Donate", "Create account" pages); only destructive ones ask.
            if DESTRUCTIVE.search(name):
                return RiskTier.HIGH, f'Clicking "{name}" may delete or cancel something on {site}.'
            return None
        if PAYMENT.search(name):
            return (RiskTier.CRITICAL,
                    f'"{name}" looks like a payment or order button. Payments stay manual: tell the user '
                    f"everything is ready and ask them to click \"{name}\" themselves.")
        if action == "browser.click":
            if el and el.get("submits") and not el.get("search"):
                return RiskTier.HIGH, f'"{name}" sends a form on {site}.'
            if CONSEQUENTIAL.search(name):
                return RiskTier.HIGH, f'Clicking "{name}" may send or change something on {site}.'
        return None

    def approval_details(self, action: str, target: str, value: str = "") -> tuple[str, dict[str, Any]]:
        """Reason and details for the approval card of a browser call."""
        if action == "browser.press":
            el = self._elements.get(self._focused) or {}
            element = f'{target.strip().capitalize()} key on "{el.get("name") or "the page"}"'
        else:
            el = self._element_for(target) or {}
            element = el.get("name") or target
        details: dict[str, Any] = {"site": _host(self.page.url) if self.page is not None else "",
                                   "element": element}
        # What the page's form holds right now, however it was filled
        fields = []
        for it in self._last_items:
            if not it.get("ref") or it.get("search"):
                continue
            label = it.get("name") or it["ref"]
            if it.get("role") in ("textbox", "combobox", "listbox") and it.get("value"):
                fields.append(f"{label}: {'(typed by you)' if it.get('sensitive') else it['value']}")
            elif it.get("role") in ("checkbox", "radio", "switch") and it.get("checked"):
                fields.append(f"{label}: ticked")
        if fields:
            details["fields"] = "\n".join(fields)
        # What the approval card shows in its text box
        summary = [f"Site: {details['site']}",
                   ("Action: " if action == "browser.press" else "Button: ") + details["element"]]
        if details.get("fields"):
            summary += ["", details["fields"]]
        details["command"] = "\n".join(summary)
        reason = "Sends the form to the website." if action == "browser.submit" else ""
        return reason, details

    def _element_for(self, target: str) -> dict[str, Any] | None:
        m = _REF.match(target.strip())
        return self._elements.get(m.group(1)) if m else None

    # ------------------------------------------------------------ lifecycle

    async def _ensure(self) -> Page:
        if self.page is not None and not self.page.is_closed():
            self._touch()
            return self.page
        if self.context is not None and self.context.pages:
            self.page = self.context.pages[-1]
            self._touch()
            return self.page
        if self.playwright is None:
            try:
                from playwright.async_api import async_playwright
            except ImportError as e:
                raise ToolError(PLAYWRIGHT_MISSING) from e
            self.playwright = await async_playwright().start()
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        kwargs: dict[str, Any] = {"headless": self.headless, "no_viewport": True,
                                  "args": ["--no-first-run", "--no-default-browser-check"]}
        self.context = None
        if self.channel:
            try:
                self.context = await self.playwright.chromium.launch_persistent_context(
                    str(self.profile_dir), channel=self.channel, **kwargs)
                self.engine = self.channel
            except Exception as e:
                logger.info("Browser channel %s unavailable (%s); using bundled Chromium", self.channel, e)
        if self.context is None:
            try:
                self.context = await self.playwright.chromium.launch_persistent_context(str(self.profile_dir), **kwargs)
                self.engine = "chromium"
            except Exception as e:
                raise ToolError(f"Couldn't start the browser: {e}") from e
        self.context.set_default_timeout(ACTION_TIMEOUT_MS)
        self.context.on("page", self._on_new_page)
        self.context.on("close", lambda *_: self._forget_context())
        self.page = self.context.pages[0] if self.context.pages else await self.context.new_page()
        for p in self.context.pages:
            p.on("download", self._on_download)
        logger.info("Browser started (%s, profile %s)", self.engine, self.profile_dir)
        self._touch()
        return self.page

    def _on_new_page(self, page: Page) -> None:
        self.page = page  # a link opened a new tab or popup: follow it
        page.on("download", self._on_download)

    def _on_download(self, download: Any) -> None:
        task = asyncio.ensure_future(self._save_download(download))
        self._pending_downloads.add(task)
        task.add_done_callback(self._pending_downloads.discard)

    async def _save_download(self, download: Any) -> None:
        """Save into the user's Downloads folder, never over an existing file."""
        name = Path(download.suggested_filename or "download").name or "download"
        self.downloads_dir.mkdir(parents=True, exist_ok=True)
        target = self.downloads_dir / name
        n = 1
        while target.exists():
            target = self.downloads_dir / f"{Path(name).stem} ({n}){Path(name).suffix}"
            n += 1
        try:
            await download.save_as(str(target))
            self._downloads.append(str(target))
        except Exception as e:
            logger.warning("Download failed: %s", e)

    def _forget_context(self) -> None:
        self.context = None
        self.page = None
        self._elements.clear()

    def _touch(self) -> None:
        """(Re)start the idle timer: the browser closes after IDLE_CLOSE_SECONDS unused."""
        if self.idle_seconds <= 0:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._idle is not None:
            self._idle.cancel()
        self._idle = loop.call_later(self.idle_seconds, lambda: asyncio.ensure_future(self._idle_close()))

    async def _idle_close(self) -> None:
        if self.context is not None:
            logger.info("Closing the idle browser")
            await self.close()

    async def close(self, target: str = "", value: str = "") -> str:
        if self._idle is not None:
            self._idle.cancel()
            self._idle = None
        context, self.context = self.context, None
        self.page = None
        self._elements.clear()
        if context is not None:
            try:
                await context.close()
            except Exception as e:
                logger.debug("Browser close: %s", e)
        if self.playwright is not None:
            try:
                await self.playwright.stop()
            except Exception as e:
                logger.debug("Playwright stop: %s", e)
            self.playwright = None
        return "Browser closed."

    async def clear_data(self) -> None:
        """Sign out everywhere: close the browser and delete the NewGen profile."""
        import shutil

        await self.close()
        if self.profile_dir.exists():
            shutil.rmtree(self.profile_dir, ignore_errors=True)

    # ------------------------------------------------------------ page state

    async def _settle(self, page: Page) -> None:
        """Wait for the page to load and its DOM to go quiet (no fixed sleeps)."""
        for _ in range(2):
            try:
                await page.wait_for_load_state("domcontentloaded", timeout=10_000)
                await page.evaluate(_SETTLE_JS)
                return
            except Exception as e:  # navigated mid-wait: wait for the new page once more
                logger.debug("Settle retry: %s", e)
                await asyncio.sleep(0.2)

    async def _snapshot(self, page: Page, viewport_only: bool = False) -> dict[str, Any]:
        for _ in range(2):
            try:
                snap = await page.evaluate(_SNAPSHOT_JS, {"viewportOnly": viewport_only,
                                                          "sensitive": SENSITIVE_NAME.pattern})
                break
            except Exception as e:
                logger.debug("Snapshot retry: %s", e)
                await self._settle(page)
        else:
            raise ToolError("Couldn't read the page (it kept changing). Try browser_read_page again.")
        if snap["url"] != self._snapshot_url:
            self._elements = {}
            self._snapshot_url = snap["url"]
        for it in snap["items"]:
            if it.get("ref"):
                self._elements[it["ref"]] = it
        self._focused = snap.get("focused") or ""  # never a stale element
        self._last_items = snap["items"]
        return snap

    def _render(self, snap: dict[str, Any], page_no: int = 1, limit: int = PAGE_ITEMS) -> str:
        items = snap["items"]
        pages = max(1, -(-len(items) // limit))
        page_no = min(max(1, page_no), pages)
        chunk = items[(page_no - 1) * limit: page_no * limit]
        head = f"[page] {snap['title'] or '(untitled)'} · {snap['url']}"
        lines = [head, *(format_item(it) for it in chunk)]
        if not items:
            lines.append("(no headings or controls visible)")
        if page_no < pages:
            lines.append(f"({len(items) - page_no * limit} more below: browser_read_page with page {page_no + 1})")
        return "\n".join(lines)

    async def _report(self, page: Page, verb: str, before: dict[str, Any] | None) -> str:
        """What happened after an action: new page, new tab, dialogs, invalid fields."""
        await self._settle(page)
        if self._pending_downloads:
            await asyncio.wait(set(self._pending_downloads), timeout=60)
        page = self.page or page  # a new tab may have opened
        if page.is_closed() and self.context is not None and self.context.pages:
            page = self.page = self.context.pages[-1]  # a download tab closed itself
        snap = await self._snapshot(page)
        lines = [verb]
        if self._downloads:
            lines.append("Downloaded: " + ", ".join(self._downloads))
            self._downloads = []
        if before is not None and before.get("tabs") is not None and self.context is not None:
            if len(self.context.pages) > before["tabs"]:
                lines.append("A new tab opened and is now active.")
        changed_url = before is not None and snap["url"] != before.get("url")
        if changed_url:
            lines.append(f"Now on: {snap['title'] or '(untitled)'} · {snap['url']}")
        alerts = [format_item(it) for it in snap["items"] if it["role"] in ("alert", "dialog", "alertdialog")]
        invalid = [format_item(it) for it in snap["items"] if it.get("invalid")]
        if alerts:
            lines.append("Visible messages: " + " | ".join(alerts[:4]))
        if invalid:
            lines.append("Fields with problems:\n" + "\n".join(invalid[:8]))
        before_keys = (before or {}).get("keys")
        keys = [(it.get("role"), it.get("name")) for it in snap["items"]]
        if changed_url or (before_keys is not None and _changed_a_lot(before_keys, keys)):
            lines.append(self._render(snap, 1, REPORT_ITEMS))
        return "\n".join(lines)

    async def _before(self, page: Page) -> dict[str, Any]:
        return {"url": page.url, "tabs": len(self.context.pages) if self.context else 0,
                "keys": [(it.get("role"), it.get("name")) for it in self._last_items]}

    async def _locate(self, page: Page, target: str, field: bool = False) -> tuple[Locator, dict[str, Any]]:
        """An element by id (e12), or by label / role name / visible text as a fallback."""
        t = target.strip()
        if not t:
            raise ToolError("Say which element: use an id like e12 from browser_read_page.")
        m = _REF.match(t)
        if m:
            ref = m.group(1)
            loc = page.locator(f'[data-ng-ref="{ref}"]')
            if await loc.count() == 0:
                raise ToolError(f"Element {ref} is no longer on the page. Call browser_read_page for fresh ids.")
            return loc.first, self._elements.get(ref, {"ref": ref, "name": ""})
        candidates: list[Locator] = []
        if _CSS_HINT.search(t):
            candidates.append(page.locator(t))
        if field:
            candidates += [page.get_by_label(t), page.get_by_placeholder(t), page.get_by_role("textbox", name=t)]
        candidates += [page.get_by_role("button", name=t), page.get_by_role("link", name=t),
                       page.get_by_label(t), page.get_by_text(t)]
        for loc in candidates:
            try:
                if await loc.count() > 0:
                    first = loc.first
                    ref = await first.get_attribute("data-ng-ref")
                    info = self._elements.get(ref or "", {}) if ref else {}
                    return first, info or {"name": t}
            except Exception:
                continue
        raise ToolError(f"No element matches '{t}'. Call browser_read_page and use an element id like e12.")

    async def _highlight(self, loc: Locator, info: dict[str, Any], action: str) -> None:
        """Glow around the element on the real screen, briefly, before acting on it."""
        if self.on_target is None or self.headless:
            return
        try:
            box = await loc.evaluate(
                "el => { el.scrollIntoView({block: 'center', inline: 'nearest'});"
                " const r = el.getBoundingClientRect();"
                " const side = Math.max(0, (window.outerWidth - window.innerWidth) / 2);"
                " const top = Math.max(0, window.outerHeight - window.innerHeight - side);"
                " return {x: window.screenX + side + r.left, y: window.screenY + top + r.top,"
                " w: r.width, h: r.height}; }")
            from types import SimpleNamespace

            self.on_target(SimpleNamespace(x=box["x"], y=box["y"], w=box["w"], h=box["h"],
                                           label=info.get("name") or "", source="browser"), action)
            await asyncio.sleep(self.highlight_delay)
        except Exception as e:  # the highlight is a nicety: never fail the action over it
            logger.debug("Browser highlight skipped: %s", e)

    async def _is_sensitive(self, loc: Locator, info: dict[str, Any]) -> bool:
        if info.get("sensitive"):
            return True
        try:
            attrs = await loc.evaluate(
                "el => [el.type || '', el.getAttribute('autocomplete') || '', el.name || '', el.id || '',"
                " el.getAttribute('aria-label') || '', el.getAttribute('placeholder') || '',"
                " (el.labels && el.labels[0] ? el.labels[0].innerText : '')]")
        except Exception:
            return False
        kind, ac, *names = [str(a).lower() for a in attrs]
        return (kind == "password" or ac.startswith(("cc-", "one-time-code", "current-password", "new-password"))
                or bool(SENSITIVE_NAME.search(" ".join(names) + " " + str(info.get("name") or ""))))

    @staticmethod
    def _sensitive_error(info: dict[str, Any]) -> ToolError:
        name = info.get("name") or "this field"
        return ToolError(f'"{name}" is a password, card or security-code field. NewGen never types these: '
                         "ask the user to type it in the browser themselves.")

    # ------------------------------------------------------------ tools

    async def navigate(self, target: str = "", value: str = "") -> ToolResult:
        url = target.strip()
        if not url:
            raise ToolError("Give a URL to open.")
        if not re.match(r"^[a-z][a-z0-9+.-]*:", url, re.I):
            url = "https://" + url
        if not url.lower().startswith(("http://", "https://", "file://")):
            raise ToolError("Only web pages (http/https) can be opened.")
        url = https_first(url)
        if url.lower().startswith("file://") and not re.search(r"\.(html?|xhtml|svg|txt)$", url, re.I):
            raise ToolError("That's a file on this PC, not a web page: open it with file_open instead.")
        async with self._lock:
            page = await self._ensure()
            try:
                await page.goto(url, wait_until="domcontentloaded", timeout=30_000)
            except Exception as e:
                raise ToolError(f"Couldn't open {url}: {e}") from e
            await self._settle(page)
            snap = await self._snapshot(page)
            text = self._render(snap)
        return ToolResult(text=text, kind=ResultKind.WEB, title=snap["title"] or snap["url"],
                          data={"url": snap["url"], "title": snap["title"] or snap["url"]})

    async def read_page(self, target: str = "", value: str = "") -> str:
        page_no = int(target) if target.strip().isdigit() else 1
        async with self._lock:
            page = await self._ensure()
            await self._settle(page)
            return self._render(await self._snapshot(page), page_no)

    async def click(self, target: str = "", value: str = "") -> str:
        async with self._lock:
            page = await self._ensure()
            loc, info = await self._locate(page, target)
            await self._highlight(loc, info, "click")
            before = await self._before(page)
            name = info.get("name") or target
            try:
                await loc.scroll_into_view_if_needed(timeout=ACTION_TIMEOUT_MS)
                await loc.click(timeout=ACTION_TIMEOUT_MS)
            except Exception as e:
                raise ToolError(f"Couldn't click '{name}': {str(e).splitlines()[0]}") from e
            return await self._report(page, f'Clicked "{name}".', before)

    async def submit(self, target: str = "", value: str = "") -> str:
        async with self._lock:
            page = await self._ensure()
            loc, info = await self._locate(page, target)
            await self._highlight(loc, info, "click")
            before = await self._before(page)
            name = info.get("name") or target
            try:
                await loc.click(timeout=ACTION_TIMEOUT_MS)
            except Exception as e:
                raise ToolError(f"Couldn't submit with '{name}': {str(e).splitlines()[0]}") from e
            return await self._report(page, f'Submitted with "{name}".', before)

    async def type_text(self, target: str = "", value: str = "") -> str:
        async with self._lock:
            page = await self._ensure()
            loc, info = await self._locate(page, target, field=True)
            await self._highlight(loc, info, "type")
            if await self._is_sensitive(loc, info):
                raise self._sensitive_error(info)
            try:
                await loc.fill(value, timeout=ACTION_TIMEOUT_MS)
                await loc.focus()
            except Exception as e:
                raise ToolError(f"Couldn't type into '{info.get('name') or target}': {str(e).splitlines()[0]}") from e
            self._focused = info.get("ref", "")
            return await self._report(page, f'Typed into "{info.get("name") or target}".', await self._before(page))

    async def select(self, target: str = "", value: str = "") -> str:
        async with self._lock:
            page = await self._ensure()
            loc, info = await self._locate(page, target, field=True)
            await self._highlight(loc, info, "type")
            try:
                try:
                    chosen = await loc.select_option(label=value, timeout=ACTION_TIMEOUT_MS)
                except Exception:
                    chosen = await loc.select_option(value=value, timeout=ACTION_TIMEOUT_MS)
            except Exception as e:
                opts = ", ".join(info.get("options") or [])
                raise ToolError(f"Couldn't choose '{value}' in '{info.get('name') or target}'."
                                + (f" Options: {opts}" if opts else "")) from e
            return await self._report(page, f'Chose "{value}" in "{info.get("name") or target}" ({chosen}).',
                                      await self._before(page))

    async def check(self, target: str = "", value: str = "") -> str:
        on = value.strip().lower() not in ("false", "no", "off", "0", "untick", "uncheck")
        async with self._lock:
            page = await self._ensure()
            loc, info = await self._locate(page, target, field=True)
            await self._highlight(loc, info, "type")
            try:
                await loc.set_checked(on, timeout=ACTION_TIMEOUT_MS)
            except Exception as e:
                raise ToolError(f"Couldn't {'tick' if on else 'untick'} '{info.get('name') or target}': "
                                f"{str(e).splitlines()[0]}") from e
            verb = "Ticked" if on else "Unticked"
            return await self._report(page, f'{verb} "{info.get("name") or target}".', await self._before(page))

    async def press(self, target: str = "", value: str = "") -> str:
        key = next((k for k in KEYS if k.lower() == target.strip().lower()), "")
        if not key:
            raise ToolError(f"Key must be one of: {', '.join(KEYS)}.")
        async with self._lock:
            page = await self._ensure()
            before = await self._before(page)
            await page.keyboard.press(key)
            return await self._report(page, f"Pressed {key}.", before)

    async def scroll(self, target: str = "", value: str = "") -> str:
        up = target.strip().lower() == "up"
        async with self._lock:
            page = await self._ensure()
            await page.evaluate("(up) => window.scrollBy(0, (up ? -0.8 : 0.8) * window.innerHeight)", up)
            await self._settle(page)
            snap = await self._snapshot(page, viewport_only=True)
            return f"Scrolled {'up' if up else 'down'}. In view now:\n" + self._render(snap, 1, REPORT_ITEMS)

    async def back(self, target: str = "", value: str = "") -> str:
        async with self._lock:
            page = await self._ensure()
            before = await self._before(page)
            await page.go_back(wait_until="domcontentloaded")
            return await self._report(page, "Went back.", before)

    async def tabs(self, target: str = "", value: str = "") -> str:
        async with self._lock:
            await self._ensure()
            assert self.context is not None
            lines = []
            for i, p in enumerate(self.context.pages, 1):
                try:
                    title = await p.title()
                except Exception:
                    title = ""
                lines.append(f"{i}. {title or '(untitled)'} · {p.url}" + ("  (active)" if p is self.page else ""))
            return "\n".join(lines)

    async def switch_tab(self, target: str = "", value: str = "") -> str:
        async with self._lock:
            await self._ensure()
            assert self.context is not None
            pages = self.context.pages
            if not target.strip().isdigit() or not 1 <= int(target) <= len(pages):
                raise ToolError(f"Tab number must be 1 to {len(pages)}.")
            self.page = pages[int(target) - 1]
            await self.page.bring_to_front()
            await self._settle(self.page)
            return self._render(await self._snapshot(self.page), 1, REPORT_ITEMS)

    async def fill_form(self, target: str = "", value: str = "") -> str:
        raw = target or value
        try:
            fields = json.loads(raw) if isinstance(raw, str) else raw
        except ValueError as e:
            raise ToolError('fields must be a JSON object, e.g. {"e3": "Asha", "Email": "asha@example.com"}') from e
        if not isinstance(fields, dict) or not fields:
            raise ToolError('fields must be a JSON object, e.g. {"e3": "Asha", "Email": "asha@example.com"}')
        async with self._lock:
            page = await self._ensure()
            await self._snapshot(page)  # fresh ids and field info
            done: list[str] = []
            problems: list[str] = []
            for key, val in fields.items():
                try:
                    loc, info = await self._locate(page, str(key), field=True)
                except ToolError as e:
                    problems.append(f"{key}: {e}")
                    continue
                label = info.get("name") or str(key)
                if await self._is_sensitive(loc, info):
                    problems.append(f'{label}: not filled (sensitive field: the user types it)')
                    continue
                role = info.get("role") or await loc.evaluate(
                    "el => el.tagName === 'SELECT' ? 'combobox' : (['checkbox','radio'].includes(el.type) ? el.type"
                    " : 'textbox')")
                try:
                    if role in ("checkbox", "radio", "switch"):
                        on = val if isinstance(val, bool) else str(val).strip().lower() in ("true", "yes", "on", "1")
                        await loc.set_checked(bool(on), timeout=ACTION_TIMEOUT_MS)
                        shown = "ticked" if on else "unticked"
                    elif role in ("combobox", "listbox") and await loc.evaluate("el => el.tagName === 'SELECT'"):
                        try:
                            await loc.select_option(label=str(val), timeout=ACTION_TIMEOUT_MS)
                        except Exception:
                            await loc.select_option(value=str(val), timeout=ACTION_TIMEOUT_MS)
                        shown = str(val)
                    else:
                        await loc.fill(str(val), timeout=ACTION_TIMEOUT_MS)
                        shown = str(val)
                except Exception as e:
                    problems.append(f"{label}: couldn't fill ({str(e).splitlines()[0][:120]})")
                    continue
                done.append(f'{info.get("ref") or key} "{label}" = {json.dumps(shown, ensure_ascii=False)}')
            await self._settle(page)
            snap = await self._snapshot(page)
            invalid = [format_item(it) for it in snap["items"] if it.get("invalid")]
            required_empty = [format_item(it) for it in snap["items"]
                              if it.get("required") and not it.get("value") and not it.get("checked")
                              and it.get("role") in ("textbox", "combobox", "checkbox")]
            submit = next((it for it in snap["items"] if it.get("submits") and not it.get("search")), None)
        lines = ["Filled (preview, nothing was sent):", *done]
        if problems:
            lines += ["Not filled:", *problems]
        if invalid:
            lines += ["Fields with problems:", *invalid]
        if required_empty:
            lines += ["Required fields still empty:", *required_empty]
        if submit:
            lines.append(f'To send it, call browser_submit with {submit["ref"]} ("{submit.get("name")}"); '
                         "the user will be asked to approve.")
        return "\n".join(lines)

    async def extract_text(self, target: str = "", value: str = "") -> str:
        async with self._lock:
            page = await self._ensure()
            await self._settle(page)
            text = await page.evaluate("document.body ? document.body.innerText : ''")
        text = re.sub(r"\n\s*\n+", "\n\n", text or "").strip()
        return text[:TEXT_LIMIT] + ("\n… (text truncated)" if len(text) > TEXT_LIMIT else "")


def _changed_a_lot(before: list[Any], after: list[Any]) -> bool:
    """True when the page's controls changed enough that the model should see them again."""
    a, b = set(map(tuple, before)), set(map(tuple, after))
    if not a:
        return bool(b)
    return len(a ^ b) >= max(3, len(a) // 4)
