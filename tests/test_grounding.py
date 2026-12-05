"""Grounding (accessibility -> OCR -> vision) and the ScreenExecutor hooks around it.

No real screen: perception sources are fakes and pyautogui is monkeypatched out.
"""

from __future__ import annotations

import asyncio
import io
from dataclasses import dataclass
from typing import Any

import pytest

from newgen.executor.screen_actions import ScreenExecutor
from newgen.perception.accessibility import UIElement
from newgen.perception.grounding import (
    Grounder,
    Target,
    strip_description_words,
    target_from_element,
)


# ----------------------------------------------------------------------- fakes


def tiny_png() -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (0, 0, 0)).save(buf, format="PNG")
    return buf.getvalue()


class FakeAccessibility:
    def __init__(self, element: UIElement | None = None, raise_exc: bool = False) -> None:
        self.element = element
        self.raise_exc = raise_exc
        self.queries: list[str] = []

    def find_element(self, description: str) -> UIElement | None:
        self.queries.append(description)
        if self.raise_exc:
            raise RuntimeError("UIA exploded")
        return self.element


@dataclass
class FakeOCRResult:
    text: str
    confidence: float
    bounds: tuple[int, int, int, int]


class FakeOCR:
    def __init__(self, hits: dict[str, FakeOCRResult] | None = None, available: bool = True) -> None:
        self.hits = hits or {}
        self.is_available = available
        self.queries: list[str] = []

    def find_text(self, query: str, image: Any) -> FakeOCRResult | None:
        self.queries.append(query)
        return self.hits.get(query.lower())


class FakeVision:
    def __init__(self, result: dict[str, Any] | None = None) -> None:
        self.result = result
        self.calls: list[tuple[str, bytes | None]] = []

    async def find_element(self, description: str, image_data: bytes | None = None) -> dict[str, Any] | None:
        self.calls.append((description, image_data))
        return self.result


SAVE_BUTTON = UIElement(name="Save", role="Button", bounds=(100, 200, 80, 30))


# ------------------------------------------------------------------- Target


class TestTarget:
    def test_center_and_dict(self):
        t = Target(10, 20, 30, 40, label="x", source="ocr", confidence=0.7)
        assert t.center == (25, 40)
        assert t.bounds == (10, 20, 30, 40)
        assert t.as_dict() == {"x": 10, "y": 20, "w": 30, "h": 40, "label": "x", "source": "ocr", "confidence": 0.7}

    def test_target_from_element_rejects_zero_bounds(self):
        assert target_from_element(UIElement(name="ghost", bounds=(0, 0, 0, 0))) is None
        t = target_from_element(SAVE_BUTTON)
        assert t is not None and t.label == "Save" and t.source == "accessibility"


class TestDescriptionStripping:
    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("the Save button", "save"),
            ("Search field", "search"),
            ("Sign in link", "sign"),
            ("File menu", "file"),
            ("button", ""),
            ("New Tab", "new"),
            ("Don't save", "don't save"),
        ],
    )
    def test_strip(self, raw, expected):
        assert strip_description_words(raw) == expected


# ----------------------------------------------------------------- Grounder


class TestGrounderOrder:
    async def test_accessibility_hit_wins(self):
        ocr = FakeOCR({"save": FakeOCRResult("Save", 0.9, (1, 1, 10, 10))})
        vision = FakeVision({"x": 5, "y": 5, "width": 2, "height": 2, "confidence": 0.9})
        g = Grounder(FakeAccessibility(SAVE_BUTTON), ocr=ocr, vision_gateway=vision, screenshot_fn=tiny_png)

        t = await g.find("the Save button")

        assert t == Target(100, 200, 80, 30, label="Save", source="accessibility", confidence=pytest.approx(0.9, abs=0.2))
        assert t.source == "accessibility" and g.last_source == "accessibility"
        assert ocr.queries == [] and vision.calls == []

    async def test_zero_bounds_falls_to_ocr(self):
        ghost = UIElement(name="Save", role="Button", bounds=(0, 0, 0, 0))
        ocr = FakeOCR({"save": FakeOCRResult("Save", 0.88, (300, 400, 50, 20))})
        g = Grounder(FakeAccessibility(ghost), ocr=ocr, screenshot_fn=tiny_png)

        t = await g.find("the Save button")

        assert t is not None and t.source == "ocr"
        assert (t.x, t.y, t.w, t.h) == (300, 400, 50, 20)
        assert t.label == "Save" and t.confidence == pytest.approx(0.88)

    async def test_ocr_tries_raw_then_stripped_description(self):
        ocr = FakeOCR({"save": FakeOCRResult("Save", 0.9, (300, 400, 50, 20))})
        g = Grounder(FakeAccessibility(None), ocr=ocr, screenshot_fn=tiny_png)

        t = await g.find("the Save button")

        assert ocr.queries == ["the Save button", "save"]
        assert t is not None and t.source == "ocr"

    async def test_accessibility_none_then_ocr_miss_falls_to_vision(self):
        ocr = FakeOCR({})
        png = tiny_png()
        vision = FakeVision({"x": 10, "y": 20, "width": 30, "height": 40, "confidence": 0.66})
        g = Grounder(FakeAccessibility(None), ocr=ocr, vision_gateway=vision, screenshot_fn=lambda: png)

        t = await g.find("Settings gear icon")

        assert t == Target(10, 20, 30, 40, label="Settings gear icon", source="vision", confidence=0.66)
        assert vision.calls == [("Settings gear icon", png)]

    async def test_nothing_found_returns_none(self):
        g = Grounder(FakeAccessibility(None), ocr=FakeOCR({}), vision_gateway=FakeVision(None), screenshot_fn=tiny_png)
        assert await g.find("unicorn") is None
        assert g.last_source is None

    async def test_vision_not_used_when_absent(self):
        g = Grounder(FakeAccessibility(None), ocr=FakeOCR({}), screenshot_fn=tiny_png)
        assert await g.find("anything") is None

    async def test_ocr_skipped_when_unavailable(self):
        ocr = FakeOCR({"save": FakeOCRResult("Save", 0.9, (1, 1, 1, 1))}, available=False)
        g = Grounder(FakeAccessibility(None), ocr=ocr, screenshot_fn=tiny_png)
        assert await g.find("save") is None
        assert ocr.queries == []

    async def test_stage_exceptions_fall_through(self):
        class BoomOCR(FakeOCR):
            def find_text(self, query, image):
                raise RuntimeError("tesseract missing")

        vision = FakeVision({"x": 1, "y": 2, "width": 3, "height": 4})
        g = Grounder(FakeAccessibility(raise_exc=True), ocr=BoomOCR(), vision_gateway=vision, screenshot_fn=tiny_png)

        t = await g.find("Save")

        assert t is not None and t.source == "vision"

    async def test_bad_screenshot_skips_ocr_but_not_vision(self):
        ocr = FakeOCR({"save": FakeOCRResult("Save", 0.9, (1, 1, 1, 1))})
        vision = FakeVision({"x": 1, "y": 2, "width": 3, "height": 4})
        g = Grounder(FakeAccessibility(None), ocr=ocr, vision_gateway=vision, screenshot_fn=lambda: None)

        t = await g.find("save")

        assert ocr.queries == [] and t is not None and t.source == "vision"

    async def test_empty_description(self):
        g = Grounder(FakeAccessibility(SAVE_BUTTON))
        assert await g.find("   ") is None


class TestFindSync:
    def test_runs_full_path_without_loop(self):
        ocr = FakeOCR({"save": FakeOCRResult("Save", 0.9, (300, 400, 50, 20))})
        g = Grounder(FakeAccessibility(None), ocr=ocr, screenshot_fn=tiny_png)
        t = g.find_sync("the Save button")
        assert t is not None and t.source == "ocr"

    async def test_inside_running_loop_uses_accessibility_only(self):
        ocr = FakeOCR({"save": FakeOCRResult("Save", 0.9, (300, 400, 50, 20))})
        g = Grounder(FakeAccessibility(None), ocr=ocr, screenshot_fn=tiny_png)
        assert asyncio.get_running_loop() is not None
        assert g.find_sync("the Save button") is None  # did not block on OCR
        assert ocr.queries == []
        g2 = Grounder(FakeAccessibility(SAVE_BUTTON), ocr=ocr, screenshot_fn=tiny_png)
        assert g2.find_sync("Save").source == "accessibility"


# ------------------------------------------------------------ ScreenExecutor


@pytest.fixture
def executor(monkeypatch):
    ex = ScreenExecutor(accessibility=FakeAccessibility(SAVE_BUTTON))
    ex.highlight_delay = 0
    events: list[tuple[str, Any]] = []
    monkeypatch.setattr(ex, "_mouse_click", lambda x, y: events.append(("click", (x, y))))
    monkeypatch.setattr(ex, "_mouse_move", lambda x, y: events.append(("move", (x, y))))
    monkeypatch.setattr(ex, "_keyboard_type", lambda text, interval=0.02: events.append(("type", text)))
    ex.events = events  # type: ignore[attr-defined]
    return ex


class TestScreenExecutorGrounding:
    async def test_on_target_invoked_before_click(self, executor):
        order: list[tuple[str, Any]] = []
        executor.on_target = lambda target, action: order.append(("target", (target, action)))
        orig_click = executor._mouse_click
        executor._mouse_click = lambda x, y: (order.append(("click", (x, y))), orig_click(x, y))

        result = await executor.click_async("Save button")

        assert result.success
        assert [kind for kind, _ in order] == ["target", "click"]
        target, action = order[0][1]
        assert isinstance(target, Target) and action == "click"
        assert target.label == "Save" and target.source == "accessibility"
        assert order[1][1] == target.center == (140, 215)
        assert result.after_state["clicked_element"] == "Save"
        assert result.after_state["position"] == (140, 215)
        assert result.after_state["source"] == "accessibility"

    async def test_click_async_uses_grounder_when_set(self, executor):
        executor._accessibility = FakeAccessibility(None)
        ocr = FakeOCR({"save": FakeOCRResult("Save", 0.9, (300, 400, 50, 20))})
        executor.grounder = Grounder(FakeAccessibility(None), ocr=ocr, screenshot_fn=tiny_png)
        seen: list[Target] = []
        executor.on_target = lambda t, a: seen.append(t)

        result = await executor.click_async("the Save button")

        assert result.success and result.after_state["source"] == "ocr"
        assert executor.events == [("click", (325, 410))]
        assert seen and seen[0].source == "ocr"

    async def test_click_async_miss(self, executor):
        executor._accessibility = FakeAccessibility(None)
        result = await executor.click_async("nothing here")
        assert not result.success and "Could not find" in result.message
        assert executor.events == []

    async def test_type_async_clicks_target_then_types(self, executor):
        actions: list[str] = []
        executor.on_target = lambda t, a: actions.append(a)

        result = await executor.type_async("hello", target_description="Save button")

        assert result.success
        assert executor.events == [("click", (140, 215)), ("type", "hello")]
        assert actions == ["type"]
        assert result.after_state["clicked_element"] == "Save"
        assert result.after_state["position"] == (140, 215)
        assert result.after_state["source"] == "accessibility"
        assert result.after_state["typed"] == "hello"

    async def test_type_async_without_target_just_types(self, executor):
        fired = []
        executor.on_target = lambda t, a: fired.append(a)
        result = await executor.type_async("plain")
        assert result.success and executor.events == [("type", "plain")] and fired == []

    async def test_hover_async(self, executor):
        actions = []
        executor.on_target = lambda t, a: actions.append(a)
        result = await executor.hover_async("Save")
        assert result.success and executor.events == [("move", (140, 215))] and actions == ["hover"]

    async def test_callback_errors_do_not_break_action(self, executor):
        def boom(t, a):
            raise RuntimeError("ui died")

        executor.on_target = boom
        result = await executor.click_async("Save")
        assert result.success and executor.events == [("click", (140, 215))]

    async def test_highlight_delay_is_awaited(self, executor, monkeypatch):
        slept: list[float] = []

        async def fake_sleep(s):
            slept.append(s)

        monkeypatch.setattr("newgen.executor.screen_actions.asyncio.sleep", fake_sleep)
        executor.highlight_delay = 0.35
        await executor.click_async("Save")
        assert slept == [0.35]

    def test_sync_click_still_accessibility_only_and_notifies(self, executor):
        seen = []
        executor.on_target = lambda t, a: seen.append((t.label, a))
        executor.grounder = Grounder(FakeAccessibility(None), ocr=FakeOCR({"x": FakeOCRResult("x", 1, (1, 1, 1, 1))}), screenshot_fn=tiny_png)

        result = executor.click("Save button")

        assert result.success and executor.events == [("click", (140, 215))]
        assert result.after_state == {"clicked_element": "Save", "position": (140, 215), "source": "accessibility"}
        assert seen == [("Save", "click")]

    def test_sync_click_miss(self, executor):
        executor._accessibility = FakeAccessibility(None)
        assert not executor.click("Save").success

    def test_sync_type_text(self, executor):
        assert executor.type_text("abc").success and executor.events == [("type", "abc")]

    def test_launch_app_shell_guard_still_present(self):
        ex = ScreenExecutor(accessibility=FakeAccessibility(None))
        result = ex.launch_app("notepad & calc")
        assert not result.success and "shell characters" in result.message
