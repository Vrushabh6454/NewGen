"""PC controls with a fake system (nothing on the real PC changes)."""

from __future__ import annotations

from pathlib import Path

import pytest

from newgen.core.tool_registry import ToolError
from newgen.executor.system_controls import SystemControls, _level, async_handlers


class FakeSystem:
    def __init__(self) -> None:
        self.volume, self.muted, self.bright, self.dark = 40, False, 70, False
        self.keys: list[int] = []
        self.radio_calls: list[tuple[str, str]] = []
        self.locked = False
        self.shots: list[tuple[Path, object]] = []

    def get_volume(self): return self.volume, self.muted
    def set_volume(self, level): self.volume = level
    def set_mute(self, on): self.muted = on
    def media_key(self, vk): self.keys.append(vk)
    def get_brightness(self): return self.bright
    def set_brightness(self, level): self.bright = level
    def get_dark_mode(self): return self.dark
    def set_dark_mode(self, on): self.dark = on
    def lock(self): self.locked = True
    def battery(self): return 64, False

    def radios(self, kind="", state=""):
        if kind:
            self.radio_calls.append((kind, state))
            return {kind: "Allowed"}
        return {"WiFi": "On", "Bluetooth": "Off"}

    def screenshot(self, path, region=None):
        path.write_bytes(b"png")
        self.shots.append((path, region))


@pytest.fixture
def controls(tmp_path):
    return SystemControls(system=FakeSystem(), screenshots_dir=tmp_path / "shots",
                          window_rect=lambda: (10, 20, 300, 200))


def test_level_parsing():
    assert _level("30", 50) == 30 and _level("30%", 50) == 30
    assert _level("up", 50) == 60 and _level("down", 5) == 0
    assert _level("+25", 90) == 100 and _level("-20", 50) == 30
    assert _level("max", 1) == 100 and _level("loud-ish", 1) is None


def test_volume(controls):
    assert controls.volume("25") == "Volume 40% → 25%."
    assert controls.volume("louder") == "Volume 25% → 35%."
    assert controls.volume("mute").startswith("Muted") and controls.system.muted
    controls.volume("50")  # a new level unmutes
    assert not controls.system.muted and controls.system.volume == 50
    with pytest.raises(ToolError):
        controls.volume("banana")


def test_media(controls):
    controls.media("play_pause")
    controls.media("next")
    controls.media("previous track")
    assert controls.system.keys == [0xB3, 0xB0, 0xB1]
    with pytest.raises(ToolError):
        controls.media("rewind")


def test_brightness_dark_mode_lock(controls):
    assert controls.brightness("dimmer") == "Brightness 70% → 60%."
    assert controls.dark_mode("on") == "Dark mode on." and controls.system.dark
    assert controls.dark_mode("toggle") == "Light mode on."
    assert controls.lock("") == "Locked the PC." and controls.system.locked


def test_brightness_unavailable(controls):
    controls.system.get_brightness = lambda: None
    with pytest.raises(ToolError, match="can't be controlled"):
        controls.brightness("50")


def test_radios(controls):
    assert controls.radio("Bluetooth", "off") == "Bluetooth turned off."
    assert controls.radio("wi-fi", "on") == "Wi-Fi turned on."
    assert controls.system.radio_calls == [("Bluetooth", "Off"), ("WiFi", "On")]
    controls.system.radios = lambda kind="", state="": {kind: "DeniedByUser"}
    with pytest.raises(ToolError, match="refused"):
        controls.radio("bluetooth", "on")


def test_screenshot(controls, tmp_path):
    full = controls.screenshot("screen")
    window = controls.screenshot("window")
    assert full.kind.value == "file" and Path(full.data["path"]).exists()
    assert [r for _, r in controls.system.shots] == [None, (10, 20, 300, 200)]
    assert window.data["path"] != "" and str(tmp_path / "shots") in window.data["path"]


def test_status(controls):
    assert controls.status() == ("Battery 64% (on battery)\nVolume 40%\nBrightness 70%\nDark mode off\n"
                                 "Wi-Fi on\nBluetooth off")


async def test_async_handlers_run_off_the_ui_thread(controls):
    import threading

    seen = []
    controls.system.get_volume = lambda: (seen.append(threading.current_thread().name) or (10, False))
    handlers = async_handlers(controls)
    assert (await handlers["system.volume"]("20")) == "Volume 10% → 20%."
    assert seen[0].startswith("system-controls")


async def test_registered_in_the_kernel(make_kernel):
    import os

    if os.name != "nt":
        pytest.skip("Windows only")
    kernel = make_kernel()
    for name in ("system.volume", "system.media", "system.radio", "system.screenshot", "text.replace_selection"):
        assert kernel._tool_registry.get_descriptor(name) is not None, name
