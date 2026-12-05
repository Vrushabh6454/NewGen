"""PC controls by voice: volume, media, brightness, dark mode, Wi-Fi/Bluetooth, screenshot, lock.

All low risk: each changes something the user can change back in a second. Every control goes
through a small backend (`WindowsSystem`), so tests swap in a fake and never touch the real PC.
"""

from __future__ import annotations

import ctypes
import logging
import os
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from newgen.core.contracts import ResultKind, RiskTier, ToolDescriptor, ToolResult
from newgen.core.tool_registry import ToolError

logger = logging.getLogger(__name__)

RADIOS_SCRIPT = Path(__file__).with_name("radios.ps1")
MEDIA_KEYS = {"play_pause": 0xB3, "pause": 0xB3, "play": 0xB3, "next": 0xB0, "previous": 0xB1, "stop": 0xB2}
STEP = 10  # "louder", "dimmer": +/- 10 points
POWER_DELAY = 30  # seconds before a shutdown or restart, so it can be cancelled


def _level(text: str, current: int) -> int | None:
    """'30', '30%', 'up', 'down', '+20', '-5', 'max', 'min' -> 0..100 (None if not a level)."""
    t = text.strip().lower().replace("%", "")
    if t in ("up", "louder", "higher", "brighter", "increase", "more"):
        return min(100, current + STEP)
    if t in ("down", "quieter", "lower", "dimmer", "decrease", "less"):
        return max(0, current - STEP)
    if t in ("max", "maximum", "full"):
        return 100
    if t in ("min", "minimum"):
        return 0
    m = re.fullmatch(r"([+-]?)(\d{1,3})", t)
    if not m:
        return None
    n = int(m.group(2))
    if m.group(1) == "+":
        return min(100, current + n)
    if m.group(1) == "-":
        return max(0, current - n)
    return max(0, min(100, n))


class WindowsSystem:
    """The real PC. Each method is small so tests can replace the whole object."""

    def _endpoint(self) -> Any:
        from pycaw.pycaw import AudioUtilities

        return AudioUtilities.GetSpeakers().EndpointVolume

    def get_volume(self) -> tuple[int, bool]:
        ev = self._endpoint()
        return round(ev.GetMasterVolumeLevelScalar() * 100), bool(ev.GetMute())

    def set_volume(self, level: int) -> None:
        self._endpoint().SetMasterVolumeLevelScalar(level / 100, None)

    def set_mute(self, on: bool) -> None:
        self._endpoint().SetMute(1 if on else 0, None)

    def media_key(self, vk: int) -> None:
        user32 = ctypes.windll.user32
        user32.keybd_event(vk, 0, 0x1, 0)  # KEYEVENTF_EXTENDEDKEY
        user32.keybd_event(vk, 0, 0x1 | 0x2, 0)  # + KEYUP

    def get_brightness(self) -> int | None:
        try:
            import screen_brightness_control as sbc

            values = sbc.get_brightness()
            return int(values[0]) if values else None
        except Exception as e:
            logger.debug("Brightness unavailable: %s", e)
            return None

    def set_brightness(self, level: int) -> None:
        import screen_brightness_control as sbc

        sbc.set_brightness(level)

    def get_dark_mode(self) -> bool:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as key:
            return winreg.QueryValueEx(key, "AppsUseLightTheme")[0] == 0

    def set_dark_mode(self, on: bool) -> None:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize",
                            0, winreg.KEY_SET_VALUE) as key:
            for name in ("AppsUseLightTheme", "SystemUsesLightTheme"):
                winreg.SetValueEx(key, name, 0, winreg.REG_DWORD, 0 if on else 1)
        # Tell open windows the theme changed (WM_SETTINGCHANGE "ImmersiveColorSet")
        result = ctypes.c_ulong()
        ctypes.windll.user32.SendMessageTimeoutW(0xFFFF, 0x001A, 0, "ImmersiveColorSet", 0x0002, 3000,
                                                 ctypes.byref(result))

    def radios(self, kind: str = "", state: str = "") -> dict[str, str]:
        args = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(RADIOS_SCRIPT)]
        if kind and state:
            args += ["-Kind", kind, "-State", state]
        out = subprocess.run(args, capture_output=True, text=True, timeout=20,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if out.returncode != 0:
            raise ToolError(f"Windows didn't change the radio: {out.stderr.strip()[:200]}")
        result = {}
        for line in out.stdout.splitlines():
            if "=" in line:
                k, v = line.strip().split("=", 1)
                result[k] = v
        return result

    def screenshot(self, path: Path, region: tuple[int, int, int, int] | None = None) -> None:
        import mss
        import mss.tools

        with mss.mss() as grab:
            box = ({"left": region[0], "top": region[1], "width": region[2], "height": region[3]}
                   if region else grab.monitors[0])
            shot = grab.grab(box)
            mss.tools.to_png(shot.rgb, shot.size, output=str(path))

    def lock(self) -> None:
        ctypes.windll.user32.LockWorkStation()

    def power(self, action: str) -> None:
        commands = {
            "shutdown": ["shutdown", "/s", "/t", str(POWER_DELAY)],
            "restart": ["shutdown", "/r", "/t", str(POWER_DELAY)],
            "sign_out": ["shutdown", "/l"],
            "sleep": ["rundll32.exe", "powrprof.dll,SetSuspendState", "0,1,0"],
            "cancel": ["shutdown", "/a"],
        }
        subprocess.run(commands[action], capture_output=True, timeout=15,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def battery(self) -> tuple[int, bool] | None:
        class Status(ctypes.Structure):
            _fields_ = [("ACLineStatus", ctypes.c_byte), ("BatteryFlag", ctypes.c_byte),
                        ("BatteryLifePercent", ctypes.c_byte), ("SystemStatusFlag", ctypes.c_byte),
                        ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]

        status = Status()
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
            return None
        percent = status.BatteryLifePercent & 0xFF
        if percent == 255 or status.BatteryFlag & 0x80:  # unknown / no battery
            return None
        return percent, status.ACLineStatus == 1


class SystemControls:
    def __init__(self, system: Any | None = None, screenshots_dir: Path | None = None,
                 window_rect: Callable[[], tuple[int, int, int, int] | None] | None = None) -> None:
        self.system = system or WindowsSystem()
        self.screenshots_dir = screenshots_dir or Path.home() / "Pictures" / "Screenshots"
        self._window_rect = window_rect  # the user's window (desktop agent), for "screenshot this window"
        self.quit_newgen: Callable[[], None] | None = None  # set by the app: closes NewGen itself

    def get_tool_descriptors(self) -> list[ToolDescriptor]:
        def d(name: str, description: str, inputs: list[str] | None = None,
              required: list[str] | None = None) -> ToolDescriptor:
            return ToolDescriptor(name=name, description=description, risk_tier=RiskTier.LOW,
                                  inputs=inputs or [], required_inputs=required or [])

        return [
            d("system.volume", "Set the speaker volume (target = 0-100, up, down, mute or unmute).", ["target"],
              ["target"]),
            d("system.media", "Control music/video playback (target = play_pause, next, previous or stop).",
              ["target"], ["target"]),
            d("system.brightness", "Set the screen brightness (target = 0-100, up or down).", ["target"], ["target"]),
            d("system.dark_mode", "Turn Windows dark mode on or off (target = on or off).", ["target"], ["target"]),
            d("system.radio", "Turn Wi-Fi or Bluetooth on or off (target = wifi or bluetooth, value = on or off).",
              ["target", "value"], ["target", "value"]),
            d("system.screenshot", "Take a screenshot (target = screen or window).", ["target"]),
            d("system.lock", "Lock the PC."),
            ToolDescriptor(name="system.power", description="Shut down, restart, sleep or sign out of the PC, or "
                           "cancel a pending shutdown (target = shutdown, restart, sleep, sign_out or cancel).",
                           risk_tier=RiskTier.HIGH, inputs=["target"], required_inputs=["target"]),
            ToolDescriptor(name="newgen.quit", description="Close NewGen itself (the assistant app), not the PC.",
                           risk_tier=RiskTier.HIGH, inputs=[], required_inputs=[]),
            d("system.status", "Report battery, volume, brightness, dark mode, Wi-Fi and Bluetooth."),
        ]

    def handlers(self) -> dict[str, Callable[..., Any]]:
        return {"system.volume": self.volume, "system.media": self.media, "system.brightness": self.brightness,
                "system.dark_mode": self.dark_mode, "system.radio": self.radio, "system.screenshot": self.screenshot,
                "system.lock": self.lock, "system.status": self.status, "system.power": self.power,
                "newgen.quit": self.quit}

    # ------------------------------------------------------------------ tools

    def volume(self, target: str = "", value: str = "") -> str:
        t = target.strip().lower()
        current, muted = self.system.get_volume()
        if t in ("mute", "off", "silent", "silence"):
            self.system.set_mute(True)
            return f"Muted (volume stays at {current}%)."
        if t in ("unmute", "on", "sound on"):
            self.system.set_mute(False)
            return f"Unmuted: volume {current}%."
        level = _level(t, current)
        if level is None:
            raise ToolError("Volume must be 0-100, up, down, mute or unmute.")
        self.system.set_volume(level)
        if muted and level > 0:
            self.system.set_mute(False)
        return f"Volume {current}% → {level}%."

    def media(self, target: str = "", value: str = "") -> str:
        key = target.strip().lower().replace(" ", "_").replace("/", "_")
        key = {"skip": "next", "next_track": "next", "previous_track": "previous", "back": "previous",
               "resume": "play", "toggle": "play_pause"}.get(key, key)
        if key not in MEDIA_KEYS:
            raise ToolError("Media action must be play_pause, next, previous or stop.")
        self.system.media_key(MEDIA_KEYS[key])
        return {"next": "Skipped to the next track.", "previous": "Went back a track.",
                "stop": "Stopped playback."}.get(key, "Toggled play/pause.")

    def brightness(self, target: str = "", value: str = "") -> str:
        current = self.system.get_brightness()
        if current is None:
            raise ToolError("This screen's brightness can't be controlled from Windows (for an external monitor, "
                            "DDC/CI must be on in its menu).")
        level = _level(target, current)
        if level is None:
            raise ToolError("Brightness must be 0-100, up or down.")
        self.system.set_brightness(level)
        return f"Brightness {current}% → {level}%."

    def dark_mode(self, target: str = "", value: str = "") -> str:
        t = target.strip().lower()
        if t in ("toggle", "switch"):
            on = not self.system.get_dark_mode()
        elif t in ("on", "dark", "enable", "true", "yes"):
            on = True
        elif t in ("off", "light", "disable", "false", "no"):
            on = False
        else:
            raise ToolError("Say on or off.")
        self.system.set_dark_mode(on)
        return "Dark mode on." if on else "Light mode on."

    def radio(self, target: str = "", value: str = "") -> str:
        kind = {"wifi": "WiFi", "wi-fi": "WiFi", "wlan": "WiFi", "bluetooth": "Bluetooth", "bt": "Bluetooth"}.get(
            target.strip().lower().replace(" ", ""))
        state = {"on": "On", "off": "Off", "enable": "On", "disable": "Off"}.get(value.strip().lower())
        if kind is None or state is None:
            raise ToolError("Say wifi or bluetooth, and on or off.")
        result = self.system.radios(kind, state)
        if not result or "NONE" in result:
            raise ToolError(f"This PC has no {target} radio.")
        status = next(iter(result.values()))
        if status != "Allowed":
            raise ToolError(f"Windows refused to change {kind} ({status}). The user may need to allow it in Settings.")
        name = "Wi-Fi" if kind == "WiFi" else kind
        return f"{name} turned {state.lower()}."

    def screenshot(self, target: str = "", value: str = "") -> ToolResult:
        region = None
        if target.strip().lower() in ("window", "app", "this window", "current window") and self._window_rect:
            region = self._window_rect()
        self.screenshots_dir.mkdir(parents=True, exist_ok=True)
        path = self.screenshots_dir / f"Screenshot {datetime.now():%Y-%m-%d %H%M%S}.png"
        self.system.screenshot(path, region)
        size = path.stat().st_size if path.exists() else 0
        return ToolResult(text=f"Saved a screenshot to {path}.", kind=ResultKind.FILE, title=path.name,
                          data={"path": str(path), "size": size, "created": True})

    def power(self, target: str = "", value: str = "") -> str:
        action = target.strip().lower().replace(" ", "_").replace("-", "_")
        action = {"shut_down": "shutdown", "power_off": "shutdown", "turn_off": "shutdown", "reboot": "restart",
                  "log_out": "sign_out", "logout": "sign_out", "signout": "sign_out", "abort": "cancel"}.get(action,
                                                                                                          action)
        if action not in ("shutdown", "restart", "sleep", "sign_out", "cancel"):
            raise ToolError("Say shutdown, restart, sleep, sign_out or cancel.")
        self.system.power(action)
        return {"shutdown": f"The PC will shut down in {POWER_DELAY} seconds (say 'cancel the shutdown' to stop it).",
                "restart": f"The PC will restart in {POWER_DELAY} seconds (say 'cancel the restart' to stop it).",
                "sleep": "Putting the PC to sleep.", "sign_out": "Signing out.",
                "cancel": "Cancelled the pending shutdown or restart."}[action]

    def quit(self, target: str = "", value: str = "") -> str:
        if self.quit_newgen is None:
            raise ToolError("NewGen can't close itself from here; the user can close it from the tray icon.")
        self.quit_newgen()
        return "NewGen will close after this reply."

    def lock(self, target: str = "", value: str = "") -> str:
        self.system.lock()
        return "Locked the PC."

    def status(self, target: str = "", value: str = "") -> str:
        lines = []
        battery = self.system.battery()
        if battery:
            lines.append(f"Battery {battery[0]}%" + (" (charging)" if battery[1] else " (on battery)"))
        else:
            lines.append("No battery (desktop PC or unknown)")
        try:
            vol, muted = self.system.get_volume()
            lines.append(f"Volume {vol}%" + (" (muted)" if muted else ""))
        except Exception as e:
            logger.debug("Volume unavailable: %s", e)
        bright = self.system.get_brightness()
        if bright is not None:
            lines.append(f"Brightness {bright}%")
        try:
            lines.append("Dark mode " + ("on" if self.system.get_dark_mode() else "off"))
        except Exception:
            pass
        try:
            for kind, state in self.system.radios().items():
                lines.append(f"{'Wi-Fi' if kind == 'WiFi' else kind} {state.lower()}")
        except Exception as e:
            logger.debug("Radios unavailable: %s", e)
        return "\n".join(lines)


def is_available() -> bool:
    return os.name == "nt"


def async_handlers(controls: SystemControls) -> dict[str, Callable[..., Any]]:
    """The handlers, run on one worker thread with COM set up (audio and display APIs need it),
    so a slow call (Bluetooth takes ~0.6 s) never freezes the notch."""
    import asyncio
    from concurrent.futures import ThreadPoolExecutor

    from newgen.executor.desktop_agent import init_worker_com

    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="system-controls", initializer=init_worker_com)

    def wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
        async def handler(target: str = "", value: str = "") -> Any:
            return await asyncio.get_running_loop().run_in_executor(pool, fn, target, value)

        return handler

    return {name: wrap(fn) for name, fn in controls.handlers().items()}
