"""Frozen entry point for NewGen.exe (PyInstaller).

    NewGen.exe              start the app (newgen.main.main)
    NewGen.exe --selftest   import the important modules, write
                            %USERPROFILE%\\.newgen\\logs\\selftest.txt, exit 0 (ok) / 1 (failures)

The frozen app has no separate python.exe, so code inside NewGen that runs "python" via
``sys.executable`` would otherwise start a second copy of the app. To keep that working, this
launcher also acts as a small Python interpreter when its arguments look like one:
``NewGen.exe [-X opt] [-P] [-u] ... -c CODE | -m MODULE | script.py [args]``.
"""

from __future__ import annotations

import multiprocessing
import os
import sys

# Python options the interpreter mode accepts (and ignores) before -c / -m / script.
_FLAG_OPTS = {"-P", "-u", "-I", "-E", "-B", "-s", "-S", "-O", "-OO", "-q", "-b", "-bb", "-d", "-v"}
_VALUE_OPTS = {"-X", "-W"}


def _fix_std_streams() -> None:
    """A windowed exe has no console: sys.stdout/stderr are None and any print() or tqdm
    progress bar would raise. Send them to the null device instead."""
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8", errors="replace"))  # noqa: SIM115
    if sys.stdin is None:
        sys.stdin = open(os.devnull, encoding="utf-8")  # noqa: SIM115


def _app_dir() -> str:
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# python.exe emulation (for sys.executable subprocesses)
# ---------------------------------------------------------------------------


def _looks_like_python_call(argv: list[str]) -> bool:
    if not argv:
        return False
    first = argv[0]
    if first in _FLAG_OPTS or first in _VALUE_OPTS or first in ("-c", "-m"):
        return True
    if first.startswith("-X") and len(first) > 2:  # -Xutf8 style
        return True
    return first.lower().endswith((".py", ".pyw")) and os.path.isfile(first)


def _run_as_python(argv: list[str]) -> int:
    import runpy

    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in _FLAG_OPTS:
            i += 1
        elif arg in _VALUE_OPTS:
            i += 2
        elif (arg.startswith("-X") or arg.startswith("-W")) and len(arg) > 2:
            i += 1
        else:
            break
    rest = argv[i:]
    try:
        if rest and rest[0] == "-c":
            code = rest[1] if len(rest) > 1 else ""
            sys.argv = ["-c", *rest[2:]]
            sys.path.insert(0, os.getcwd())
            exec(compile(code, "<string>", "exec"), {"__name__": "__main__", "__builtins__": __builtins__})  # noqa: S102
        elif rest and rest[0] == "-m":
            sys.argv = [rest[1], *rest[2:]]
            sys.path.insert(0, os.getcwd())
            runpy.run_module(rest[1], run_name="__main__", alter_sys=True)
        elif rest:
            sys.argv = list(rest)
            sys.path.insert(0, os.path.dirname(os.path.abspath(rest[0])))
            runpy.run_path(rest[0], run_name="__main__")
        else:
            print("NewGen: interactive Python is not available in the packaged app.", file=sys.stderr)
            return 2
    except SystemExit as e:
        code = e.code
        if code is None:
            return 0
        if isinstance(code, int):
            return code
        print(code, file=sys.stderr)
        return 1
    except BaseException:  # noqa: BLE001 - mirror python.exe: print the traceback, exit 1
        import traceback

        traceback.print_exc()
        return 1
    finally:
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:  # noqa: BLE001
                pass
    return 0


# ---------------------------------------------------------------------------
# --selftest
# ---------------------------------------------------------------------------

# Must import in the frozen build; any failure fails the self-test.
REQUIRED_MODULES = [
    "PyQt6.QtCore",
    "PyQt6.QtGui",
    "PyQt6.QtWidgets",
    "qasync",
    "numpy",
    "sherpa_onnx",
    "pyaudio",
    "keyboard",
    "google.genai",
    "anthropic",
    "httpx",
    "httpx2",
    "keyring",
    "keyring.backends.Windows",
    "typesafe_sdk",
    "pydantic",
    "dotenv",
    "playwright.async_api",
    "comtypes",
    "comtypes.client",
    "trafilatura",
    "model2vec",
    "tokenizers",
    "huggingface_hub",
    "PIL.Image",
    "mss",
    "pyautogui",
    "pytesseract",
    "aiosqlite",
    "imagehash",
    "pypdf",
    "docx",
    "pycaw.pycaw",
    "screen_brightness_control",
    "win32api",
    "win32gui",
    "win32clipboard",
    # stdlib pieces the setup wizard's downloader needs (tar.bz2 / zip archives, browser links)
    "bz2",
    "lzma",
    "tarfile",
    "zipfile",
    "webbrowser",
    "sqlite3",
    "ssl",
    "newgen",
    "newgen.config.paths",
    "newgen.main",
    "newgen.experience.desktop.app",
]

# Imported if they exist in this build (some are still being written); a missing module is
# reported as "skipped", but an import error inside an existing one is a failure.
OPTIONAL_NEWGEN_MODULES = [
    "newgen.setup",
    "newgen.setup.wizard",
    "newgen.setup.downloads",
    "newgen.setup.hardware",
    "newgen.setup.first_run",
    "newgen.providers.cloud",
    "newgen.providers.cloud.anthropic_chat",
    "newgen.providers.cloud.openai_compat",
    "newgen.providers.cloud.factory",
    "newgen.providers.cloud.catalog",
]

# Nice to have; a failure is reported as a warning only.
OPTIONAL_THIRD_PARTY = ["mcp", "mcp.client.stdio"]


def _module_exists(name: str) -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _selftest() -> int:
    import importlib
    import platform
    import time
    import traceback
    from pathlib import Path

    lines: list[str] = []
    failures: list[str] = []
    warnings: list[str] = []

    def ok(msg: str) -> None:
        lines.append(f"  OK    {msg}")

    def fail(msg: str, detail: str = "") -> None:
        failures.append(msg)
        lines.append(f"  FAIL  {msg}")
        if detail:
            lines.extend("        " + d for d in detail.rstrip().splitlines()[-8:])

    def warn(msg: str) -> None:
        warnings.append(msg)
        lines.append(f"  WARN  {msg}")

    try:
        from newgen import __version__ as version
    except Exception:  # noqa: BLE001
        version = "?"
    lines.append(f"NewGen self-test  version={version}  {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"exe={sys.executable}  frozen={getattr(sys, 'frozen', False)}  "
                 f"python={platform.python_version()}  os={platform.platform()}")
    lines.append("")
    lines.append("Required modules:")
    for name in REQUIRED_MODULES:
        t0 = time.perf_counter()
        try:
            importlib.import_module(name)
            ok(f"{name}  ({(time.perf_counter() - t0) * 1000:.0f} ms)")
        except BaseException:  # noqa: BLE001
            fail(name, traceback.format_exc())

    lines.append("")
    lines.append("NewGen modules (optional, may not exist yet):")
    for name in OPTIONAL_NEWGEN_MODULES:
        parent = name.rsplit(".", 1)[0]
        if "." in name and not _module_exists(parent):
            lines.append(f"  SKIP  {name} (package not in this build)")
            continue
        if not _module_exists(name):
            lines.append(f"  SKIP  {name} (not in this build)")
            continue
        try:
            importlib.import_module(name)
            ok(name)
        except BaseException:  # noqa: BLE001
            fail(name, traceback.format_exc())

    lines.append("")
    lines.append("Optional third-party:")
    for name in OPTIONAL_THIRD_PARTY:
        try:
            importlib.import_module(name)
            ok(name)
        except BaseException as e:  # noqa: BLE001
            warn(f"{name}: {e!r}")

    lines.append("")
    lines.append("Runtime checks:")
    checks = [
        ("keyring backend is Windows Credential Manager", _check_keyring),
        ("sherpa_onnx native library loads", _check_sherpa),
        ("playwright driver (node) is bundled", _check_playwright),
        ("comtypes can generate UIAutomation wrappers", _check_comtypes),
        ("trafilatura extracts text (data files present)", _check_trafilatura),
        ("radios.ps1 ships next to newgen.executor", _check_radios),
        ("PyQt6 platform plugin (offscreen QApplication)", _check_qt),
    ]
    for label, fn in checks:
        try:
            detail = fn()
            ok(f"{label}{(': ' + detail) if detail else ''}")
        except BaseException:  # noqa: BLE001
            fail(label, traceback.format_exc())

    lines.append("")
    lines.append("All newgen submodules (informational):")
    bad = _import_all_newgen()
    if bad:
        for name, err in bad:
            warn(f"{name}: {err}")
    else:
        ok("every bundled newgen module imports")

    lines.append("")
    status = "PASS" if not failures else f"FAIL ({len(failures)} failure(s))"
    lines.append(f"Result: {status}, {len(warnings)} warning(s)")
    report = "\n".join(lines) + "\n"

    try:
        folder = Path.home() / ".newgen" / "logs"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "selftest.txt").write_text(report, encoding="utf-8")
    except OSError:
        pass
    try:
        sys.stdout.write(report)
        sys.stdout.flush()
    except Exception:  # noqa: BLE001
        pass
    return 0 if not failures else 1


def _check_keyring() -> str:
    import keyring
    from keyring.backends import Windows

    kr = keyring.get_keyring()
    # A ChainerBackend wraps the real ones; accept it only if the Windows backend is inside.
    backends = getattr(kr, "backends", [kr])
    if not any(isinstance(b, Windows.WinVaultKeyring) for b in backends):
        raise RuntimeError(f"keyring backend is {kr!r}, expected WinVaultKeyring")
    return type(kr).__module__ + "." + type(kr).__name__


def _check_sherpa() -> str:
    import sherpa_onnx

    # Touch the extension module; constructing a config needs no model files.
    sherpa_onnx.FeatureExtractorConfig()
    return os.path.dirname(sherpa_onnx.__file__)


def _check_playwright() -> str:
    from playwright._impl._driver import compute_driver_executable

    exe = compute_driver_executable()  # (node.exe, cli.js) in recent versions
    paths = [f"{p}" for p in (exe if isinstance(exe, tuple) else (exe,))]
    for p in paths:
        if not os.path.exists(p):
            raise FileNotFoundError(p)
    return paths[0]


def _check_comtypes() -> str:
    import comtypes.client

    mod = comtypes.client.GetModule("UIAutomationCore.dll")
    if not hasattr(mod, "IUIAutomation"):
        raise RuntimeError("generated module has no IUIAutomation")
    return getattr(mod, "__file__", "") or mod.__name__


def _check_trafilatura() -> str:
    import trafilatura

    html = ("<html><head><title>t</title></head><body><article><p>"
            + "NewGen packaging self-test paragraph with enough words to be kept. " * 6
            + "</p></article></body></html>")
    text = trafilatura.extract(html) or ""
    if "self-test" not in text:
        raise RuntimeError(f"unexpected extract result: {text[:80]!r}")
    return ""


def _check_radios() -> str:
    from newgen.executor import system_controls

    path = system_controls.RADIOS_SCRIPT
    if not path.is_file():
        raise FileNotFoundError(str(path))
    return ""


def _check_qt() -> str:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(["NewGen-selftest"])
    name = QApplication.platformName()
    app.quit()
    return name


def _import_all_newgen() -> list[tuple[str, str]]:
    """Import every newgen module bundled in this build; return (name, error) for failures."""
    import importlib
    import pkgutil

    import newgen

    bad: list[tuple[str, str]] = []
    for info in pkgutil.walk_packages(newgen.__path__, "newgen.", onerror=lambda n: bad.append((n, "walk failed"))):
        if info.name in ("newgen.__main__",):
            continue
        try:
            importlib.import_module(info.name)
        except BaseException as e:  # noqa: BLE001
            bad.append((info.name, f"{type(e).__name__}: {e}"))
    return bad


# ---------------------------------------------------------------------------


def main() -> int:
    multiprocessing.freeze_support()
    _fix_std_streams()

    argv = sys.argv[1:]
    if _looks_like_python_call(argv):
        return _run_as_python(argv)

    if getattr(sys, "frozen", False):
        try:
            os.chdir(_app_dir())
        except OSError:
            pass

    if "--selftest" in argv:
        return _selftest()

    from newgen.main import main as newgen_main

    newgen_main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
