# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for NewGen (one-folder, windowed).

Build (from the repo root):  .venv\\Scripts\\python.exe -m PyInstaller --clean --noconfirm packaging\\newgen.spec
Usually run through packaging\\build.ps1, which also self-tests the result and builds the installer.

Not bundled on purpose: models/ (downloaded by the in-app setup wizard into
%USERPROFILE%\\.newgen\\models), llama-server (downloaded into %USERPROFILE%\\.newgen\\bin),
.env, user data, Playwright browsers (the app drives the system Microsoft Edge), tesseract.exe.
"""

import re
from pathlib import Path

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
    copy_metadata,
)
from PyInstaller.utils.win32.versioninfo import (
    FixedFileInfo,
    StringFileInfo,
    StringStruct,
    StringTable,
    VarFileInfo,
    VarStruct,
    VSVersionInfo,
)

HERE = Path(SPECPATH).resolve()          # packaging/
ROOT = HERE.parent                        # repo root
SRC = ROOT / "src"

_init = (SRC / "newgen" / "__init__.py").read_text(encoding="utf-8")
VERSION = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', _init).group(1)
_nums = [int(n) for n in re.findall(r"\d+", VERSION)[:4]]
VERSION_TUPLE = tuple((_nums + [0, 0, 0, 0])[:4])


def _safe(fn, *args, **kwargs):
    """collect_* helpers raise if a distribution is missing; treat that as 'nothing to add'."""
    try:
        return fn(*args, **kwargs)
    except Exception as e:  # noqa: BLE001
        print(f"[newgen.spec] skipped {fn.__name__}{args}: {e}")
        return []


def _no_tests(name: str) -> bool:
    return ".tests" not in name and ".test_" not in name and not name.endswith(".conftest")


# ---------------------------------------------------------------------------
# Hidden imports: things imported lazily / dynamically that analysis can miss.
# ---------------------------------------------------------------------------
hiddenimports = []

# All of NewGen itself: many modules are imported from inside functions or by name.
hiddenimports += collect_submodules("newgen", filter=_no_tests, on_error="warn once")

hiddenimports += [
    # API keys live in Windows Credential Manager; keyring finds backends via entry points.
    "keyring.backends.Windows",
    "keyring.backends.chainer",
    "keyring.backends.fail",
    "keyring.backends.null",
    "win32ctypes.core",
    "win32ctypes.pywin32",
    "win32ctypes.pywin32.win32cred",
    "win32ctypes.core.ctypes._authentication",
    # pywin32 modules used inside functions
    "win32api", "win32con", "win32gui", "win32process", "win32clipboard", "pywintypes",
    # COM / UI Automation (comtypes generates comtypes.gen.* at runtime: it needs its code generator)
    "comtypes.client", "comtypes.client._generate", "comtypes.client._code_cache",
    "comtypes.stream", "comtypes.persist", "comtypes.typeinfo", "comtypes.automation",
    # Windows audio volume (pycaw) / brightness (WMI-backed)
    "pycaw.pycaw", "pycaw.utils", "pycaw.constants",
    "screen_brightness_control.windows", "wmi",
    # misc lazily-imported
    "qasync", "pyaudio", "keyboard", "aiosqlite", "pypdf", "docx", "dotenv",
    "PIL.ImageGrab", "mss.windows", "pyautogui", "pytesseract", "imagehash", "pywt",
]
hiddenimports += collect_submodules("comtypes", filter=lambda n: not n.startswith("comtypes.gen.") and _no_tests(n)
                                    and not n.startswith("comtypes.test"))
hiddenimports += collect_submodules("google.genai", filter=_no_tests)
hiddenimports += collect_submodules("anthropic", filter=_no_tests)
hiddenimports += collect_submodules("httpx2", filter=_no_tests)
hiddenimports += collect_submodules("httpcore2", filter=_no_tests)
hiddenimports += collect_submodules("typesafe_sdk", filter=_no_tests)
hiddenimports += collect_submodules("sherpa_onnx", filter=_no_tests)
hiddenimports += collect_submodules("playwright", filter=lambda n: _no_tests(n) and ".driver" not in n)
hiddenimports += collect_submodules("trafilatura", filter=_no_tests)
hiddenimports += collect_submodules("model2vec", filter=_no_tests)
hiddenimports += collect_submodules("screen_brightness_control", filter=_no_tests)
hiddenimports += _safe(collect_submodules, "mcp", filter=lambda n: _no_tests(n) and not n.startswith("mcp.cli"))

# ---------------------------------------------------------------------------
# Data files / native libraries
# ---------------------------------------------------------------------------
datas = []
binaries = []

# NewGen's own non-Python files (radios.ps1, and anything else that is not source code).
for f in (SRC / "newgen").rglob("*"):
    if f.is_file() and f.suffix not in (".py", ".pyc", ".pyo") and "__pycache__" not in f.parts:
        datas.append((str(f), str(f.parent.relative_to(SRC))))

# sherpa-onnx: _sherpa_onnx.pyd + onnxruntime.dll + sherpa-onnx-*.dll live in sherpa_onnx/lib.
# Keep them together in that folder so the .pyd finds its own onnxruntime.dll.
binaries += collect_dynamic_libs("sherpa_onnx", destdir=None)

# Playwright: the Node driver (node.exe + package/) - not the browsers.
datas += collect_data_files("playwright", include_py_files=False,
                            includes=["driver/**/*"], excludes=["**/__pycache__/**"])

# Packages that read data files that ship inside them.
for pkg in ("trafilatura", "justext", "courlan", "htmldate", "tld", "dateparser", "certifi",
            "google.genai", "anthropic", "typesafe_sdk", "model2vec", "tokenizers", "screen_brightness_control",
            "docx", "pycaw", "babel", "tzdata", "lxml"):
    datas += _safe(collect_data_files, pkg, excludes=["**/tests/**", "**/__pycache__/**", "**/*.pyi"])

# Packages that look up their own (or others') version via importlib.metadata at runtime.
for dist in ("typesafe-sdk", "httpx2", "httpcore2", "httpx", "httpcore", "trafilatura", "model2vec",
             "google-genai", "google-auth", "anthropic", "huggingface_hub", "tokenizers", "safetensors",
             "numpy", "keyring", "jaraco.classes", "jaraco.functools", "jaraco.context", "pydantic",
             "pydantic_core", "mcp", "mcp-types", "playwright", "tqdm", "requests", "filelock", "packaging",
             "regex", "pyyaml", "sherpa_onnx", "newgen"):
    datas += _safe(copy_metadata, dist)

# ---------------------------------------------------------------------------
# Excludes: dev tools, heavy optional engines NewGen does not use in the packaged app.
# ---------------------------------------------------------------------------
excludes = [
    # dev / test
    "pytest", "_pytest", "pytest_asyncio", "pytest_cov", "pytest_timeout", "coverage", "mypy", "mypyc",
    "ruff", "IPython", "jupyter", "notebook", "PyInstaller", "pyinstaller_hooks_contrib",
    "_pyinstaller_hooks_contrib", "tkinter", "_tkinter", "turtle", "idlelib", "lib2to3", "pydoc_data",
    # heavy engines that are not part of the packaged app
    "torch", "torchaudio", "torchvision", "tensorflow", "whisper", "llama_cpp", "nvidia",
    "matplotlib", "pandas", "sklearn", "openwakeword", "onnxruntime", "piper", "sentencepiece",
    "speechbrain", "audiomentations", "torch_audiomentations",
    # Qt modules NewGen does not use (only QtCore/QtGui/QtWidgets)
    "PyQt5", "PySide2", "PySide6",
    "PyQt6.QtWebEngine", "PyQt6.QtWebEngineCore", "PyQt6.QtWebEngineWidgets", "PyQt6.QtWebEngineQuick",
    "PyQt6.QtWebChannel", "PyQt6.QtWebSockets", "PyQt6.QtQml", "PyQt6.QtQuick", "PyQt6.QtQuick3D",
    "PyQt6.QtQuickWidgets", "PyQt6.QtMultimedia", "PyQt6.QtMultimediaWidgets", "PyQt6.QtSpatialAudio",
    "PyQt6.QtTextToSpeech", "PyQt6.Qt3DCore", "PyQt6.Qt3DRender", "PyQt6.Qt3DInput", "PyQt6.Qt3DLogic",
    "PyQt6.Qt3DExtras", "PyQt6.Qt3DAnimation", "PyQt6.QtCharts", "PyQt6.QtDataVisualization",
    "PyQt6.QtGraphs", "PyQt6.QtGraphsWidgets", "PyQt6.QtDesigner", "PyQt6.QtHelp", "PyQt6.QtPdf",
    "PyQt6.QtPdfWidgets", "PyQt6.QtBluetooth", "PyQt6.QtNfc", "PyQt6.QtPositioning", "PyQt6.QtSensors",
    "PyQt6.QtSerialPort", "PyQt6.QtRemoteObjects", "PyQt6.QtSql", "PyQt6.QtTest", "PyQt6.QtOpenGL",
    "PyQt6.QtOpenGLWidgets", "PyQt6.QtSvgWidgets", "PyQt6.QAxContainer", "PyQt6.uic",
]

a = Analysis(
    [str(HERE / "launcher.py")],
    pathex=[str(SRC)],
    binaries=binaries,
    datas=datas,
    hiddenimports=sorted(set(hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

# Drop bulky Qt files that the hooks pull in but NewGen never uses.
_DROP_PREFIXES = (
    "PyQt6/Qt6/translations/qtwebengine",
    "PyQt6/Qt6/qml",
)
_DROP_DLLS = {"opengl32sw.dll", "qt6quick.dll", "qt6qml.dll", "qt6qmlmodels.dll", "qt6pdf.dll",
              "qt6virtualkeyboard.dll", "qt6qmlmeta.dll", "qt6qmlworkerscript.dll"}


def _keep(entry) -> bool:
    dest = entry[0].replace("\\", "/")
    if dest.startswith(_DROP_PREFIXES):
        return False
    return dest.rsplit("/", 1)[-1].lower() not in _DROP_DLLS


a.binaries = [b for b in a.binaries if _keep(b)]
a.datas = [d for d in a.datas if _keep(d)]

pyz = PYZ(a.pure)

version_info = VSVersionInfo(
    ffi=FixedFileInfo(filevers=VERSION_TUPLE, prodvers=VERSION_TUPLE, mask=0x3F, flags=0x0,
                      OS=0x40004, fileType=0x1, subtype=0x0, date=(0, 0)),
    kids=[
        StringFileInfo([
            StringTable("040904B0", [
                StringStruct("CompanyName", "NewGen"),
                StringStruct("FileDescription", "NewGen desktop assistant"),
                StringStruct("FileVersion", VERSION),
                StringStruct("InternalName", "NewGen"),
                StringStruct("LegalCopyright", "NewGen"),
                StringStruct("OriginalFilename", "NewGen.exe"),
                StringStruct("ProductName", "NewGen"),
                StringStruct("ProductVersion", VERSION),
            ])
        ]),
        VarFileInfo([VarStruct("Translation", [0x0409, 1200])]),
    ],
)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="NewGen",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=str(HERE / "newgen.ico"),
    version=version_info,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="NewGen",
)
