# Packaging NewGen for Windows

Produces a single installer, `dist\NewGen-Setup-<version>.exe`, that you can send to someone else.

## Prerequisites (build machine)

- The project venv at `.venv` (Python 3.12) with NewGen installed (`pip install -e .`) and `pyinstaller`.
- Inno Setup 6, for the installer: `winget install --id JRSoftware.InnoSetup -e`
  (without it the build still produces the `dist\NewGen` app folder, just no setup exe).

## Build

From the repo root:

```powershell
powershell -ExecutionPolicy Bypass -File packaging\build.ps1
```

The script:

1. regenerates `packaging\newgen.ico` if it's missing (`make_icon.py`),
2. runs PyInstaller with `packaging\newgen.spec` (clean, one-folder, windowed) into `dist\NewGen\`,
3. runs `dist\NewGen\NewGen.exe --selftest`, prints `%USERPROFILE%\.newgen\logs\selftest.txt`
   and stops if any required module, DLL or data file is missing,
4. compiles `packaging\newgen.iss` with `ISCC.exe /DAppVersion=<newgen.__version__>`,
5. prints the size of `dist\NewGen` and of the setup exe.

`-SkipInstaller` stops after step 3; `-SkipSelfTest` skips step 3.

## Output

| File | What it is |
| --- | --- |
| `dist\NewGen\` | the app (`NewGen.exe` + `_internal\`) — runnable as-is |
| `dist\NewGen-Setup-<version>.exe` | per-user installer (no admin): installs to `%LOCALAPPDATA%\Programs\NewGen`, Start-menu shortcut, optional desktop shortcut, "Launch NewGen" at the end, registered uninstaller |

Uninstalling removes the program but **keeps `%USERPROFILE%\.newgen`** (models, settings,
memories) and the API keys in Windows Credential Manager.

## Bundled vs downloaded at first run

Bundled in the installer: Python runtime, PyQt6, NewGen, the speech runtime (sherpa-onnx +
its ONNX Runtime DLL), Gemini/Anthropic SDKs, keyring, Playwright's driver (Node), comtypes,
trafilatura, model2vec/tokenizers, and the other Python libraries NewGen imports.

Downloaded/handled by the in-app setup wizard on first launch, into `%USERPROFILE%\.newgen`:

- AI models (local LLM, Parakeet STT, Kokoro TTS, keyword spotter, Silero VAD, embedding model) → `models\`
- `llama-server.exe` (llama.cpp) → `bin\llama.cpp\`
- API keys → Windows Credential Manager

Not bundled, used from the system if present: Microsoft Edge (browser automation runs it via
Playwright's `channel="msedge"`), Tesseract OCR (`tesseract.exe`).

Left out on purpose to keep the download small: openWakeWord (+ scikit-learn, onnxruntime
package), piper-tts, llama-cpp-python, whisper, torch. NewGen falls back gracefully without them
(the default wake word uses the sherpa-onnx keyword spotter, TTS uses Kokoro).

## Debugging a frozen build

- `NewGen.exe --selftest` writes `%USERPROFILE%\.newgen\logs\selftest.txt`.
- The app log is `%USERPROFILE%\.newgen\logs\newgen.log`.
- `NewGen.exe -c "print(1)"` / `NewGen.exe -m module` / `NewGen.exe script.py` run Python code
  with the bundled interpreter (this is what NewGen's own "run Python" tool uses when frozen).
