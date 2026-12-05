"""Local model served by llama.cpp's `llama-server` (OpenAI-compatible HTTP API).

Why a server instead of in-process llama-cpp-python:
  - native tool calling (`--jinja`), constrained only once a tool call starts
  - prompt-prefix caching across requests (the system prompt + tools are read once)
  - async HTTP, so model calls never block the UI event loop
  - official builds pick CPU code at runtime (no AVX-512 crash)

`LlamaServerProcess` starts/stops the server; `LlamaServerChat` streams chat
completions from it. Install the server with `python scripts/install_llama_server.py`.
"""

from __future__ import annotations

import asyncio
import atexit
import logging
import os
import socket
import subprocess
import time
from pathlib import Path
from typing import Any, AsyncGenerator

import httpx

from newgen.providers.chat import ChatEvent, ChatModelError
from newgen.providers.openai_stream import clean_message, stream_chat_completions

logger = logging.getLogger(__name__)

DEFAULT_SERVER_PATH = Path.home() / ".newgen" / "bin" / "llama.cpp" / "llama-server.exe"
LOG_PATH = Path.home() / ".newgen" / "logs" / "llama-server.log"


def find_server(explicit: str = "") -> Path | None:
    """Locate llama-server: explicit path, NEWGEN_LLAMA_SERVER, the default install, or PATH."""
    import shutil

    for candidate in (explicit, os.environ.get("NEWGEN_LLAMA_SERVER", ""), str(DEFAULT_SERVER_PATH)):
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    found = shutil.which("llama-server")
    return Path(found) if found else None


PID_PATH = Path.home() / ".newgen" / "llama-server.pid"


def _write_pid(pid: int) -> None:
    """Record the server and the NewGen process that owns it ("<server pid> <owner pid>")."""
    try:
        PID_PATH.parent.mkdir(parents=True, exist_ok=True)
        PID_PATH.write_text(f"{pid} {os.getpid()}")
    except OSError:
        pass


def _image_name(pid: int) -> str:
    """Lower-case executable name of a running process, or "" if it isn't running."""
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                         capture_output=True, text=True, timeout=5,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    first = out.strip().splitlines()[0] if out.strip() else ""
    return first.split(",")[0].strip('"').lower() if first.startswith('"') else ""


def _stop_stale_server() -> None:
    """Kill a llama-server left behind by a NewGen that died without shutting it down.

    Only when its owner is gone: a server whose NewGen is still running (another
    window, the CLI, a benchmark) is in use and must not be touched.
    """
    if os.name != "nt":
        return
    try:
        parts = PID_PATH.read_text().split()
        pid = int(parts[0])
        owner = int(parts[1]) if len(parts) > 1 else 0
    except (OSError, ValueError, IndexError):
        return
    try:
        if owner and owner != os.getpid() and _image_name(owner).startswith(("python", "newgen")):
            logger.warning("Another NewGen (pid %d) is running its own llama-server; both share the GPU", owner)
            return
        if "llama-server" in _image_name(pid):
            subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True, timeout=5,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            logger.warning("Stopped a leftover llama-server (pid %d) from an earlier run", pid)
    except Exception as e:
        logger.debug("Stale server check failed: %s", e)
    try:
        PID_PATH.unlink()
    except OSError:
        pass


def _kill_with_parent(proc: subprocess.Popen[bytes]) -> Any:
    """Put `proc` in a Windows job object that is killed when this process exits. Returns the handle."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [(n, ctypes.c_ulonglong) for n in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class BASIC_LIMITS(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class EXTENDED_LIMITS(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", BASIC_LIMITS), ("IoInfo", IO_COUNTERS),
                        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = EXTENDED_LIMITS()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        JobObjectExtendedLimitInformation = 9
        if not kernel32.SetInformationJobObject(wintypes.HANDLE(job), JobObjectExtendedLimitInformation,
                                                ctypes.byref(info), ctypes.sizeof(info)):
            return None
        if not kernel32.AssignProcessToJobObject(wintypes.HANDLE(job), wintypes.HANDLE(int(proc._handle))):  # type: ignore[attr-defined]
            return None
        return job  # keep the handle open for our lifetime; Windows closes it when we exit
    except Exception as e:
        logger.debug("Could not tie llama-server to this process: %s", e)
        return None


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class LlamaServerProcess:
    """Runs llama-server as a child process for the app's lifetime."""

    def __init__(
        self,
        server_path: Path | str,
        model_path: Path | str,
        *,
        ctx_size: int = 8192,
        gpu_layers: int | None = -1,
        port: int | None = None,
        reasoning: bool = False,
        extra_args: list[str] | None = None,
        log_path: Path | None = None,
    ) -> None:
        self.server_path = Path(server_path)
        self.model_path = Path(model_path)
        self.ctx_size = ctx_size
        self.gpu_layers = gpu_layers
        self.port = port or _free_port()
        self.reasoning = reasoning
        self.extra_args = list(extra_args or [])
        self.log_path = log_path or LOG_PATH
        self._proc: subprocess.Popen[bytes] | None = None
        self._job: Any = None
        self._log_file: Any = None
        self._ready = False
        self.load_seconds: float | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def command(self) -> list[str]:
        cmd = [
            str(self.server_path), "-m", str(self.model_path),
            "--host", "127.0.0.1", "--port", str(self.port),
            "-c", str(self.ctx_size),
            "-np", "1",                     # one conversation at a time: all context for it
            "--jinja",                      # model's own chat template, native tool calls
            "--reasoning", "on" if self.reasoning else "off",
            "--cache-reuse", "256",         # reuse cached prompt chunks across requests
            # Hybrid models (e.g. Qwen3.5) can only resume from saved checkpoints; the default
            # spacing (8192 tokens) is longer than our whole prompt, so nothing was ever reused.
            "--checkpoint-min-step", "256",
            "--no-webui",
        ]
        # None: let --fit size it to VRAM (cautious; may leave layers on the CPU).
        # -1: every layer on the GPU (fastest when the model fits). N: exactly N layers.
        if self.gpu_layers is not None:
            cmd += ["-ngl", "999" if self.gpu_layers < 0 else str(self.gpu_layers)]
        return cmd + self.extra_args

    def start(self) -> None:
        """Start the process (returns immediately; use wait_ready / ensure_ready)."""
        if self.running:
            return
        if not self.server_path.is_file():
            raise FileNotFoundError(f"llama-server not found at {self.server_path}")
        if not self.model_path.is_file():
            raise FileNotFoundError(f"model not found at {self.model_path}")
        _stop_stale_server()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = open(self.log_path, "ab")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._started_at = time.monotonic()
        self._proc = subprocess.Popen(self.command(), stdout=self._log_file, stderr=subprocess.STDOUT,
                                      stdin=subprocess.DEVNULL, creationflags=flags)
        atexit.register(self.stop)
        # If NewGen is killed (crash, Task Manager), atexit never runs; a leftover server keeps
        # its VRAM and makes the next one spill into slow shared memory. The job object makes
        # Windows kill the server together with this process.
        self._job = _kill_with_parent(self._proc)
        _write_pid(self._proc.pid)
        logger.info("Started llama-server (pid %s) on port %d with %s", self._proc.pid, self.port, self.model_path.name)

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _health(self) -> bool:
        try:
            return httpx.get(f"{self.base_url}/health", timeout=1.0).status_code == 200
        except httpx.HTTPError:
            return False

    def wait_ready(self, timeout: float = 180.0) -> bool:
        """Block until the model is loaded (or the process died / timed out)."""
        if self._ready:
            return True
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not self.running:
                logger.error("llama-server exited (code %s); see %s", self._proc and self._proc.poll(), self.log_path)
                return False
            if self._health():
                self._ready = True
                self.load_seconds = round(time.monotonic() - self._started_at, 1)
                logger.info("llama-server ready in %.1fs", self.load_seconds)
                return True
            time.sleep(0.25)
        return False

    async def ensure_ready(self, timeout: float = 180.0) -> bool:
        if self._ready and self.running:
            return True
        if not self.running:
            self._ready = False
            self.start()
        return await asyncio.to_thread(self.wait_ready, timeout)

    def stop(self) -> None:
        pid = self._proc.pid if self._proc is not None else None
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None
        self._ready = False
        try:  # remove the record only if it is ours (another NewGen may have written its own)
            if pid is not None and PID_PATH.read_text().split()[0] == str(pid):
                PID_PATH.unlink()
        except (OSError, IndexError):
            pass
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None


class LlamaServerChat:
    """Streams chat completions (with tool calls) from a llama-server."""

    def __init__(
        self,
        process: LlamaServerProcess | None = None,
        *,
        base_url: str = "",
        model_name: str = "",
        request_timeout: float = 180.0,
        sampling: dict[str, Any] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if process is None and not base_url:
            raise ValueError("Give a LlamaServerProcess or a base_url")
        self._process = process
        self._base_url = base_url
        self._model_name = model_name or (process.model_path.stem if process else "local")
        self._timeout = request_timeout
        # Non-thinking sampling suited to tool use; per-model tuning can override.
        self._sampling = {"top_p": 0.9, "top_k": 20, "min_p": 0.0, **(sampling or {})}
        self.last_timings: dict[str, Any] = {}
        self._transport = transport  # tests inject httpx.MockTransport

    @property
    def context_tokens(self) -> int | None:
        """The server's context window (the agent loop fits requests into it)."""
        return int(self._process.ctx_size) if self._process is not None else None

    @property
    def name(self) -> str:
        return f"local:{self._model_name}"

    @property
    def is_local(self) -> bool:
        return True

    @property
    def base_url(self) -> str:
        return self._process.base_url if self._process else self._base_url

    def is_available(self) -> bool:
        if self._process is not None:
            return self._process.running
        return True

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.3,
    ) -> AsyncGenerator[ChatEvent, None]:
        if self._process is not None and not await self._process.ensure_ready():
            raise ChatModelError("Local model server failed to start; see ~/.newgen/logs/llama-server.log",
                                 transient=False)
        body: dict[str, Any] = {
            "messages": [_clean_message(m) for m in messages],
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": max_tokens,
            "temperature": temperature,
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
            **self._sampling,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
            body["parallel_tool_calls"] = True

        async for event in stream_chat_completions(
                f"{self.base_url}/v1/chat/completions", body, label="llama-server",
                timeout=self._timeout, transport=self._transport, timings=self.last_timings):
            yield event


_clean_message = clean_message  # kept for older imports
