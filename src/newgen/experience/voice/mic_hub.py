"""One shared microphone for everything that listens: the "Hey NewGen" spotter, command
recording and barge-in.

On Windows the hub reads Windows' echo-cancelled microphone (windows_aec.py): NewGen's own
voice, music and videos are removed, so "Hey NewGen" works while NewGen is talking. If the
echo canceller can't start, it falls back to a plain PyAudio stream.

Each listener calls `open_stream()` and gets an object with the PyAudio input-stream methods
it already uses (`read(n, exception_on_overflow=False)`, `stop_stream()`, `close()`), so
callers don't change. Audio is 16 kHz mono 16-bit.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Any, Callable

logger = logging.getLogger(__name__)

CHUNK = 160  # 10 ms pieces from the source


class _Stream:
    """One listener's view of the shared mic (PyAudio-stream compatible)."""

    def __init__(self, hub: MicHub) -> None:
        self._hub = hub
        self._queue: queue.Queue[bytes] = queue.Queue(maxsize=500)  # ~5 s; older audio is dropped
        self._buf = bytearray()
        self.closed = False

    def _push(self, data: bytes) -> None:
        try:
            self._queue.put_nowait(data)
        except queue.Full:  # a slow reader: drop the oldest piece, keep the newest
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            self._queue.put_nowait(data)

    def read(self, frames: int, exception_on_overflow: bool = False) -> bytes:
        need = frames * 2
        while len(self._buf) < need:
            if self.closed:
                raise OSError("Stream closed")
            try:
                self._buf += self._queue.get(timeout=2.0)
            except queue.Empty as e:
                raise OSError("No audio from the microphone") from e
        data, self._buf = bytes(self._buf[:need]), self._buf[need:]
        return data

    def stop_stream(self) -> None:
        pass

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._hub._unsubscribe(self)


class MicHub:
    def __init__(self, use_echo_cancel: bool = True, source_factory: Callable[[], Any] | None = None) -> None:
        self.use_echo_cancel = use_echo_cancel
        self._source_factory = source_factory
        self._streams: list[_Stream] = []
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._ready = threading.Event()
        self.echo_cancelled = False
        self.error = ""

    # ---- public
    def open_stream(self) -> _Stream:
        self._ensure_running()
        stream = _Stream(self)
        with self._lock:
            self._streams.append(stream)
        return stream

    def start(self) -> None:
        self._ensure_running()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(2.0)
        self._thread = None

    # ---- internals
    def _unsubscribe(self, stream: _Stream) -> None:
        with self._lock:
            if stream in self._streams:
                self._streams.remove(stream)

    def _ensure_running(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._ready.clear()
        self._thread = threading.Thread(target=self._run, name="newgen-mic", daemon=True)
        self._thread.start()
        self._ready.wait(5.0)  # the first open takes ~0.3 s

    def _open_source(self) -> tuple[Callable[[int], bytes], Callable[[], None]]:
        if self._source_factory is not None:
            src = self._source_factory()
            return src.read, getattr(src, "close", lambda: None)
        if self.use_echo_cancel:
            try:
                from newgen.experience.voice.windows_aec import EchoCancelledMic

                mic = EchoCancelledMic()
                mic.open()
                self.echo_cancelled = True
                return mic.read, mic.close
            except Exception as e:
                self.error = str(e)
                logger.warning("Echo cancelling unavailable (%s); using the plain microphone", e)
        import pyaudio

        pa = pyaudio.PyAudio()
        stream = pa.open(format=pyaudio.paInt16, channels=1, rate=16000, input=True, frames_per_buffer=CHUNK * 3)

        def close() -> None:
            stream.stop_stream()
            stream.close()
            pa.terminate()

        self.echo_cancelled = False
        return (lambda n: stream.read(n, exception_on_overflow=False)), close

    ECHO_CANCEL_RETRY_SECONDS = 120.0

    def _retry_echo_cancel(self) -> tuple[Callable[[int], bytes], Callable[[], None]] | None:
        try:
            from newgen.experience.voice.windows_aec import EchoCancelledMic

            mic = EchoCancelledMic()
            mic.open()
        except Exception as e:
            logger.debug("Echo cancelling still unavailable: %s", e)
            return None
        try:
            for _ in range(3):  # it must really deliver audio, not just open
                mic.read(CHUNK, timeout=0.6)
        except Exception as e:
            logger.debug("Echo cancelling still not delivering audio: %s", e)
            mic.close()
            return None
        logger.info("Echo cancelling is working again")
        self.echo_cancelled = True
        self.use_echo_cancel = True
        self.error = ""
        return mic.read, mic.close

    def _run(self) -> None:
        try:
            read, close = self._open_source()
        except Exception as e:
            self.error = str(e)
            logger.error("Microphone unavailable: %s", e)
            self._ready.set()
            return
        self._ready.set()
        failures = 0
        wants_echo_cancel = self.use_echo_cancel and self._source_factory is None
        next_retry = 0.0
        try:
            while not self._stop.is_set():
                if wants_echo_cancel and not self.echo_cancelled and time.monotonic() >= next_retry:
                    # Fell back to the plain mic earlier (e.g. the browser grabbed the audio device for
                    # a moment): try the echo canceller again now and then.
                    if next_retry:
                        swapped = self._retry_echo_cancel()
                        if swapped is not None:
                            try:
                                close()
                            except Exception:
                                pass
                            read, close = swapped
                    next_retry = time.monotonic() + self.ECHO_CANCEL_RETRY_SECONDS
                try:
                    data = read(CHUNK)
                    failures = 0
                except Exception as e:
                    failures += 1
                    if failures == 1 or failures % 50 == 0:
                        logger.warning("Microphone read failed: %s", e)
                    if failures >= 3 and self.echo_cancelled and self._source_factory is None:
                        # The echo canceller stopped delivering audio: keep listening without it.
                        logger.warning("Echo cancelling stopped working; switching to the plain microphone")
                        try:
                            close()
                        except Exception:
                            pass
                        self.use_echo_cancel = False
                        self.error = str(e)
                        read, close = self._open_source()
                        failures = 0
                        continue
                    self._stop.wait(0.2)
                    continue
                with self._lock:
                    streams = list(self._streams)
                for s in streams:
                    s._push(data)
        finally:
            try:
                close()
            except Exception:
                pass
