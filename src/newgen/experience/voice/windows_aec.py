"""Echo-cancelled microphone via Windows' built-in Voice Capture DSP (the one Teams/Skype use).

Laptop speakers and mic sit centimetres apart: while NewGen talks (or a video plays) the mic
hears that sound louder than the user, and "Hey NewGen" can't be heard over it. Measured on
this project's laptop, a software echo canceller fed with NewGen's own TTS removed only 5 dB:
the Realtek output path changes the sound too much. Windows' DSP works at the driver level on
whatever the speakers actually play, so it also removes music and video sound.

The DSP (CLSID_CWMAudioAEC, a DirectX Media Object) runs in "source mode": it opens the
default microphone and the default speakers' loopback itself, and `read()` returns 16 kHz mono
16-bit PCM with the echo removed. COM is driven with raw vtable calls (no extra packages).
"""

from __future__ import annotations

import ctypes
import logging
import sys
import threading
import time
import uuid
from ctypes import POINTER, byref, c_int16, c_long, c_ubyte, c_uint32, c_uint64, c_void_p, c_ushort
from typing import Any

logger = logging.getLogger(__name__)

HRESULT = c_long
DWORD = c_uint32


class GUID(ctypes.Structure):
    _fields_ = [("Data1", c_uint32), ("Data2", c_ushort), ("Data3", c_ushort), ("Data4", c_ubyte * 8)]

    @classmethod
    def of(cls, text: str) -> GUID:
        g = cls()
        ctypes.memmove(byref(g), uuid.UUID(text).bytes_le, 16)
        return g


CLSID_CWMAudioAEC = GUID.of("745057c7-f353-4f2d-a7ee-58434477730e")
IID_IMediaObject = GUID.of("d8ad0f58-5494-4102-97c5-ec798e59bcf4")
IID_IPropertyStore = GUID.of("886d8eeb-8cf2-4446-8d02-cdba1dbdcf99")
IID_IMediaBuffer = GUID.of("59eff8b9-938c-4a26-82f2-95cb84cdc837")
IID_IUnknown = GUID.of("00000000-0000-0000-c000-000000000046")
MEDIATYPE_Audio = GUID.of("73647561-0000-0010-8000-00aa00389b71")
MEDIASUBTYPE_PCM = GUID.of("00000001-0000-0010-8000-00aa00389b71")
FORMAT_WaveFormatEx = GUID.of("05589f81-c356-11ce-bf01-00aa0055595a")
_AEC_PROPS = "6f52c567-0360-4bd2-9617-ccbf1421c939"   # MFPKEY_WMAAECMA_* (pid 2 = SYSTEM_MODE, ...)
PID_SYSTEM_MODE, PID_DMO_SOURCE_MODE, PID_DEVICE_INDEXES = 2, 3, 4
CLSID_MMDeviceEnumerator = GUID.of("bcde0395-e52f-467c-8e3d-c4579291692e")
IID_IMMDeviceEnumerator = GUID.of("a95664d2-9614-4f35-a746-de8db63617e6")
E_RENDER, E_CAPTURE, E_CONSOLE, DEVICE_STATE_ACTIVE = 0, 1, 0, 1
SINGLE_CHANNEL_AEC = 0
DMO_OUTPUT_DATA_BUFFERF_INCOMPLETE = 0x01000000
S_FALSE = 1


class PROPERTYKEY(ctypes.Structure):
    _fields_ = [("fmtid", GUID), ("pid", DWORD)]


class PROPVARIANT(ctypes.Structure):
    _fields_ = [("vt", c_ushort), ("r1", c_ushort), ("r2", c_ushort), ("r3", c_ushort),
                ("value", c_uint64), ("pad", c_uint64)]


class WAVEFORMATEX(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("wFormatTag", c_ushort), ("nChannels", c_ushort), ("nSamplesPerSec", c_uint32),
                ("nAvgBytesPerSec", c_uint32), ("nBlockAlign", c_ushort), ("wBitsPerSample", c_ushort),
                ("cbSize", c_ushort)]


class DMO_MEDIA_TYPE(ctypes.Structure):
    _fields_ = [("majortype", GUID), ("subtype", GUID), ("bFixedSizeSamples", ctypes.c_int),
                ("bTemporalCompression", ctypes.c_int), ("lSampleSize", c_uint32), ("formattype", GUID),
                ("pUnk", c_void_p), ("cbFormat", c_uint32), ("pbFormat", c_void_p)]


class DMO_OUTPUT_DATA_BUFFER(ctypes.Structure):
    _fields_ = [("pBuffer", c_void_p), ("dwStatus", DWORD), ("rtTimestamp", ctypes.c_longlong),
                ("rtTimelength", ctypes.c_longlong)]


def _vcall(obj: c_void_p, index: int, *args: Any, argtypes: tuple[Any, ...] = ()) -> int:
    """Call method `index` of a COM object's vtable."""
    vtable = ctypes.cast(obj, POINTER(POINTER(c_void_p))).contents
    fn = ctypes.WINFUNCTYPE(HRESULT, c_void_p, *argtypes)(vtable[index])
    return fn(obj, *args)


def _check(hr: int, what: str) -> None:
    if hr < 0:
        raise OSError(f"{what} failed (HRESULT 0x{hr & 0xFFFFFFFF:08X})")


def default_device_indexes() -> tuple[int, int]:
    """(mic, speakers): positions of Windows' default devices among the active endpoints, which is
    how the echo canceller numbers devices. Needs COM initialised on this thread."""
    enum = c_void_p()
    _check(ctypes.windll.ole32.CoCreateInstance(byref(CLSID_MMDeviceEnumerator), None, 1,
                                                byref(IID_IMMDeviceEnumerator), byref(enum)),
           "Listing audio devices")
    try:
        return _index_of_default(enum, E_CAPTURE), _index_of_default(enum, E_RENDER)
    finally:
        _vcall(enum, 2)


def _device_id(device: c_void_p) -> str:
    text = ctypes.c_wchar_p()
    _check(_vcall(device, 5, byref(text), argtypes=(POINTER(ctypes.c_wchar_p),)), "IMMDevice.GetId")
    try:
        return text.value or ""
    finally:
        ctypes.windll.ole32.CoTaskMemFree(text)


def _index_of_default(enum: c_void_p, flow: int) -> int:
    default = c_void_p()
    _check(_vcall(enum, 4, flow, E_CONSOLE, byref(default), argtypes=(DWORD, DWORD, POINTER(c_void_p))),
           "GetDefaultAudioEndpoint")
    try:
        wanted = _device_id(default)
    finally:
        _vcall(default, 2)
    collection = c_void_p()
    _check(_vcall(enum, 3, flow, DEVICE_STATE_ACTIVE, byref(collection),
                  argtypes=(DWORD, DWORD, POINTER(c_void_p))), "EnumAudioEndpoints")
    try:
        count = c_uint32()
        _check(_vcall(collection, 3, byref(count), argtypes=(POINTER(c_uint32),)), "IMMDeviceCollection.GetCount")
        for i in range(count.value):
            device = c_void_p()
            _check(_vcall(collection, 4, i, byref(device), argtypes=(c_uint32, POINTER(c_void_p))),
                   "IMMDeviceCollection.Item")
            try:
                if _device_id(device) == wanted:
                    return i
            finally:
                _vcall(device, 2)
    finally:
        _vcall(collection, 2)
    return 0


class _MediaBuffer:
    """A minimal IMediaBuffer implemented with a ctypes vtable (the DSP writes audio into it)."""

    def __init__(self, size: int) -> None:
        self.data = (c_ubyte * size)()
        self.length = 0
        self.size = size
        self._refs = 1
        QI = ctypes.WINFUNCTYPE(HRESULT, c_void_p, POINTER(GUID), POINTER(c_void_p))
        REF = ctypes.WINFUNCTYPE(c_uint32, c_void_p)
        SETLEN = ctypes.WINFUNCTYPE(HRESULT, c_void_p, DWORD)
        MAXLEN = ctypes.WINFUNCTYPE(HRESULT, c_void_p, POINTER(DWORD))
        GETBUF = ctypes.WINFUNCTYPE(HRESULT, c_void_p, POINTER(c_void_p), POINTER(DWORD))

        def query(this: int, iid: Any, out: Any) -> int:
            wanted = bytes(iid.contents)
            if wanted in (bytes(IID_IMediaBuffer), bytes(IID_IUnknown)):
                out[0] = this
                self._refs += 1
                return 0
            out[0] = None
            return -2147467262  # E_NOINTERFACE

        def add_ref(this: int) -> int:
            self._refs += 1
            return self._refs

        def release(this: int) -> int:
            self._refs -= 1
            return self._refs

        def set_length(this: int, n: int) -> int:
            self.length = int(n)
            return 0

        def max_length(this: int, out: Any) -> int:
            out[0] = self.size
            return 0

        def get_buffer(this: int, buf: Any, length: Any) -> int:
            if buf:
                buf[0] = ctypes.cast(self.data, c_void_p)
            if length:
                length[0] = self.length
            return 0

        self._fns = [QI(query), REF(add_ref), REF(release), SETLEN(set_length), MAXLEN(max_length),
                     GETBUF(get_buffer)]
        self._vtable = (c_void_p * 6)(*[ctypes.cast(f, c_void_p) for f in self._fns])
        self._obj = (c_void_p * 1)(ctypes.cast(self._vtable, c_void_p))
        self.ptr = ctypes.cast(self._obj, c_void_p)


class EchoCancelledMic:
    """16 kHz mono echo-cancelled microphone (default mic + default speakers)."""

    SAMPLE_RATE = 16000

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise OSError("The Windows echo canceller is only available on Windows")
        self._dmo = c_void_p()
        self._buffer = _MediaBuffer(self.SAMPLE_RATE * 2)  # up to 1 s per read
        self._pending = bytearray()
        self._lock = threading.Lock()
        self._open = False

    def open(self) -> None:
        ole32 = ctypes.windll.ole32
        hr = ole32.CoInitializeEx(None, 0)  # COINIT_MULTITHREADED; S_FALSE/RPC_E_CHANGED_MODE are fine
        _ = hr
        _check(ole32.CoCreateInstance(byref(CLSID_CWMAudioAEC), None, 1, byref(IID_IMediaObject),
                                      byref(self._dmo)), "Creating the Windows echo canceller")
        props = c_void_p()
        _check(_vcall(self._dmo, 0, byref(IID_IPropertyStore), byref(props),
                      argtypes=(POINTER(GUID), POINTER(c_void_p))), "IPropertyStore")
        try:
            self._set_prop(props, PID_SYSTEM_MODE, 3, SINGLE_CHANNEL_AEC)  # VT_I4
            self._set_prop(props, PID_DMO_SOURCE_MODE, 11, 0xFFFF)          # VT_BOOL true
            # Without this the DSP opens the *first* mic and speakers in Windows' list, which can be
            # a virtual device (e.g. "Steam Streaming Microphone") that never delivers audio.
            mic_index, speaker_index = default_device_indexes()
            self._set_prop(props, PID_DEVICE_INDEXES, 3, (speaker_index << 16) | mic_index)
            self.devices = (mic_index, speaker_index)
        finally:
            _vcall(props, 2)  # Release
        wfx = WAVEFORMATEX(1, 1, self.SAMPLE_RATE, self.SAMPLE_RATE * 2, 2, 16, 0)
        self._wfx = wfx
        mt = DMO_MEDIA_TYPE(MEDIATYPE_Audio, MEDIASUBTYPE_PCM, 1, 0, 2, FORMAT_WaveFormatEx, None,
                            ctypes.sizeof(wfx), ctypes.cast(byref(wfx), c_void_p))
        # IMediaObject: 3 IUnknown + GetStreamCount(3) ... SetOutputType is method #9, Allocate.. #18,
        # ProcessOutput #22 (vtable order from mediaobj.h).
        _check(_vcall(self._dmo, 9, 0, byref(mt), 0, argtypes=(DWORD, POINTER(DMO_MEDIA_TYPE), DWORD)),
               "SetOutputType")
        # Windows sends nothing on the speakers' loopback while nothing plays, and the DSP waits for
        # it: no audio at all, then error 0x87CC000A. Keep the speakers "playing" silence (zeros).
        self._start_keepalive()
        _check(_vcall(self._dmo, 18), "AllocateStreamingResources")
        self._open = True
        logger.info("Echo-cancelled microphone ready (Windows Voice Capture DSP, mic #%d, speakers #%d)",
                    *self.devices)

    @staticmethod
    def _set_prop(props: c_void_p, pid: int, vt: int, value: int) -> None:
        key = PROPERTYKEY(GUID.of(_AEC_PROPS), pid)
        var = PROPVARIANT(vt, 0, 0, 0, value & 0xFFFFFFFF, 0)
        _check(_vcall(props, 6, byref(key), byref(var), argtypes=(POINTER(PROPERTYKEY), POINTER(PROPVARIANT))),
               f"Setting echo canceller property {pid}")

    def _drain(self) -> None:
        """Pull everything the DSP has ready into self._pending."""
        while True:
            self._buffer.length = 0
            out = DMO_OUTPUT_DATA_BUFFER(self._buffer.ptr, 0, 0, 0)
            status = DWORD(0)
            hr = _vcall(self._dmo, 22, 0, 1, byref(out), byref(status),
                        argtypes=(DWORD, DWORD, POINTER(DMO_OUTPUT_DATA_BUFFER), POINTER(DWORD)))
            if hr < 0:
                raise OSError(f"Echo canceller read failed (HRESULT 0x{hr & 0xFFFFFFFF:08X})")
            if self._buffer.length:
                self._pending += bytes(self._buffer.data[: self._buffer.length])
            if hr == S_FALSE or not (out.dwStatus & DMO_OUTPUT_DATA_BUFFERF_INCOMPLETE):
                return

    def read(self, samples: int, timeout: float = 2.0) -> bytes:
        """Block until `samples` 16-bit samples are available (like a PyAudio stream read)."""
        need = samples * 2
        deadline = time.monotonic() + timeout
        with self._lock:
            while len(self._pending) < need:
                self._drain()
                if len(self._pending) >= need:
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError("No audio from the echo-cancelled microphone")
                time.sleep(0.01)
            data, self._pending = bytes(self._pending[:need]), self._pending[need:]
        return data

    def _start_keepalive(self) -> None:
        import pyaudio

        pa = pyaudio.PyAudio()
        stream = pa.open(format=pyaudio.paInt16, channels=1, rate=self.SAMPLE_RATE, output=True,
                         frames_per_buffer=320)
        stop = threading.Event()

        def play_silence() -> None:
            zeros = bytes(320 * 2)
            try:
                while not stop.is_set():
                    stream.write(zeros)
            except Exception as e:  # device unplugged etc.: reads will fail and the hub falls back
                logger.debug("Silence keep-alive stopped: %s", e)
            finally:
                try:
                    stream.stop_stream()
                    stream.close()
                    pa.terminate()
                except Exception:
                    pass

        self._keepalive_stop = stop
        self._keepalive = threading.Thread(target=play_silence, name="aec-keepalive", daemon=True)
        self._keepalive.start()

    def close(self) -> None:
        stop = getattr(self, "_keepalive_stop", None)
        if stop is not None:
            stop.set()
        if self._dmo:
            try:
                _vcall(self._dmo, 19)  # FreeStreamingResources
            finally:
                _vcall(self._dmo, 2)   # Release
                self._dmo = c_void_p()
        self._open = False


_ = c_int16  # (kept for readers: samples are little-endian int16)
