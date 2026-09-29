import logging
import queue
import threading
import pyaudio
import numpy as np
import time
import math
import struct

logger = logging.getLogger(__name__)

class AudioManager:
    """Manages audio recording, VAD (Energy-based), and playback."""
    
    def __init__(self, sample_rate: int = 16000, chunk_duration_ms: int = 30) -> None:
        self.sample_rate = sample_rate
        self.chunk_duration_ms = chunk_duration_ms
        self.chunk_size = int(sample_rate * chunk_duration_ms / 1000)
        
        # Energy threshold for speech detection (RMS)
        self.energy_threshold = 300 
        
        self.pa = pyaudio.PyAudio()
        self.recording = False
        
        # Pre-load voice model in a background thread to prevent first-time lag
        self._voice_loaded = threading.Event()
        threading.Thread(target=self._preload_voice, daemon=True).start()
        
        # Dedicated TTS worker thread to prevent overlapping audio streams
        self.tts_queue = queue.Queue()
        self._stop_event = threading.Event()
        threading.Thread(target=self._tts_worker, daemon=True).start()
        
    def stop_speaking(self) -> None:
        """Clear TTS queue and interrupt current playback."""
        with self.tts_queue.mutex:
            self.tts_queue.queue.clear()
        self._stop_event.set()
        
    def _tts_worker(self) -> None:
        while True:
            text = self.tts_queue.get()
            if text is None:
                break
            try:
                if not self._stop_event.is_set():
                    self.speak(text)
            except Exception as e:
                logger.error(f"TTS worker error: {e}")
            finally:
                self.tts_queue.task_done()
                
    def queue_speak(self, text: str) -> None:
        """Queue text to be spoken sequentially."""
        if text and text.strip():
            self._stop_event.clear()
            self.tts_queue.put(text)
        
    def _preload_voice(self) -> None:
        try:
            import os
            from piper.voice import PiperVoice
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
            model_path = os.path.join(project_root, "models", "en_US-lessac-low.onnx")
            
            if os.path.exists(model_path):
                logger.info("Pre-loading Piper TTS voice model in background...")
                self._voice = PiperVoice.load(model_path)
                self._voice_loaded.set()
                logger.info("Piper TTS model loaded successfully.")
            else:
                logger.warning(f"TTS model not found at {model_path}.")
                self._voice_loaded.set()  # Don't block forever, it's just missing
        except Exception as e:
            logger.error(f"Failed to preload Piper TTS: {e}")
            self._voice_loaded.set()
        
    def _is_speech(self, data: bytes) -> bool:
        """Simple energy-based VAD."""
        count = len(data) / 2
        format = "%dh" % (count)
        shorts = struct.unpack(format, data)
        sum_squares = 0.0
        for sample in shorts:
            sum_squares += sample * sample
        rms = math.sqrt(sum_squares / count)
        return rms > self.energy_threshold
        
    def record_until_silence(self, silence_duration_seconds: float = 1.5) -> bytes:
        """Record audio until silence is detected for a specific duration."""
        stream = self.pa.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=self.sample_rate,
            input=True,
            frames_per_buffer=self.chunk_size
        )
        
        logger.info("Listening...")
        self.recording = True
        
        frames = []
        silence_chunks = 0
        max_silence_chunks = int((silence_duration_seconds * 1000) / self.chunk_duration_ms)
        
        # Give user time to start speaking (ignore initial silence)
        has_spoken = False
        
        try:
            while self.recording:
                data = stream.read(self.chunk_size, exception_on_overflow=False)
                is_speech = self._is_speech(data)
                
                if is_speech:
                    has_spoken = True
                    silence_chunks = 0
                    frames.append(data)
                elif has_spoken:
                    silence_chunks += 1
                    frames.append(data)
                    if silence_chunks > max_silence_chunks:
                        break
                else:
                    # Not spoken yet, maybe keep a small buffer of silence
                    if len(frames) > 10:
                        frames.pop(0)
                    frames.append(data)
        finally:
            stream.stop_stream()
            stream.close()
            self.recording = False
            logger.info("Stopped listening.")
            
        return b"".join(frames)
        
    def play_audio(self, wav_bytes: bytes) -> None:
        """Play audio bytes (expects WAV format or raw pcm)."""
        import wave
        import io
        
        try:
            with wave.open(io.BytesIO(wav_bytes), 'rb') as wf:
                stream = self.pa.open(
                    format=self.pa.get_format_from_width(wf.getsampwidth()),
                    channels=wf.getnchannels(),
                    rate=wf.getframerate(),
                    output=True
                )
                
                data = wf.readframes(1024)
                while data:
                    stream.write(data)
                    data = wf.readframes(1024)
                    
                stream.stop_stream()
                stream.close()
        except Exception as e:
            logger.error(f"Failed to play audio: {e}")
            
    def speak(self, text: str) -> None:
        """Synthesize and play speech from text using Piper TTS."""
        import re
        
        # Strip markdown symbols so Piper doesn't pronounce them (e.g., "asterisk")
        text = re.sub(r'[*_#~`>]', '', text)
        if not text.strip():
            return
            
        try:
            import os
            from piper.voice import PiperVoice
            import io
            import wave
            
            # Wait for background loader to finish if it's still running
            if not self._voice_loaded.is_set():
                logger.info("Waiting for Piper TTS model to finish loading...")
                self._voice_loaded.wait(timeout=10.0)
                
            if not hasattr(self, '_voice'):
                logger.warning("TTS model is not loaded. Cannot speak.")
                return
                
            import re
            
            # Split text by sentence boundaries to reduce synthesis latency
            sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]
            if not sentences:
                sentences = [text]
                
            sample_rate = 16000
            if hasattr(self._voice, 'config') and hasattr(self._voice.config, 'sample_rate'):
                sample_rate = self._voice.config.sample_rate
            elif hasattr(self._voice, 'config') and isinstance(self._voice.config, dict):
                sample_rate = self._voice.config.get('audio', {}).get('sample_rate', 16000)
                
            stream = self.pa.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=sample_rate,
                output=True
            )
                
            for sentence in sentences:
                if not sentence.strip() or self._stop_event.is_set():
                    break
                    
                logger.info(f"Synthesizing: {sentence[:40]}...")
                for audio_chunk in self._voice.synthesize(sentence):
                    if self._stop_event.is_set():
                        break
                    stream.write(audio_chunk.audio_int16_bytes)
                    
            stream.stop_stream()
            stream.close()
            
        except Exception as e:
            logger.error(f"TTS failed: {e}")
            
    def close(self):
        self.pa.terminate()
