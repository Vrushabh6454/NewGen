import logging
import io
import wave
import numpy as np

logger = logging.getLogger(__name__)

class LocalTTSProvider:
    """Local Text-to-Speech provider using Piper."""
    
    def __init__(self, model_path: str = None, config_path: str = None) -> None:
        self.model_path = model_path
        self.config_path = config_path
        self._voice = None
        
    def _load_model(self):
        if self._voice is None:
            if not self.model_path or not self.config_path:
                logger.warning("TTS model or config path not provided. Cannot load local TTS.")
                return
                
            from piper import PiperVoice
            logger.info(f"Loading Piper TTS model from {self.model_path}...")
            self._voice = PiperVoice.load(self.model_path, config_path=self.config_path)
            
    def generate(self, text: str) -> bytes:
        """Generate audio bytes (WAV format) from text."""
        self._load_model()
        
        if not self._voice:
            logger.error("TTS voice not loaded.")
            return b""
            
        logger.info(f"Synthesizing speech for text of length {len(text)}")
        out_io = io.BytesIO()
        with wave.open(out_io, "wb") as wav_file:
            self._voice.synthesize(text, wav_file)
            
        return out_io.getvalue()
