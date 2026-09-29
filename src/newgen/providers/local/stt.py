import logging
import numpy as np

logger = logging.getLogger(__name__)

class LocalSTTProvider:
    """Local Speech-to-Text provider using OpenAI Whisper."""
    def __init__(self, model_size: str = "tiny") -> None:
        self.model_size = model_size
        self._model = None
        
    def _load_model(self):
        if self._model is None:
            import whisper
            logger.info(f"Loading Whisper model ({self.model_size})...")
            # Force CPU for basic compatibility unless GPU is requested
            self._model = whisper.load_model(self.model_size, device="cpu")
            
    def transcribe(self, audio_data: np.ndarray, sample_rate: int = 16000) -> str:
        """Transcribe raw audio data to text."""
        self._load_model()
        
        # Whisper expects float32 between -1 and 1
        if audio_data.dtype != np.float32:
            audio_data = audio_data.astype(np.float32) / 32768.0
            
        logger.info("Transcribing audio...")
        result = self._model.transcribe(audio_data, fp16=False)
        return result.get("text", "").strip()
