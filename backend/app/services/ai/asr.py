import os
from typing import List, Tuple
from faster_whisper import WhisperModel
from backend.app.services.ai.base import BaseAIModel
from loguru import logger

class ASRService(BaseAIModel):
    def __init__(self, model_size: str = "large-v3", device_index: int = 0):
        super().__init__()
        # For VinAI PhoWhisper or generic large models, specify the path or name here
        # Example: "vinai/PhoWhisper-large" if compatible or standard "large-v3"
        self.model_size = model_size 
        self.device_index = device_index
        self.compute_type = "float16" if self.device == "cuda" else "int8"

    def load_model(self):
        """Load Faster-Whisper model."""
        if not self.is_loaded:
            logger.info(f"Loading Faster-Whisper model: {self.model_size} on {self.device}")
            try:
                self._model = WhisperModel(
                    self.model_size, 
                    device=self.device, 
                    device_index=self.device_index, 
                    compute_type=self.compute_type
                )
                logger.info("Faster-Whisper model loaded successfully.")
            except Exception as e:
                logger.error(f"Failed to load Faster-Whisper: {e}")
                raise e

    def transcribe_audio(self, audio_path: str) -> List[Tuple[float, float, str]]:
        """
        Transcribe audio file.
        Returns a list of segments: (start_time, end_time, text)
        """
        self.check_loaded()
        
        if not os.path.exists(audio_path):
             logger.error(f"Audio file not found: {audio_path}")
             return []

        segments, info = self._model.transcribe(audio_path, beam_size=5)
        
        results = []
        for segment in segments:
            results.append((segment.start, segment.end, segment.text))
            
        return results

    def predict(self, input_data):
        if isinstance(input_data, str):
            return self.transcribe_audio(input_data)
        else:
            raise ValueError("Input data must be a file path (str).")

# Singleton instance
asr_service = ASRService()
