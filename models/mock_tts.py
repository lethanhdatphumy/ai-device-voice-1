import time
import logging
import numpy as np

from config import TTS_SAMPLE_RATE

logger = logging.getLogger(__name__)


class MockPiperTTS:
    """
    Mock Piper TTS: a software-based text-to-speech model, run locally on CPU.
    Developed for Raspberry Pi 5.
    In reality: use ONNX Runtime to load and run the Piper TTS model.
    """

    def __init__(self, model_path: str):
        logger.info(f"Loading Piper TTS model from {model_path}...")
        start = time.time()
        time.sleep(0.3)
        self.is_loaded = True
        elapsed = time.time() - start
        logger.info(f"Piper TTS model loaded in {elapsed:.2f}s")

    def synthesize(self, text: str) -> np.ndarray:
        """
        Receive input text, return raw PCM audio as numpy array.
        Output sample rate: 22050Hz, 16-bit PCM.
        """
        if not self.is_loaded:
            logger.error("Synthesis failed: model is not loaded!")
            raise RuntimeError("Model is not loaded!")

        logger.info(f"Synthesizing text: '{text[:50]}{'...' if len(text) > 50 else ''}'")
        start = time.time()

        time.sleep(0.1)  # Mock processing time
        sample_rate = TTS_SAMPLE_RATE
        duration = 1.0
        pcm_output = np.zeros(int(sample_rate * duration), dtype=np.int16)

        elapsed = time.time() - start
        logger.info(f"Synthesis done in {elapsed:.3f}s — {len(pcm_output)} samples at {sample_rate}Hz")

        return pcm_output
