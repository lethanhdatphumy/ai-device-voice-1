import time
import logging
import numpy as np

from config import RTF_TARGET

logger = logging.getLogger(__name__)

class MockWhisperASR:
    """
    Mock Whisper-Tiny (Q5_1 GGUF format).
    In reality: use whisper.cpp binding with ARM NEON SIMD acceleration.
    Q5_1 chosen for optimal speed/accuracy tradeoff on Pi 5:
    - WER increase < 2% vs FP32 baseline
    - ~55MB RAM usage
    - RTF < 0.3 on Cortex-A76
    """

    def __init__(self, model_path: str, num_threads: int = 3):
        logger.info(f"Loading Whisper-Tiny (Q5_1) from {model_path}...")
        logger.info(f"num_threads={num_threads} (1 core reserved for OS + audio I/O)")
        start = time.time()

        # Simulate model loading from disk into RAM (warm-up, runs once only)
        time.sleep(0.5)
        self.num_threads = num_threads
        self.is_loaded = True

        elapsed = time.time() - start
        logger.info(f"Whisper-Tiny loaded in {elapsed:.2f}s")

    def transcribe(self, pcm_data: np.ndarray, sample_rate: int = 16000) -> str:
        """
        Accept raw PCM array, return transcribed text.
        No temp.wav file written — PCM passed directly in RAM.
        """
        if not self.is_loaded:
            logger.error("Transcription failed: model is not loaded!")
            raise RuntimeError("Model is not loaded!")

        # Calculate audio duration from sample count
        audio_duration = len(pcm_data) / sample_rate
        logger.info(f"Transcribing {audio_duration:.2f}s of audio...")

        start = time.time()

        # Simulate inference time — target RTF = 0.25, well under 0.3 limit
        inference_time = audio_duration * 0.25
        time.sleep(inference_time)

        elapsed = time.time() - start
        rtf = elapsed / audio_duration
        logger.info(f"Transcription done in {elapsed:.3f}s — RTF={rtf:.3f}")

        # Warn if RTF exceeds the KPI threshold
        if rtf > RTF_TARGET:
            logger.warning(f"RTF {rtf:.3f} exceeded target {RTF_TARGET}!")

        result = "Hello, this is the transcription result"
        logger.info(f"Transcript: '{result}'")
        return result