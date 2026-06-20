import numpy as np

def normalize_pcm(pcm_data: np.ndarray) -> np.ndarray:
    """
    Normalize int16 PCM to float32 in range [-1, 1].
    Whisper requires float32 input at 16000Hz.
    """
    if pcm_data.dtype == np.int16:
        return pcm_data.astype(np.float32) / 32768.0
    return pcm_data.astype(np.float32)

def calculate_rtf(audio_duration: float, process_time: float) -> float:
    """
    RTF = process_time / audio_duration.
    RTF < 0.3 meets the performance target.
    """
    return process_time / audio_duration