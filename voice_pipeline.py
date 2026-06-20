import time
import logging
import threading
import numpy as np
import sounddevice as sd

from models.mock_asr import MockWhisperASR
from models.mock_tts import MockPiperTTS
from utils.audio_utils import normalize_pcm, calculate_rtf
from config import (
    SAMPLE_RATE, CHANNELS, DTYPE,
    ASR_MODEL_PATH, ASR_NUM_THREADS,
    TTS_MODEL_PATH, TTS_SAMPLE_RATE,
    RTF_TARGET
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)


class VoicePipeline:
    """
    Push-to-Talk voice pipeline for Raspberry Pi 5.

    Design decisions:
    - Models loaded once at startup (warm-up), kept in RAM for all subsequent calls
    - Raw PCM passed directly to ASR — no temp.wav written to disk
    - Threading lock ensures safe state transitions between start/stop
    - Buffer cleared after each session to prevent memory leak
    """

    def __init__(self):
        logger.info("Initializing VoicePipeline...")
        logger.info("Warm-up: loading models into RAM (runs once only)...")

        # Load ASR model once into RAM — subsequent calls only pass data
        self.asr_model = MockWhisperASR(
            model_path=ASR_MODEL_PATH,
            num_threads=ASR_NUM_THREADS
        )

        # Load TTS model once into RAM
        self.tts_model = MockPiperTTS(
            model_path=TTS_MODEL_PATH
        )

        # State management
        self._is_recording = False
        self._audio_buffer = []  # Holds raw PCM chunks in RAM
        self._lock = threading.Lock()  # Prevents race conditions, ensures thread safety.

        logger.info("VoicePipeline ready.\n")

    def start_recording(self):
        """
        Called when user PRESSES the button.
        Opens audio stream and starts collecting PCM into RAM buffer.
        """
        with self._lock:
            if self._is_recording:
                logger.warning("Already recording — ignoring start request.")
                return
            self._is_recording = True
            self._audio_buffer = []  # Reset buffer for new session

        logger.info("Recording started — release button to stop.")

        def audio_callback(indata, frames, time_info, status):
            if status:
                logger.warning(f"Audio stream status: {status}")
            if self._is_recording:
                # Store raw PCM directly in RAM — no file I/O

                # Referencing the same memory can lead to unexpected behavior if the buffer is modified elsewhere.
                # Buffer is a list of numpy arrays, each representing a chunk of audio data.
                self._audio_buffer.append(indata.copy()) # Copy to avoid referencing the same memory

        # Open input stream with config values, from config.py, and the callback function defined above.
        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype=DTYPE,
            callback=audio_callback
        )
        self._stream.start()

    def stop_and_process(self):
        """
        Called when user RELEASES the button.
        Stops recording then runs ASR → TTS → playback pipeline.
        """
        with self._lock:
            if not self._is_recording:
                logger.warning("Not recording — ignoring stop request.")
                return
            self._is_recording = False

        # Close audio stream
        self._stream.stop()
        self._stream.close()
        logger.info("Recording stopped.")

        if not self._audio_buffer:
            logger.warning("Audio buffer is empty — nothing to process.")
            return

        # Merge all PCM chunks into single array — still in RAM
        raw_pcm = np.concatenate(self._audio_buffer, axis=0).flatten()
        audio_duration = len(raw_pcm) / SAMPLE_RATE
        logger.info(f"Audio duration: {audio_duration:.2f}s")

        start_time = time.time()

        # Step 1: ASR — pass raw PCM directly, no temp file written
        normalized_pcm = normalize_pcm(raw_pcm)
        transcript = self.asr_model.transcribe(normalized_pcm, SAMPLE_RATE)
        logger.info(f"Transcript: '{transcript}'")

        # Step 2: TTS — synthesize PCM bytes from transcript
        tts_output = self.tts_model.synthesize(transcript)

        # Calculate and log RTF
        process_time = time.time() - start_time
        rtf = calculate_rtf(audio_duration, process_time)

        if rtf < RTF_TARGET:
            logger.info(f"RTF={rtf:.3f} — target met (< {RTF_TARGET}) ")
        else:
            logger.warning(f"RTF={rtf:.3f} — target exceeded (> {RTF_TARGET}) ")

        # Step 3: Play audio output
        self._play_audio(tts_output)

        # Clear buffer to prevent memory leak
        self._audio_buffer = []
        raw_pcm = None
        logger.info("Buffer cleared.")

    def _play_audio(self, pcm_data: np.ndarray):
        """
        Play PCM output through speakers.
        If sharing with other processes, save to /dev/shm instead of disk.
        """
        logger.info("Playing audio output...")
        sd.play(pcm_data.astype(np.float32) / 32768.0, samplerate=TTS_SAMPLE_RATE)
        sd.wait()
        logger.info("Playback complete.")


# ─── Entry point ─────────────────────────────────────
if __name__ == "__main__":
    pipeline = VoicePipeline()

    print("\nPress ENTER to start recording...")
    input()
    pipeline.start_recording()

    print("Press ENTER to stop...")
    input()
    pipeline.stop_and_process()
