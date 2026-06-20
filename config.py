import numpy as np
from dotenv import load_dotenv
import os

load_dotenv()

# ─── Audio ───────────────────────────────────────────
SAMPLE_RATE = int(os.getenv("SAMPLE_RATE", 16000))
CHANNELS = int(os.getenv("CHANNELS", 1))
DTYPE = np.int16

# ─── ASR ─────────────────────────────────────────────
ASR_MODEL_PATH = os.getenv("ASR_MODEL_PATH", "models/whisper-tiny-q5_1.gguf")
ASR_NUM_THREADS = int(os.getenv("ASR_NUM_THREADS", 3))

# ─── TTS ─────────────────────────────────────────────
TTS_MODEL_PATH = os.getenv("TTS_MODEL_PATH", "models/piper-vi.onnx")
TTS_SAMPLE_RATE = int(os.getenv("TTS_SAMPLE_RATE", 22050))

# ─── Performance ─────────────────────────────────────
RTF_TARGET = float(os.getenv("RTF_TARGET", 0.3))