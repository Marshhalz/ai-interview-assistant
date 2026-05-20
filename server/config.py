# config.py
import os

# --- General Server Settings ---
SERVER_HOST = "192.168.8.171"
AUDIO_SERVER_PORT = 8765
UI_SERVER_PORT = 8000

# --- Audio Processing Settings (CPU Worker) ---
# config.py (snippet)
import os # Imports the operating system module, used here for path expansion.

# --- Audio Processing Settings (CPU Worker) ---
CPU_SAMPLE_RATE = 24000  # Target sample rate (samples per second) for audio processing on the CPU. Audio from clients will be expected/resampled to this.
VAD_BUFFER_SECONDS = 3   # Duration (in seconds) of audio to buffer for Voice Activity Detection (VAD) analysis. VAD decides if there's speech in this buffer.
SEGMENT_BUFFER_SECONDS_MAX = 20 # Maximum duration (in seconds) an audio segment can be before forcing transcription, even if no silence is detected. Prevents overly long segments.
VAD_THRESHOLD = 0.9     # Sensitivity threshold for VAD. Higher values make it less sensitive to noise (i.e., more confident speech is needed). Range typically 0 to 1.
MIN_SILENCE_MS = 2500   # Minimum duration of silence (in milliseconds) to consider a speech segment ended.
MIN_SPEECH_DURATION_FOR_TRANSCRIPTION = 0.8 # Minimum duration (in seconds) of detected speech (after padding) required to attempt transcription. Shorter utterances are ignored.
VAD_SPEECH_PAD_MS = 100  # Duration (in milliseconds) to pad the beginning and end of speech segments detected by VAD. Helps capture full words.
WHISPER_MODEL_SIZE = "small.en" # Specifies the size of the Faster Whisper model to be used (e.g., "tiny.en", "base.en", "small.en", "medium.en"). ".en" denotes English-only.
WHISPER_MODELS_DIR = os.path.expanduser("~/whisper_models") # Directory path where Whisper models are downloaded/cached. `~` expands to the user's home directory.
CPU_COMPUTE_TYPE = "float32" # Specifies the computation type for the Whisper model on CPU (e.g., "int8" for faster, slightly less accurate quantization, or "float32" for original precision).

# --- GPU Worker Settings ---
# LLM Model Names (ensure these are available in your Ollama setup)
QUESTION_GENERATION_MODEL_NAME = "gemma3:4b"
EVALUATION_MODEL_NAME = "gemma3:4b"

# Paths to static context files (relative to where server.py is run)
JOB_DESCRIPTION_PATH = "job_description.txt"
CV_SKILLS_PATH = "cv_skills.txt"

# Question generation interval
GENERATION_INTERVAL_SECONDS = 60

# Similarity checker model path
SIMILARITY_MODEL_PATH = "models" # Assuming this is a local path for the similarity model

# --- Client Settings ---
# These are often hardcoded in client scripts if clients are distributed
# but can be here for reference or if a client config loader is built.
CLIENT_TARGET_SAMPLE_RATE = 24000 # Should match CPU_SAMPLE_RATE

# --- Logging ---
LOG_LEVEL = "INFO" # DEBUG, INFO, WARNING, ERROR, CRITICAL
LOG_FORMAT = '%(asctime)s - %(processName)s - %(name)s - %(levelname)s - %(message)s'

# --- Directories to ensure exist ---
REQUIRED_DIRS = ["audio", WHISPER_MODELS_DIR, "static"]