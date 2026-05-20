# AI Interview Assistant

> A real-time, multi-modal AI system that joins technical interviews as a
> silent co-pilot — transcribing both speakers, tracking the candidate's
> emotional state, generating context-aware follow-up questions every
> minute, and evaluating responses on the fly. Fully local. No data
> leaves the machine.

**Built as my B.Sc. Data Science graduation project (Cairo University, 2025).**

---

## What it does

During a live technical interview, the system runs in the background and
continuously updates the interviewer's dashboard with:

| Stream | Source | Updated |
|---|---|---|
| **Real-time transcript** | Faster-Whisper STT on both mics | Every spoken segment (~1–3 s) |
| **Facial emotion** | Webcam → ViT classifier | ~3 FPS |
| **Vocal tone** | Wav2Vec2 audio emotion model | Every speech segment |
| **Generated questions** | Local LLM (Ollama) + CV + JD + dialogue | Every 60 s |
| **Response evaluation** | Local LLM with multi-modal context | After each question group |
| **"Dig Deeper" follow-ups** | LLM, on demand | On interviewer click |
| **Final interview report** | LLM summarisation of full session | At session end |

All of this runs **locally** on a single machine with one GPU. No OpenAI key.
No Anthropic key. The whole interview — CV, transcripts, evaluations — never
touches a third-party API.

---

## Demo flow

```
Interviewer opens   ──▶  Browser dashboard at  http://<server>:8000
                                  │
                                  ▼
                       Clicks "Start Interview"
                                  │
       ┌──────────────────────────┼──────────────────────────┐
       ▼                          ▼                          ▼
 Interviewer client       Server (FastAPI +       Interviewee client
 streams audio +          asyncio + 3 procs)      streams audio +
 webcam emotion           ◀──────WebSocket──────▶  webcam emotion
       │                          │                          │
       │                          ▼                          │
       │              Live transcript appears               │
       │              every 1-3 seconds                      │
       │                          │                          │
       │              Every 60 s:                            │
       │              ┌─────────────────────┐               │
       │              │ Based on dialogue:  │               │
       │              │   Q1 (easy)         │               │
       │              │   Q2 (hard)         │               │
       │              │ Based on CV:        │               │
       │              │   Q1, Q2            │               │
       │              │ Based on JD:        │               │
       │              │   Q1, Q2            │               │
       │              └─────────────────────┘               │
       │                          │                          │
       │              After candidate answers a question     │
       │              group → evaluation paragraph appears:  │
       │              "Candidate addressed the Docker        │
       │               question well but their answer on     │
       │               Kubernetes was generic. Probe further │
       │               on pods, services, statefulsets."     │
       │                          │                          │
       │              Interviewer clicks "Dig Deeper" →      │
       │              5 follow-up questions appear,          │
       │              increasing in difficulty.              │
       │                          │                          │
       │              Interview ends → final report PDF      │
       └──────────────────────────┴──────────────────────────┘
```

---

## Architecture in one picture

```
┌─────────────────────┐                  ┌─────────────────────┐
│  Interviewer Client │  ◀── WebSocket ──▶  │  Interviewee Client │
└──────────┬──────────┘                  └──────────┬──────────┘
           │                                        │
           ▼                                        ▼
     ╔═══════════════════════════════════════════════════════╗
     ║          FastAPI + asyncio server                      ║
     ║                                                        ║
     ║   ┌───────────────┐         ┌───────────────────┐     ║
     ║   │  CPU Worker   │         │   GPU Worker      │     ║
     ║   │  ───────────  │         │   ─────────────   │     ║
     ║   │  Silero VAD   │ ──tx──▶ │  Ollama LLM       │     ║
     ║   │  Whisper STT  │         │  (gemma3:4b)      │     ║
     ║   └───────────────┘         │  Similarity model │     ║
     ║                             └───────────────────┘     ║
     ╚═══════════════════════════════════════════════════════╝
```

Three OS processes communicate through `multiprocessing.Queue` to bypass
Python's GIL — CPU pipeline never blocks the GPU pipeline, and neither
blocks the WebSocket I/O loop.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full design.

---

## Tech stack

| Layer | Technology |
|---|---|
| **Web server** | FastAPI · Uvicorn · WebSockets |
| **Concurrency** | `asyncio` (server) + `multiprocessing` (workers) |
| **STT** | Faster-Whisper `small.en` (CTranslate2 backend) |
| **VAD** | Silero VAD (bundled with Faster-Whisper) |
| **LLM** | Ollama running `gemma3:4b` (default) — pluggable: Mistral, Phi-4, Llama 3 |
| **Question similarity** | HuggingFace transformer sentence-pair classifier |
| **Facial emotion** | `dima806/facial_emotions_image_detection` (ViT) |
| **Vocal emotion** | `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim` |
| **LLM orchestration** | LangChain (`langchain_ollama`) |
| **Audio I/O** | `sounddevice` (PortAudio) |
| **CV** | OpenCV · PIL |
| **UI** | Vanilla HTML + JS dashboards |

---

## Repository layout

```
ai-interview-assistant/
├── server/                      # Runs on the workstation with the GPU
│   ├── main.py                  # FastAPI + WebSockets + process orchestration
│   ├── config.py                # All tunable constants
│   ├── cpu_processor.py         # Worker: Silero VAD + Faster-Whisper
│   ├── gpu_processor.py         # Worker: LLM question gen + evaluation
│   ├── question_generation.py   # LLM prompt templates for question generation
│   ├── realtime_evaluation.py   # LLM prompt templates for response evaluation
│   └── similarity_checker.py    # Sentence-pair dedup model
│
├── client/                      # Runs on each participant's laptop
│   ├── client_interviewer.py    # Streams interviewer mic + emotion
│   ├── client_interviewee.py    # Streams interviewee mic + emotion
│   ├── detector_manager.py      # Multiprocess detector orchestration
│   ├── emotion_detector.py      # Webcam → facial emotion classifier
│   ├── emotion_detector_process.py
│   ├── audio_tone_detector.py   # Mic → Wav2Vec2 vocal emotion
│   └── audio_tone_process.py
│
├── static/                      # Web dashboards (served by FastAPI)
│   ├── index.html               # Landing page
│   ├── interviewer_ui.html      # Live dashboard for the interviewer
│   └── interviewee_ui.html      # Minimal status page for the candidate
│
├── examples/                    # Sample inputs — copy + edit before running
│   ├── cv_skills.example.txt
│   └── job_description.example.txt
│
├── docs/
│   └── ARCHITECTURE.md          # Process model, queues, pipelines
│
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Setup

### Prerequisites

- **Python 3.10+**
- **An NVIDIA GPU** with ≥ 6 GB VRAM (8+ GB recommended for the larger LLMs)
- **[Ollama](https://ollama.com)** installed and running locally
- **A working microphone and webcam** on each client machine
- **Whisper expects CUDA-enabled `torch`** (the CPU worker uses CTranslate2,
  so torch CUDA is technically only required by the similarity & emotion
  models)

### 1. Install dependencies

```bash
git clone https://github.com/Marshhalz/ai-interview-assistant.git
cd ai-interview-assistant

# Recommended: use uv
uv venv && uv pip install -r requirements.txt

# Or with pip
python -m venv .venv
.venv/bin/activate    # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For GPU PyTorch, install with the appropriate CUDA index:

```bash
# CUDA 12.4
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

### 2. Pull an LLM with Ollama

```bash
ollama pull gemma3:4b
# Or, for more power:
ollama pull mistral:latest
ollama pull phi4:latest
```

Update `QUESTION_GENERATION_MODEL_NAME` and `EVALUATION_MODEL_NAME` in
`server/config.py` if you use a different model.

### 3. Download the similarity-checker model

The similarity model is a sentence-pair classifier (~1.4 GB). It is **not**
included in this repo. Download into a `models/` folder at project root:

```bash
python -c "from transformers import AutoModelForSequenceClassification, AutoTokenizer; \
m = AutoModelForSequenceClassification.from_pretrained('cross-encoder/stsb-roberta-large'); \
t = AutoTokenizer.from_pretrained('cross-encoder/stsb-roberta-large'); \
m.save_pretrained('models'); t.save_pretrained('models')"
```

> Or change `SIMILARITY_MODEL_PATH` in `server/config.py` to a HuggingFace
> model ID and let it download on first run.

### 4. Provide the interview context

The server reads two files at runtime — your real interview's CV and JD:

```bash
cp examples/cv_skills.example.txt        cv_skills.txt
cp examples/job_description.example.txt  job_description.txt
# Edit both to match the actual candidate and role
```

### 5. Configure the network

Edit `server/config.py` and `client/config.py` (one file — symlink or copy):

```python
SERVER_HOST = "192.168.1.X"   # ← LAN IP of the server machine
AUDIO_SERVER_PORT = 8765
UI_SERVER_PORT = 8000
```

---

## Running an interview

```bash
# Terminal 1 — start Ollama (if not already a system service)
ollama serve

# Terminal 2 — start the AI assistant server
python server/main.py

# On the interviewer's laptop:
python client/client_interviewer.py

# On the interviewee's laptop:
python client/client_interviewee.py
```

Then open the dashboard:

- **Interviewer**: `http://<server>:8000/interviewer`
- **Interviewee**: `http://<server>:8000/interviewee`

Click **Start Interview** in the interviewer dashboard. Talk. Questions
will appear every minute, evaluations after each answered group.

---

## Configuration cheat-sheet

All tunable in `server/config.py`:

| Constant | Default | Purpose |
|---|---|---|
| `QUESTION_GENERATION_MODEL_NAME` | `gemma3:4b` | LLM for question gen |
| `EVALUATION_MODEL_NAME` | `gemma3:4b` | LLM for response eval |
| `GENERATION_INTERVAL_SECONDS` | 60 | How often new questions are generated |
| `WHISPER_MODEL_SIZE` | `small.en` | STT model size (tiny → large-v3) |
| `VAD_THRESHOLD` | 0.9 | Speech detection sensitivity |
| `MIN_SILENCE_MS` | 2500 | When to end a speech segment |
| `MIN_SPEECH_DURATION_FOR_TRANSCRIPTION` | 0.8 | Ignore utterances shorter than this |

---

## Known limitations

- **Single-language**: Whisper config is `small.en` — for multilingual,
  switch to `small` (no `.en`) and the audio-tone model will need
  replacement.
- **No speaker diarisation**: each mic streams independently, so the
  system *knows* who is speaking from the WebSocket source, not from
  voice. For a single-mic setup, integrate `pyannote-audio`.
- **Latency**: STT runs on full speech segments (not streaming) →
  transcripts appear ~1–3 s after the speaker finishes. Sub-second is
  possible with `whisper-streaming` but adds complexity.
- **GPU memory**: Gemma 3 4B + similarity model + emotion model can
  saturate 6 GB VRAM at peak. Use a 7B model only on 12+ GB cards.
- **Network**: WebSocket audio streams assume LAN. For internet use, add
  TLS and authentication — currently there is none.

---

## What this project demonstrates

| Capability | Where it lives |
|---|---|
| Async + multiprocessing in one Python application | `server/main.py` |
| Process-isolated ML worker design | `server/cpu_processor.py`, `gpu_processor.py` |
| Real-time STT with VAD pre-filtering | `server/cpu_processor.py` |
| Multi-prompt LLM orchestration | `server/question_generation.py`, `realtime_evaluation.py` |
| Multi-modal sensor fusion (audio + video + text) | `client/detector_manager.py` |
| WebSocket streaming + UI updates | `server/main.py`, `static/interviewer_ui.html` |
| Local LLM deployment with Ollama | `server/gpu_processor.py` |
| Pluggable model architecture (similarity, emotion, LLM all swappable) | `server/config.py` |

---

## License

[MIT](LICENSE) — feel free to use, modify, and extend.

## Acknowledgments

- [Faster-Whisper](https://github.com/SYSTRAN/faster-whisper) — CTranslate2-backed Whisper
- [Silero VAD](https://github.com/snakers4/silero-vad) — voice activity detection
- [Ollama](https://ollama.com) — local LLM serving
- [dima806](https://huggingface.co/dima806/facial_emotions_image_detection) — facial emotion model
- [audeering](https://huggingface.co/audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim) — vocal emotion model

---

**Author:** Ziyad Alfikie — [GitHub](https://github.com/Marshhalz) · Berlin, Germany
