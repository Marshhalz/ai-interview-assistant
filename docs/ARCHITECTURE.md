# Architecture

This document explains the internal design of the AI Interview Assistant —
how processes, queues, and ML models interact in real time.

---

## High-level system

```
┌─────────────────────┐                  ┌─────────────────────┐
│  Interviewer Client │                  │  Interviewee Client │
│  (mic + webcam)     │                  │  (mic + webcam)     │
└──────────┬──────────┘                  └──────────┬──────────┘
           │ WebSocket (audio frames                │
           │           + detection events)          │
           ▼                                        ▼
     ┌─────────────────────────────────────────────────────────┐
     │                  FastAPI Server (main.py)               │
     │  ┌─────────────────┐         ┌──────────────────────┐   │
     │  │  WebSocket hub  │         │   UI WebSocket hub   │   │
     │  │  (clients)      │         │   (interviewer UI)   │   │
     │  └────────┬────────┘         └──────────┬───────────┘   │
     └───────────┼─────────────────────────────┼───────────────┘
                 │                             │
        audio_in │                             │ ui_update
                 ▼                             ▲
     ┌───────────────────────┐   transcript    │
     │   CPU Worker process  │─────────────────┤
     │   ┌────────────────┐  │                 │
     │   │  Silero VAD    │  │                 │
     │   │  Faster-Whisper│  │                 │
     │   └────────────────┘  │                 │
     └──────────┬────────────┘                 │
                │ transcript text              │
                ▼                              │
     ┌──────────────────────────┐              │
     │   GPU Worker process     │──────────────┘
     │   ┌────────────────────┐ │   questions / eval
     │   │  Question Gen LLM  │ │
     │   │  Evaluation LLM    │ │   ← Ollama (gemma3:4b)
     │   │  Similarity Model  │ │
     │   └────────────────────┘ │
     └──────────────────────────┘
```

---

## Process model

The server uses **three Python processes**, communicating via
`multiprocessing.Queue`:

| Process | Role | Bottleneck | Models loaded |
|---|---|---|---|
| **Main** (FastAPI + asyncio) | WebSocket I/O, routing, UI updates | Network | none |
| **CPU Worker** | Voice Activity Detection → Speech-to-Text | CPU | Silero VAD, Faster-Whisper small.en |
| **GPU Worker** | Question generation, response evaluation, similarity | GPU (via Ollama) | Ollama LLM, sentence-pair similarity model |

Why three processes?

- **Python's GIL**: a single-process design couldn't run Whisper inference
  *and* serve WebSockets *and* call the LLM concurrently
- **Failure isolation**: a crash in the GPU worker doesn't kill audio
  transcription, and vice versa
- **Hardware locality**: each process pins to its hardware (CPU cores for
  Whisper, GPU/VRAM for LLM and similarity model)

---

## Queue topology

```
audio_input_queue            (Main  ─→ CPU Worker)
transcription_output_queue   (CPU   ─→ Main)
gpu_input_queue              (Main  ─→ GPU Worker)
gpu_output_queue             (GPU   ─→ Main)
ui_update_queue              (any   ─→ UI WebSocket sender)
```

All are bounded `multiprocessing.Queue` instances. Backpressure is handled
by `put_nowait` + warning logs on `QueueFull`.

---

## Audio pipeline (CPU Worker)

```
mic frames (24 kHz, float32)
     │
     ▼
VAD buffer (3 s rolling window)
     │  Silero VAD threshold > 0.9
     ▼
speech segment (variable length, max 20 s)
     │
     ▼
Faster-Whisper transcribe()
     │
     ▼
transcript string + device_type (Interviewer / Interviewee)
```

**Key tuning constants** (in `server/config.py`):

| Constant | Default | Effect |
|---|---|---|
| `VAD_THRESHOLD` | 0.9 | Higher = less false speech detection |
| `MIN_SILENCE_MS` | 2500 | How long silence before closing a segment |
| `MIN_SPEECH_DURATION_FOR_TRANSCRIPTION` | 0.8 s | Shorter utterances are ignored |
| `SEGMENT_BUFFER_SECONDS_MAX` | 20 s | Force-transcribe before this length |
| `WHISPER_MODEL_SIZE` | `small.en` | Quality vs. CPU cost |

---

## Question generation pipeline (GPU Worker)

Questions are generated **periodically** (default: every 60 s) by combining
multiple context sources:

```
┌─────────────────────────────────────────────┐
│  Context aggregator                         │
│  ┌─────────────────────────────────────┐    │
│  │ Recent dialogue (last N turns)      │    │
│  │ Job description (static)            │    │
│  │ CV skills (static)                  │    │
│  │ Latest evaluation feedback (dynamic)│    │
│  │ Interviewer suggestion (optional)   │    │
│  └─────────────────────────────────────┘    │
└────────────────┬────────────────────────────┘
                 ▼
        ┌────────────────────┐
        │  Ollama LLM call   │  ← gemma3:4b (or mistral / phi4)
        └────────────────────┘
                 ▼
        Structured output:
        Based on dialogue:        Q1 (easy), Q2 (hard)
        Based on job description: Q1 (easy), Q2 (hard)
        ...
                 ▼
        ┌────────────────────────────┐
        │  Similarity dedup pass     │  ← sentence-pair model
        │  (drop near-duplicates of  │
        │   recently asked questions)│
        └────────────────────────────┘
                 ▼
        Send to interviewer UI via WebSocket
```

The "Dig Deeper" feature uses a **separate LLM call** that generates 5
follow-up questions of progressively increasing difficulty, based *only*
on the evaluation text of the previous response.

---

## Evaluation pipeline

After every **question group** that the candidate has responded to:

1. Take the previous question group as a list
2. Take all transcribed dialogue since that group was identified
3. Take all emotion/tone detections during the same window (if enabled)
4. Send all three to the evaluation LLM with a carefully constructed system prompt
5. Return a 2–4 sentence evaluation focused on:
   - Relevance and clarity
   - Technical depth
   - Candidate state (if detection data is provided)
   - Areas for further probing

---

## Multi-modal emotion detection (Client side)

Each client runs **two detector processes** managed by `DetectorManager`:

| Detector | Modality | Model | Sample rate / FPS | Output classes |
|---|---|---|---|---|
| `emotion_detector` | Facial (webcam) | `dima806/facial_emotions_image_detection` | ~3 FPS | happy, sad, angry, surprise, fear, disgust, neutral |
| `audio_tone_detector` | Speech tone | `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim` | 16 kHz | neutral, positive, negative |

Both detectors run in **separate processes** so neither can block the
audio streaming loop. Their outputs are merged in a thread-safe queue and
piped to the server alongside the audio stream.

---

## Why local LLMs (Ollama)?

The project deliberately uses **local inference (Ollama)** instead of
OpenAI / Anthropic APIs, for three reasons:

1. **Privacy**: interview content (CVs, responses) never leaves the machine.
2. **Cost**: no per-token charges for a 60-min interview that may use
   thousands of LLM calls.
3. **Latency**: avoids round-trip to a remote API for every periodic
   generation cycle.

Trade-off: requires a workstation-class GPU (≥ 8 GB VRAM for Gemma 3 4B).
A model-name swap in `config.py` is the only change needed to scale up
or down.

---

## Where to extend

- **Better VAD**: swap Silero for `pyannote-audio` if speaker diarization
  is needed
- **Streaming STT**: current Whisper call is segment-based; for sub-second
  latency, integrate `whisper-streaming` or `WhisperX`
- **Vector store for past interviews**: add ChromaDB / FAISS to retrieve
  similar past questions and avoid repetition across sessions
- **Different LLM backends**: replace `langchain_ollama` with
  `langchain_openai` / `langchain_anthropic` in `gpu_processor.py`
