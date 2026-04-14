# 🧠 Intent-Based Always-On Audio AI System

> A continuous audio AI frontend that replaces static wake words with **intent detection** using zero-shot NLP.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square)
![Whisper](https://img.shields.io/badge/STT-Whisper-orange?style=flat-square)
![HuggingFace](https://img.shields.io/badge/NLI-HuggingFace-yellow?style=flat-square)
![Silero](https://img.shields.io/badge/VAD-Silero-green?style=flat-square)
![Flask](https://img.shields.io/badge/Dashboard-Flask%20%2B%20SocketIO-purple?style=flat-square)

---

## 🎯 What This Does

Instead of "Hey Siri" or "Alexa" — this system **understands intent**.

```
You say: "can you turn off the lights"
System:  assistant command → 0.92 → TRIGGER FIRED → AI responds
```

```
You say: "the weather is really nice today"
System:  casual conversation → 0.85 → ignored
```

---

## 🏗️ Architecture

```
Microphone Input
      │
      ▼
Voice Activity Detection (Silero VAD)   ← filters silence
      │
      ▼
Rolling Audio Buffer (8s window)        ← preserves context
      │
      ▼
Speech-to-Text (Whisper)               ← audio → text
      │
      ▼
Zero-Shot Intent Classification (NLI)  ← text → intent scores
      │
      ▼
Decision Engine                         ← threshold + cooldown
      │
      ▼
AI Execution Layer (Mock / OpenAI / Ollama)
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
cd final_major_project
pip install -r requirements.txt
```

> ⚠️ First run downloads ~1–2 GB of models (Whisper base + BART MNLI). This happens once.

### 2. Run the system

```bash
python main.py
```

Then open your browser: **http://localhost:5000**

### 3. Options

```bash
# List available microphones
python main.py --list-devices

# Run without the web dashboard
python main.py --no-dashboard

# Override model/threshold
python main.py --stt-model tiny --threshold 0.8

# Use OpenAI as AI backend
python main.py --ai-backend openai
```

---

## 📦 Project Structure

```
final_major_project/
├── main.py                  # Entry point (CLI)
├── config.yaml              # All tunable settings
├── requirements.txt
│
├── core/
│   ├── vad.py               # Silero VAD wrapper
│   ├── buffer.py            # Rolling audio buffer
│   ├── stt.py               # Whisper STT
│   ├── intent.py            # Zero-shot NLI classifier
│   ├── decision.py          # Decision engine + SQLite log
│   └── pipeline.py          # Main orchestrator
│
├── ai/
│   └── executor.py          # AI backend (mock/OpenAI/Ollama)
│
├── dashboard/
│   ├── app.py               # Flask + SocketIO server
│   ├── templates/index.html # Live dashboard UI
│   └── static/              # CSS + JS
│
└── tests/                   # Unit tests
    ├── test_vad.py
    ├── test_buffer.py
    └── test_intent.py
```

---

## ⚙️ Configuration (`config.yaml`)

| Section    | Key                  | Default                     | Description                         |
|------------|----------------------|-----------------------------|-------------------------------------|
| `audio`    | `sample_rate`        | `16000`                     | Hz (Whisper requires 16kHz)         |
| `vad`      | `threshold`          | `0.5`                       | Speech probability threshold         |
| `buffer`   | `window_seconds`     | `8`                         | Rolling buffer size                 |
| `stt`      | `model`              | `base`                      | tiny/base/small/medium/large        |
| `intent`   | `threshold`          | `0.72`                      | Min score to trigger AI             |
| `decision` | `cooldown_seconds`   | `2.0`                       | Min time between triggers           |
| `ai`       | `backend`            | `mock`                      | mock/openai/ollama                  |

---

## 🧪 Running Tests

```bash
python -m pytest tests/ -v
```

---

## 🔌 AI Backends

| Backend | How to use |
|---------|-----------|
| `mock`  | Default — no API needed |
| `openai`| Set `OPENAI_API_KEY` env var, use `--ai-backend openai` |
| `ollama`| Install [Ollama](https://ollama.ai), run `ollama serve`, use `--ai-backend ollama` |

---

## 🔬 Key Innovation

This system uses **zero-shot classification** — no training data required.

The NLI model (`facebook/bart-large-mnli`) tests this hypothesis:
> *"This text is an assistant command"*

against your speech. If the score exceeds the threshold → trigger fires.

---

## 📊 Dashboard Features

- 🎧 **Live VAD orb** with pulsing rings during speech
- 🌊 **Real-time waveform** visualizer
- 🗣️ **Transcription feed** with language + latency
- 📊 **Animated intent bars** showing all label scores
- ⚙️ **Decision log** with trigger/ignore history
- 🤖 **AI response panel**
- 📈 **Session stats** counter
- 🎚️ **Live threshold slider** (no restart needed)

---

## 📚 Technologies

| Component | Tool | Purpose |
|-----------|------|---------|
| VAD | Silero VAD | Speech detection |
| Buffer | Python deque | Rolling audio window |
| STT | OpenAI Whisper | Speech → text |
| Intent | HuggingFace BART-MNLI | Zero-shot classification |
| Dashboard | Flask + SocketIO | Real-time web UI |
| DB | SQLite | Decision logging |

---

## 🚀 Future Enhancements

- Fine-tuned intent classifier
- Edge deployment (TinyML / ONNX)
- Speaker identification
- Multi-language support
- Multimodal triggers (audio + context)

---

*Final Major Project — Intent-Based Always-On Audio AI System*
