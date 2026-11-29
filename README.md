```markdown
# Voice Companion — Edge-First Multilingual STEM Tutor

**Zero-Cloud-Audio-Token Voice AI for Indian STEM Students.**

Voice Companion pairs a **100% local edge speech pipeline** (Silero VAD + `faster-whisper` + Meta MMS-TTS) with lightweight **text-only cloud reasoning** over `<50 KB` compiled lecture and textbook skill files. Every spoken question and answer is processed and synthesized locally on CPU—keeping **Cloud TTS Cost at `$0.00`** and **Cloud Audio Tokens at `0`**.

---

## Live Demo (No Login Required)

**[https://voice-companion-18722102643.asia-south1.run.app](https://voice-companion-18722102643.asia-south1.run.app)**

* **Multi-user ready:** Hosted on Google Cloud Run (`asia-south1`, 4 vCPU / 4 GiB RAM) over HTTPS for instant browser microphone access without signing in.
* **Test in 30 seconds:**
  1. Open the URL and wait ~2 seconds for the default STEM lecture to compile (or paste any YouTube URL / upload a PDF chapter with a page range).
  2. Hold **`SPACE`** (or **Hold to Ask**), ask a doubt in Hinglish, Hindi, Tanglish, Tamil, or English, and release.
  3. Watch the **Edge Voice Telemetry HUD** stream live ASR, LLM, and local TTS latencies + real-time factor (RTF).
  4. Click **Professor / Tutor / Buddy** to replay the explanation in a different local voice profile with **0 cloud calls**.
  5. Click **`Mode: Hinglish ↻`** (top-right) to cycle across all 5 language modes.

---

## Edge-First Unit Economics

Commercial speech-to-speech APIs bill heavily for audio input/output tokens and lock apps into per-minute TTS costs. Voice Companion splits the workload:

| Pipeline Stage | Execution Location | Engine | Cloud Audio Cost |
| :--- | :--- | :--- | :--- |
| **Noise Gate (VAD)** | Local CPU | Silero VAD (threshold `0.6`, min `0.4s`) | `$0.00` |
| **Speech-to-Text (ASR)** | Local CPU | `faster-whisper` (`small`, `int8`) + RapidFuzz glossary lock | `$0.00` |
| **Context Grounding** | Local Disk | `<50 KB` YouTube or PDF Chapter Skill JSON | `$0.00` |
| **Reasoning (Text-Only)** | Cloud Proxy | Gemini (text-only slice + strict JSON schema) | Text tokens only |
| **Text-to-Speech (TTS)** | Local CPU | Meta MMS-TTS (`hin`, `tam`, `eng`) | `$0.00` |

---

## Core Features

* **Dual-Source Skill Compiler:**
  * **YouTube Lectures (`POST /api/compile`):** Extracts transcripts and domain glossary terms into a compact `<50 KB` JSON skill file with timestamped 180s context slicing.
  * **PDF Chapters (`POST /api/compile-pdf`):** Upload any textbook PDF, specify a page range (e.g., pages `1–15`), and query it immediately via page-aware chunk retrieval.
* **5-Language 1-Button Toggle:** Cycles between **Hinglish** (default, Hindi TTS preloaded at startup), **Pure Hindi**, **Tanglish**, **Pure Tamil**, and **Pure English** using Meta MMS-TTS (`facebook/mms-tts-hin`, `facebook/mms-tts-tam`, `facebook/mms-tts-eng`).
* **Exam-Ready + Conversational Dual Output:** Displays a textbook-standard English answer alongside a localized spoken explanation, with glossary terms highlighted automatically.
* **Streaming NDJSON Pipeline:** Streams UI updates across 4 stages (`transcribed` → `reasoned` → `audio_ready` → `tts_chunk` queue) so the student reads the answer while local CPU audio synthesis completes.
* **Zero-Config Local Execution & Offline Fallback:**
  * No API keys or `.env` files are required to run locally—text-only reasoning routes automatically through the hosted Cloud Run `/api/proxy-llm` endpoint.
  * If offline or unreachable, `rapidfuzz` automatically grounds the response directly in the compiled local skill JSON.
* **Hands-Free Controls:** Hold `SPACE` to pause video and ask; say **"Ok continue"** to resume playback; click **Test Noise Gate** to verify Silero VAD rejection.

---

## Architecture

```text
Browser (16 kHz Mono WAV + YouTube IFrame / PDF Uploader)
   │
   ▼  POST /api/ask (NDJSON Stream)
┌──────────────────────────────────────────────────────────┐
│ FastAPI Edge Orchestrator (app.py)                       │
│  1. Silero VAD ──► Rejects <0.4s noise (local cached WAV)│
│  2. faster-whisper (int8 CPU) + RapidFuzz Glossary Lock  │
│  3. Context Slicer (YouTube 180s window OR PDF chunks)   │
│  4. Text-Only Reasoning:                                 │
│       ├─ Hosted Cloud Run /api/proxy-llm (default)       │
│       └─ Local RapidFuzz Skill Fallback (if offline)     │
│  5. Meta MMS-TTS (CPU) ──► Sentence-chunked WAV stream   │
└──────────────────────────────────────────────────────────┘
```

---

## Quick Start (Local — Zero `.env` Required)

### Option 1: Docker (Recommended)
```bash
git clone [https://github.com/PramodhNkumar/voice-companion.git](https://github.com/PramodhNkumar/voice-companion.git)
cd voice-companion
docker compose up --build
```
Open **[http://localhost:3000](http://localhost:3000)**. All edge models (`silero-vad`, `faster-whisper`, and Meta MMS-TTS) are pre-cached inside the image, and LLM reasoning works out of the box via the hosted Cloud Run proxy.

### Option 2: Local Python (Windows / Linux / macOS)
```bash
git clone [https://github.com/PramodhNkumar/voice-companion.git](https://github.com/PramodhNkumar/voice-companion.git)
cd voice-companion
pip install -r requirements.txt
python app.py
```
Open **[http://localhost:3000](http://localhost:3000)**.

---

## API Reference

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` | `GET` | Serves the 60/40 split UI and Edge Voice Telemetry HUD |
| `/api/compile` | `POST` | Compiles a YouTube URL into a `<50 KB` skill JSON + glossary |
| `/api/compile-pdf` | `POST` | Compiles an uploaded PDF chapter (`start_page`/`end_page`) into a skill JSON |
| `/api/ask` | `POST` | Runs VAD → ASR → LLM Proxy → TTS and streams NDJSON stages |
| `/api/tts_chunk` | `POST` | Synthesizes remaining sentences locally on CPU |
| `/api/replay` | `POST` | Re-synthesizes the last answer in `professor`, `tutor`, or `buddy` timbre (0 cloud calls) |
| `/api/proxy-llm` | `POST` | Server-side Gemini proxy enabling keyless local runs |
| `/api/voices` | `GET` | Lists available local voice profiles |

---

## Project Structure

```text
├── app.py                     # FastAPI server, NDJSON pipeline, proxy & fallback logic
├── speech_backend.py          # Lazy-loaded multilingual Meta MMS-TTS backend (hi/ta/en)
├── skill_compiler.py          # YouTube transcript & glossary skill compiler
├── pdf_chapter_compiler.py    # Textbook PDF page-range chapter skill compiler
├── static/index.html          # 60/40 split UI, WebAudio 16kHz recorder, Telemetry HUD
├── Dockerfile                 # Pre-cached CPU image for Cloud Run & local Docker
├── requirements.txt           # Python dependencies
└── skills/                    # Bundled sample skill JSON & runtime compiled skills
```

```
