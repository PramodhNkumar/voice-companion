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
---

## Python Packages by File

### `app.py` (FastAPI Edge Orchestrator)
| Package | Intended Purpose |
| :--- | :--- |
| **`fastapi`** & **`uvicorn`** | Web framework and ASGI server handling REST routes, multipart file uploads (`UploadFile`, `Form`), and NDJSON `StreamingResponse`. |
| **`python-multipart`** | Parses `Form` fields and binary audio/PDF uploads on `/api/ask` and `/api/compile-pdf`. |
| **`pydantic`** | Validates structured JSON request bodies (`CompileRequest`, `ReplayRequest`, `TtsChunkRequest`, `ProxyLlmRequest`). |
| **`python-dotenv`** | Loads optional `.env` variables at startup (safe no-op in keyless local or Cloud Run environments). |
| **`httpx`** | Async HTTP client for calling the Gemini API or forwarding keyless local requests to the hosted Cloud Run `/api/proxy-llm` endpoint with timeouts and retry handling. |
| **`silero-vad`** & **`torch`** | Runs local Voice Activity Detection (VAD) on CPU to reject background noise (`< 0.4s` of speech) before Whisper runs. |
| **`faster-whisper`** | Local `int8` CPU speech-to-text (`small` model) with word-level timestamps and confidence scores. |
| **`rapidfuzz`** | Fuzzy string matching for confidence-gated glossary correction on Whisper output, PDF chunk retrieval, and offline/keyless skill fallback. |
| **`numpy`** & **`scipy`** | Decodes incoming 16 kHz PCM WAV bytes into normalized `float32` mono arrays for VAD and Whisper. |

### `speech_backend.py` (Local Multilingual Neural TTS)
| Package | Intended Purpose |
| :--- | :--- |
| **`transformers`** | Loads Meta's MMS-TTS VITS models (`facebook/mms-tts-hin`, `facebook/mms-tts-tam`, `facebook/mms-tts-eng`) and tokenizers on demand. |
| **`torch`** | Executes local CPU neural vocoder inference (`torch.no_grad()`) to synthesize speech waveforms from native-script text. |
| **`numpy`** & **`scipy`** | Converts raw PyTorch waveform tensors into 16-bit PCM WAV bytes in memory and calculates audio duration/RTF. |

### `skill_compiler.py` (YouTube Lecture Compiler)
| Package | Intended Purpose |
| :--- | :--- |
| **`youtube-transcript-api`** | Fetches timestamped captions from YouTube STEM lectures to build `<50 KB` chunked JSON skill files and extract the `glossary_lock` term list. |

### `pdf_chapter_compiler.py` (Textbook PDF Compiler)
| Package | Intended Purpose |
| :--- | :--- |
| **`pypdf`** | Extracts text page-by-page from uploaded textbook PDFs within the user-selected `start_page`–`end_page` range and packages it into page-tagged chunks. |

*(Python standard library modules — `asyncio`, `base64`, `io`, `json`, `os`, `re`, `tempfile`, `time`, `uuid`, `collections`, and `pathlib` — handle NDJSON streaming, sentence splitting, temporary PDF cleanup, and base64 WAV transport.)*

---

## Information & Sound Flow

The pipeline is split into two phases — **Ingestion (text-only)** and **Live Q&A (sound + text)** — with a hard boundary ensuring **no raw audio ever leaves the local/edge server for the cloud**.

### Phase A: Study Material Ingestion (Text Only)
1. **YouTube or PDF Input:** The user pastes a YouTube URL (`POST /api/compile`) or uploads a textbook PDF with a page range (`POST /api/compile-pdf`).
2. **Skill Compilation:** `skill_compiler.py` or `pdf_chapter_compiler.py` strips filler, chunks the content (by timestamps for video, by page numbers for PDF), extracts top technical terms into `glossary_lock`, and writes a `<50 KB` JSON file to `skills/`.
3. ## Resilient Cloud Execution & Fallback Modes
Because YouTube frequently blocks automated transcript requests originating from cloud datacenter IPs (such as Google Cloud Run), **Vocoder Zindabad** uses a three-tier context pipeline so the voice tutor remains responsive in both local and hosted environments:
1. **Disk-Cache-First Skill Loading:** `/api/compile` checks `skills/{video_id}.json` locally before making any external network call, returning pre-compiled `<50 KB` Skill files instantly.
2. **General Tutor Mode (Graceful Fallback):** If a newly pasted YouTube URL's transcript is blocked on Cloud Run, the player still loads the video immediately and `/api/ask` switches cleanly into **General Tutor Mode**—routing the student's locally transcribed question directly to text-only Gemini reasoning and local Meta MMS-TTS synthesis without injecting unrelated sample context.
3. **Universal PDF Chapter Compilation:** Uploading any textbook PDF via `/api/compile-pdf` runs 100% locally on the server with zero external dependencies, generating a full `<50 KB` Skill JSON and `RapidFuzz` glossary lock on both local Docker and Cloud Run.
4. **UI Sync:** The browser displays the skill file size and renders the `glossary_lock` pills in the bottom bar.

### Phase B: Live Voice Q&A Loop (Sound + Information)
1. **Audio Capture (Browser):** Holding **`SPACE`** (or **Hold to Ask**) pauses the YouTube player, opens the microphone via the Web Audio API, downsamples the recording to **16 kHz mono PCM WAV**, and sends it with `video_id`, `timestamp_sec`, `timbre_id`, and `lang_mode` to `POST /api/ask`.
2. **Local Noise Gate (Edge CPU):** `app.py` decodes the WAV bytes to a `float32` array and runs **Silero VAD**. If total detected speech is `< 0.4s`, the pipeline stops immediately and returns a pre-cached local warning WAV — consuming `0` ASR, `0` LLM, and `0` TTS compute.
3. **Local ASR + Glossary Lock (Edge CPU):** Valid speech goes to **`faster-whisper` (`int8`)**. Any word with probability `< 0.65` is checked via **`rapidfuzz`** against `glossary_lock` to fix misheard STEM jargon.
   * *Stream Stage 1 (`transcribed`):* The transcript and ASR latency are pushed immediately to the UI.

4. **Local Context Slicing (Edge Disk):** The server pulls either the **last 180 seconds** of YouTube transcript or the **top 6 `rapidfuzz`-matched PDF chunks** for the question.
5. **Text-Only Cloud Reasoning (Cloud / Proxy):** Only the compact text prompt (question + context slice + glossary) is sent to Gemini — directly on Cloud Run or via the hosted `/api/proxy-llm` route when running locally without a `.env` file.
   * Gemini returns strict JSON with four fields: `english_answer` (exam-ready), `hud_text` (localized display text), `vocoder_phonetic` (pure native script for MMS-TTS), and `locked_terms`.
   * *Fallback:* If offline or the LLM is unreachable, `rapidfuzz` grounds the answer directly in the local skill JSON.
   * *Stream Stage 2 (`reasoned`):* Both text answers appear in the HUD immediately so the student can read while audio is still being generated.
6. **Local Neural TTS & Chunked Playback (Edge CPU → Browser):**
   * `vocoder_phonetic` is split into sentences.
   * **Meta MMS-TTS** synthesizes **Sentence 1** locally on CPU into WAV bytes, base64-encodes it, and pushes *Stream Stage 3 (`audio_ready`)* along with telemetry (`$0.00` cloud TTS cost, `0` cloud audio tokens, RTF).
   * The browser plays Sentence 1 immediately while sequentially requesting remaining sentences via `POST /api/tts_chunk` and queuing them for gapless playback.
7. **Zero-Cloud Voice Replay:** Clicking **Professor**, **Tutor**, or **Buddy** sends the cached `vocoder_phonetic` string to `POST /api/replay`, re-synthesizing audio locally with adjusted VITS speaking-rate and prosody parameters — making **0 cloud calls**.
```
