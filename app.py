# Objective: FastAPI server orchestrating VAD, Whisper, RapidFuzz, LLM, and TTS
import base64
import io
import json
import os
import re
import time
from pathlib import Path

import httpx
import numpy as np
import scipy.io.wavfile as wavfile
import torch
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from faster_whisper import WhisperModel
from pydantic import BaseModel
from rapidfuzz import fuzz, process
from silero_vad import get_speech_timestamps, load_silero_vad

from skill_compiler import compile_skill, load_skill
from speech_backend import MmsTamilSpeechBackend


load_dotenv()  # Safe no-op if .env is missing

app = FastAPI(title="Voice-AI Unit Economics Prototype")


@app.middleware("http")
async def disable_cache(request: Request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    return response


# --- Load Local Edge Models Once at Startup ---
print("[Startup] Loading Silero VAD...")
vad_model = load_silero_vad()

print("[Startup] Loading faster-whisper (small, int8, CPU)...")
whisper_model = WhisperModel("small", device="cpu", compute_type="int8")

print("[Startup] Loading local Tamil SpeechBackend...")
speech_backend = MmsTamilSpeechBackend()
noise_wav_path = speech_backend.ensure_cached_alerts()


class CompileRequest(BaseModel):
    youtube_url: str


class ReplayRequest(BaseModel):
    vocoder_phonetic: str
    timbre_id: str = "professor"


class TtsChunkRequest(BaseModel):
    text: str
    voice_profile: str = "tutor"


def _wav_bytes_to_float32_16k(wav_bytes: bytes) -> tuple[np.ndarray, float]:
    """Reads PCM WAV bytes into float32 mono array and returns (samples, duration_sec)."""
    sr, data = wavfile.read(io.BytesIO(wav_bytes))
    if data.ndim > 1:
        data = data.mean(axis=1)
    if data.dtype == np.int16:
        samples = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        samples = data.astype(np.float32) / 2147483648.0
    else:
        samples = data.astype(np.float32)
    duration_sec = len(samples) / float(sr) if sr > 0 else 0.0
    return samples, duration_sec


def _apply_glossary_lock(words_with_prob: list[tuple[str, float]], glossary: list[str]) -> str:
    """Confidence-gated RapidFuzz: only corrects low-probability Whisper words."""
    if not glossary:
        return " ".join(w for w, _ in words_with_prob)

    corrected = []
    for word, prob in words_with_prob:
        clean = word.strip(".,?!").lower()
        if prob < 0.65 and len(clean) >= 4:
            match = process.extractOne(clean, glossary, scorer=fuzz.ratio)
            if match and match[1] >= 72:
                corrected.append(match[0])
                continue
        corrected.append(word)
    return " ".join(corrected)


def _slice_context(skill: dict, timestamp_sec: float, window_sec: int = 180) -> tuple[str, str]:
    """Returns (t-180s..t context slice, last-30s raw transcript for timeout fallback)."""
    chunks = skill.get("chunks", [])
    start_180 = max(0, timestamp_sec - window_sec)
    start_30 = max(0, timestamp_sec - 30)

    slice_180 = [c["text"] for c in chunks if c["end"] >= start_180 and c["start"] <= timestamp_sec]
    slice_30 = [c["text"] for c in chunks if c["end"] >= start_30 and c["start"] <= timestamp_sec]

    ctx_180 = " ".join(slice_180)[-2500:] if slice_180 else "No lecture context available."
    ctx_30 = " ".join(slice_30)[-600:] if slice_30 else "No recent 30s transcript found."
    return ctx_180, ctx_30


def _split_sentences(text: str, min_chars: int = 90) -> list[str]:
    raw = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", text.strip()) if s.strip()]
    if not raw:
        return [text.strip()]
    chunks = []
    buf = ""
    for s in raw:
        buf = f"{buf} {s}".strip() if buf else s
        if len(buf) >= min_chars:
            chunks.append(buf)
            buf = ""
    if buf:
        if chunks and len(buf) < 40:
            chunks[-1] = f"{chunks[-1]} {buf}"
        else:
            chunks.append(buf)
    return chunks


async def _call_cloud_llm(question: str, context_slice: str, glossary: list[str]) -> tuple[dict, int, str]:
    """
    Calls an OpenAI-compatible LLM with an 8-second timeout.
    Returns: (parsed_json, actual_cloud_text_tokens, status)
    status is one of: 'ok', 'key_not_set', 'timeout', 'error'
    """
    api_key = os.getenv("LLM_API_KEY", "").strip()
    api_base = os.getenv("LLM_API_BASE", "https://generativelanguage.googleapis.com/v1beta/openai/").rstrip("/")
    model_name = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")

    if not api_key:
        return {}, 0, "key_not_set"

    system_prompt = (
        "You are an expert, direct tutor for Indian college students. "
        "Directly answer the student's specific question using the lecture context. "
        "STRICT RULES:\n"
        "1. NEVER copy YouTube filler, greetings, or outros (no 'Hey guys', 'Next week', 'Thank you for watching', 'subscribe').\n"
        "2. Return ONLY valid JSON with keys: english_answer, hud_text, vocoder_phonetic, locked_terms.\n"
        "3. english_answer: A concise, textbook-standard, exam-ready explanation in clear academic English (3-4 sentences).\n"
        "4. hud_text: 4-5 clear sentences (70-110 words) in natural spoken Romanized Tanglish explaining the same concept with an intuitive example. "
        "USE ONLY ENGLISH ASCII LETTERS (A-Z, a-z, punctuation). ZERO Tamil, Hindi, or Bengali Unicode characters. "
        "Attach suffixes directly with a hyphen (e.g., natural-aa, fast-aa, speed-la, typing-ku).\n"
        "5. vocoder_phonetic: Exact natural spoken Tamil Unicode version of hud_text. "
        "USE ONLY TAMIL SCRIPT (அ-ஹ). ZERO English/Latin letters, ZERO digits, ZERO Bengali/Hindi script. "
        "CRITICAL SUFFIX RULE: NEVER write suffixes (ஆ, ல, க்கு, ஓட, தான்) as separate words—fuse them directly onto the previous word "
        "(e.g., நேச்சுரலா, ஃபாஸ்டா, ஸ்பீட்ல, வாய்ஸை). Transliterate every English keyword and number phonetically into Tamil.\n"
        "6. locked_terms: list of key English technical terms used in english_answer and hud_text."
    )
    user_prompt = (
        f"Glossary Lock: {', '.join(glossary[:15])}\n"
        f"Lecture Context (t-180s to t): {context_slice}\n"
        f"Student Question (Romanized Tanglish): {question}"
    )

    payload = {
        "model": model_name,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": 2048,
        "temperature": 0.1,
    }

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                f"{api_base}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            tokens = int(data.get("usage", {}).get("total_tokens", 0))
            return json.loads(content), tokens, "ok"
    except httpx.TimeoutException:
        return {}, 0, "timeout"
    except Exception as e:
        print(f"[LLM Error] {e}")
        return {}, 0, "error"


@app.get("/")
def serve_home():
    return FileResponse("static/index.html")


@app.get("/api/voices")
def api_voices():
    return {"voices": speech_backend.available_voices()}


@app.post("/api/compile")
def api_compile(req: CompileRequest):
    try:
        return compile_skill(req.youtube_url)
    except Exception as e:
        # Fallback to bundled sample_lecture.json if YouTube blocks or URL is invalid
        print(f"[Compile Fallback] {e}")
        sample = load_skill("sample_lecture")
        sample_path = Path("skills/sample_lecture.json")
        size_kb = round(sample_path.stat().st_size / 1024.0, 2) if sample_path.exists() else 0.0
        return {
            "video_id": sample.get("video_id", "PFDu9oVAE-g"),
            "size_kb": size_kb,
            "glossary_lock": sample.get("glossary_lock", []),
            "note": "Loaded bundled sample_lecture.json fallback",
        }


@app.post("/api/tts_chunk")
async def tts_chunk(req: TtsChunkRequest):
    tts_res = speech_backend.synthesize(req.text, timbre_id=req.voice_profile)
    return {
        "audio_b64": base64.b64encode(tts_res.wav_bytes).decode("utf-8"),
        "duration_sec": tts_res.duration_sec,
        "avoided_tts_audio_tokens": int(tts_res.duration_sec * 25),
    }


@app.post("/api/ask")
async def api_ask(
    audio: UploadFile = File(...),
    video_id: str = Form("PFDu9oVAE-g"),
    timestamp_sec: float = Form(862.0),
    timbre_id: str = Form("professor"),
):
    raw_bytes = await audio.read()

    async def event_stream():
        t_total_start = time.perf_counter()
        skill = load_skill(video_id)
        glossary = skill.get("glossary_lock", [])

        # 1. Local VAD Gate
        samples, input_dur_sec = _wav_bytes_to_float32_16k(raw_bytes)
        speech_ts = get_speech_timestamps(torch.from_numpy(samples), vad_model, threshold=0.6, sampling_rate=16000)
        speech_sec = sum((seg["end"] - seg["start"]) / 16000.0 for seg in speech_ts)

        if speech_sec < 0.4:
            warn_b64 = base64.b64encode(noise_wav_path.read_bytes()).decode("utf-8")
            yield json.dumps({
                "stage": "done",
                "status": "noise_rejected",
                "transcript_romanized": "",
                "english_answer": "",
                "hud_text": "Satham adhigamaa irukku, konjam kitta pesunga.",
                "vocoder_phonetic": "சத்தம் அதிகமா இருக்கு, கொஞ்சம் கிட்ட பேசுங்க.",
                "locked_terms": [],
                "audio_b64": warn_b64,
                "telemetry": {
                    "asr_ms": 0, "llm_ms": 0, "tts_ms": 0, "rtf": 0,
                    "total_ms": round((time.perf_counter() - t_total_start) * 1000, 1),
                    "cloud_tts_cost": "$0.00", "cloud_audio_tokens": 0,
                    "cloud_text_tokens": 0, "avoided_cloud_audio_tokens": 0,
                },
            }) + "\n"
            return

        # 2. Local ASR (faster-whisper) + RapidFuzz
        t_asr = time.perf_counter()
        segments, _ = whisper_model.transcribe(samples, language="en", word_timestamps=True)
        segments = list(segments)
        asr_ms = round((time.perf_counter() - t_asr) * 1000, 1)

        words_with_prob, logprobs = [], []
        for seg in segments:
            logprobs.append(seg.avg_logprob)
            if seg.words:
                for w in seg.words:
                    words_with_prob.append((w.word.strip(), w.probability))

        avg_logprob = sum(logprobs) / len(logprobs) if logprobs else -1.0
        transcript_romanized = _apply_glossary_lock(words_with_prob, glossary).strip()

        # Push Stage 2 immediately to UI
        yield json.dumps({
            "stage": "transcribed",
            "transcript_romanized": transcript_romanized,
            "asr_ms": asr_ms,
        }) + "\n"

        if "ok continue" in transcript_romanized.lower() or "okay continue" in transcript_romanized.lower():
            yield json.dumps({"stage": "done", "status": "resume", "transcript_romanized": transcript_romanized}) + "\n"
            return

        if avg_logprob < -1.1 or not transcript_romanized:
            guess_term = glossary[0] if glossary else "indha concept"
            confirm_tamil = f"நீங்க {guess_term} பத்தி கேக்குறீங்களா? யெஸ் சொல்லுங்க."
            tts_res = speech_backend.synthesize(confirm_tamil, timbre_id=timbre_id)
            yield json.dumps({
                "stage": "done",
                "status": "low_confidence",
                "transcript_romanized": transcript_romanized,
                "english_answer": f"Could you confirm if you are asking about {guess_term}?",
                "hud_text": f"Neenga {guess_term} pathi kekkureengala? Yes sollunga.",
                "vocoder_phonetic": confirm_tamil,
                "locked_terms": [guess_term],
                "audio_b64": base64.b64encode(tts_res.wav_bytes).decode("utf-8"),
                "telemetry": {
                    "asr_ms": asr_ms, "llm_ms": 0, "tts_ms": tts_res.synthesis_ms, "rtf": tts_res.rtf,
                    "total_ms": round((time.perf_counter() - t_total_start) * 1000, 1),
                    "cloud_tts_cost": "$0.00", "cloud_audio_tokens": 0,
                    "cloud_text_tokens": 0, "avoided_cloud_audio_tokens": int((input_dur_sec + tts_res.duration_sec) * 25),
                },
            }) + "\n"
            return

        # 3. Cloud LLM
        ctx_180, ctx_30 = _slice_context(skill, timestamp_sec)
        t_llm = time.perf_counter()
        llm_json, cloud_text_tokens, llm_status = await _call_cloud_llm(transcript_romanized, ctx_180, glossary)
        llm_ms = round((time.perf_counter() - t_llm) * 1000, 1)

        if llm_status == "timeout":
            yield json.dumps({
                "stage": "done",
                "status": "timeout",
                "transcript_romanized": transcript_romanized,
                "english_answer": "",
                "hud_text": "Pending / Timed out — retry.",
                "local_context_30s": ctx_30,
                "telemetry": {"asr_ms": asr_ms, "llm_ms": llm_ms, "tts_ms": 0, "rtf": 0,
                              "total_ms": round((time.perf_counter() - t_total_start) * 1000, 1),
                              "cloud_tts_cost": "$0.00", "cloud_audio_tokens": 0,
                              "cloud_text_tokens": 0, "avoided_cloud_audio_tokens": int(input_dur_sec * 25)},
            }) + "\n"
            return

        if llm_status in ("key_not_set", "error"):
            english_answer = "[Demo Mode] A singular matrix has a determinant of zero, which guarantees that at least one of its eigenvalues is zero."
            hud_text = "[LLM_API_KEY not set — Demo Mode] Indha matrix singular-aa irukkaradhunaala, adhodaya eigenvalue zero aagudhu."
            vocoder_phonetic = "இந்த மேட்ரிக்ஸ் சிங்குலரா இருக்கறதுனால, அதோட ஐகன்வேல்யூ ஜீரோ ஆகுது."
            locked_terms = ["matrix", "singular", "eigenvalue"]
        else:
            english_answer = llm_json.get("english_answer", "")
            hud_text = llm_json.get("hud_text", "")
            vocoder_phonetic = llm_json.get("vocoder_phonetic", "")
            locked_terms = llm_json.get("locked_terms", [])

        # Push Stage 3 immediately to UI (English + Tanglish text appears before TTS finishes)
        yield json.dumps({
            "stage": "reasoned",
            "status": llm_status,
            "english_answer": english_answer,
            "hud_text": hud_text,
            "vocoder_phonetic": vocoder_phonetic,
            "locked_terms": locked_terms,
            "llm_ms": llm_ms,
            "cloud_text_tokens": cloud_text_tokens,
        }) + "\n"

        # 4. Local Speech Synthesis (Chunk 1)
        sentences = _split_sentences(vocoder_phonetic)
        first_sentence = sentences[0]
        remaining_sentences = sentences[1:]
        tts_res = speech_backend.synthesize(first_sentence, timbre_id=timbre_id)
        total_ms = round((time.perf_counter() - t_total_start) * 1000, 1)
        avoided_audio_tokens = int((input_dur_sec + tts_res.duration_sec) * 25)

        yield json.dumps({
            "stage": "audio_ready",
            "status": llm_status,
            "audio_b64": base64.b64encode(tts_res.wav_bytes).decode("utf-8"),
            "remaining_sentences": remaining_sentences,
            "telemetry": {
                "asr_ms": asr_ms,
                "llm_ms": llm_ms,
                "tts_ms": tts_res.synthesis_ms,
                "rtf": tts_res.rtf,
                "total_ms": total_ms,
                "cloud_tts_cost": "$0.00",
                "cloud_audio_tokens": 0,
                "cloud_text_tokens": cloud_text_tokens,
                "avoided_cloud_audio_tokens": avoided_audio_tokens,
            },
        }) + "\n"

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")

@app.post("/api/replay")
def api_replay(req: ReplayRequest):
    """Re-synthesizes locally in a different voice profile with 0 cloud calls."""
    tts_res = speech_backend.synthesize(req.vocoder_phonetic, timbre_id=req.timbre_id)
    return {
        "audio_b64": base64.b64encode(tts_res.wav_bytes).decode("utf-8"),
        "synthesis_ms": tts_res.synthesis_ms,
        "rtf": tts_res.rtf,
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=3000)