# Objective: FastAPI server orchestrating VAD, Whisper, RapidFuzz, LLM (with keyless proxy), and Multilingual TTS
# Objective: FastAPI server orchestrating VAD, Whisper, RapidFuzz, LLM (with keyless proxy), and Multilingual TTS
import asyncio
import base64
import io
import json
import os
import re
import tempfile
import time
import uuid
from collections import Counter
from pathlib import Path

import httpx
import numpy as np
import scipy.io.wavfile as wavfile
import torch
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from faster_whisper import WhisperModel
from pydantic import BaseModel
from rapidfuzz import fuzz, process
from silero_vad import get_speech_timestamps, load_silero_vad

from pdf_chapter_compiler import compile_pdf_chapter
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

print("[Startup] Loading local Multilingual SpeechBackend (default: Hindi/Hinglish)...")
speech_backend = MmsTamilSpeechBackend(default_lang="hi")
noise_wav_path = speech_backend.ensure_cached_alerts()

LANG_MODES = {
    "hinglish": {
        "tts_lang": "hi",
        "whisper_lang": "en",
        "hud_rule": (
            "4-5 clear sentences (70-110 words) in natural spoken Romanized Hinglish explaining the concept with an intuitive example. "
            "USE ONLY ENGLISH ASCII LETTERS (A-Z, a-z, punctuation)."
        ),
        "vocoder_rule": (
            "Exact natural spoken Hindi Devanagari version of hud_text. USE ONLY DEVANAGARI SCRIPT (अ-ह). "
            "ZERO English/Latin letters or digits. Transliterate every English technical term phonetically into Devanagari."
        ),
        "fallback_prefix": "Is local skill file se nikala gaya key point:",
        "fallback_tts": "क्लाउड एपीआई की के बिना ही, लोकल स्किल फ़ाइल से आपके सवाल का मुख्य पॉइंट निकाल लिया है। कृपया स्क्रीन पर देखें।",
    },
    "hindi": {
        "tts_lang": "hi",
        "whisper_lang": "hi",
        "hud_rule": "4-5 clear sentences in pure, clear Hindi (देवनागरी) explaining the concept.",
        "vocoder_rule": (
            "Exact natural spoken Hindi Devanagari version of hud_text. USE ONLY DEVANAGARI SCRIPT (अ-ह). "
            "ZERO English/Latin letters or digits. Transliterate technical terms phonetically into Devanagari."
        ),
        "fallback_prefix": "स्थानीय स्किल फ़ाइल से प्राप्त मुख्य बिंदु:",
        "fallback_tts": "क्लाउड एपीआई की के बिना ही, स्थानीय फ़ाइल से आपके प्रश्न का मुख्य बिंदु निकाल लिया गया है। कृपया स्क्रीन पर देखें।",
    },
    "tanglish": {
        "tts_lang": "ta",
        "whisper_lang": "en",
        "hud_rule": (
            "4-5 clear sentences (70-110 words) in natural spoken Romanized Tanglish explaining the concept. "
            "USE ONLY ENGLISH ASCII LETTERS (A-Z, a-z, punctuation). Attach suffixes with a hyphen (e.g., natural-aa, speed-la)."
        ),
        "vocoder_rule": (
            "Exact natural spoken Tamil Unicode version of hud_text. USE ONLY TAMIL SCRIPT (அ-ஹ). "
            "ZERO English letters or digits. Fuse suffixes directly onto words (e.g., நேச்சுரலா, ஸ்பீட்ல). Transliterate English terms phonetically."
        ),
        "fallback_prefix": "Indha local skill file-la irundhu edutha key point:",
        "fallback_tts": "கிளவுட் ஏபிஐ கீ இல்லாமலே, லோக்கல் ஸ்கில் ஃபைல்ல இருந்து உங்க கேள்விக்கான முக்கியமான பாயிண்டை எடுத்திருக்கேன். ஸ்கிரீன்ல பாருங்க.",
    },
    "tamil": {
        "tts_lang": "ta",
        "whisper_lang": "ta",
        "hud_rule": "4-5 clear sentences in pure, natural Tamil Unicode (தமிழ்) explaining the concept clearly.",
        "vocoder_rule": (
            "Exact spoken Tamil Unicode version of hud_text. USE ONLY TAMIL SCRIPT (அ-ஹ). "
            "ZERO English letters or digits. Transliterate any technical terms phonetically into Tamil."
        ),
        "fallback_prefix": "உள்ளூர் திறன் கோப்பிலிருந்து எடுக்கப்பட்ட முக்கிய குறிப்பு:",
        "fallback_tts": "கிளவுட் ஏபிஐ கீ இல்லாமலே, உள்ளூர் கோப்பிலிருந்து உங்க கேள்விக்கான முக்கியமான பாயிண்டை எடுத்திருக்கேன். திரையில் பாருங்க.",
    },
    "english": {
        "tts_lang": "en",
        "whisper_lang": "en",
        "hud_rule": "4-5 clear, conversational sentences in pure English explaining the concept with an intuitive example.",
        "vocoder_rule": "Exact same conversational English explanation as hud_text, spelled out cleanly for speech synthesis (avoid symbols/equations).",
        "fallback_prefix": "Key point retrieved from local skill file:",
        "fallback_tts": "Without a cloud API key, I retrieved the most relevant point from your local skill file. Please check the screen.",
    },
}

DEFAULT_LLM_PROXY_URL = "https://voice-companion-18722102643.asia-south1.run.app/api/proxy-llm"


class CompileRequest(BaseModel):
    youtube_url: str


class ReplayRequest(BaseModel):
    vocoder_phonetic: str
    timbre_id: str = "professor"
    lang_mode: str = "hinglish"


class TtsChunkRequest(BaseModel):
    text: str
    voice_profile: str = "tutor"
    lang_mode: str = "hinglish"


class ProxyLlmRequest(BaseModel):
    question: str
    context_slice: str
    glossary: list[str] = []
    lang_mode: str = "hinglish"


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


def _extract_glossary_from_chunks(chunks: list[dict], top_k: int = 15) -> list[str]:
    """Extracts lightweight glossary terms from PDF chapter chunks."""
    stopwords = {
        "which", "their", "there", "these", "those", "about", "where", "would",
        "could", "should", "using", "between", "through", "because", "chapter",
        "section", "figure", "table", "example", "given", "other",
    }
    words = []
    for c in chunks:
        for tok in re.findall(r"\b[a-zA-Z]{5,}\b", c.get("text", "")):
            low = tok.lower()
            if low not in stopwords:
                words.append(low)
    return [w for w, _ in Counter(words).most_common(top_k)]


def _extract_skill_snippets(skill_data: dict, min_len: int = 25) -> list[str]:
    """Recursively extracts clean text snippets from either YouTube or PDF Skill JSONs."""
    snippets: list[str] = []

    def _walk(node):
        if isinstance(node, str):
            text = re.sub(r"\s+", " ", node).strip()
            if len(text) >= min_len and not text.startswith(("http://", "https://")):
                snippets.append(text)
        elif isinstance(node, dict):
            if "text" in node and isinstance(node["text"], str):
                seg_text = re.sub(r"\s+", " ", node["text"]).strip()
                if len(seg_text) >= min_len:
                    if "page" in node:
                        prefix = f"[Page {node['page']}] "
                    elif isinstance(node.get("start"), (int, float)):
                        prefix = f"[{int(node['start'])}s] "
                    else:
                        prefix = ""
                    snippets.append(f"{prefix}{seg_text}")
                    return
            for val in node.values():
                _walk(val)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(skill_data)
    return list(dict.fromkeys(snippets))


def _retrieve_local_skill_answer(
    question: str,
    skill_data: dict | None,
    glossary: list[str],
    status_reason: str = "key_not_set",
    lang_mode: str = "hinglish",
) -> tuple[str, str, str, list[str]]:
    """
    Grounds the fallback response in the active Skill JSON (YouTube or PDF chapter)
    using rapidfuzz when the cloud LLM key is unset or unavailable.
    Returns: (english_answer, hud_text, vocoder_phonetic, locked_terms)
    """
    cfg = LANG_MODES.get(lang_mode, LANG_MODES["hinglish"])
    banner = (
        "[LLM_API_KEY not set — Local Skill-Grounded Mode]"
        if status_reason == "key_not_set"
        else "[Cloud LLM unavailable — Local Skill-Grounded Fallback]"
    )

    if not skill_data:
        return (
            f"{banner} Compile a YouTube link or upload a PDF chapter first so I can retrieve relevant context locally.",
            f"{banner} {cfg['fallback_prefix']} Compile a YouTube link or upload a PDF chapter first.",
            cfg["fallback_tts"],
            [],
        )

    snippets = _extract_skill_snippets(skill_data)
    if not snippets:
        return (
            f"{banner} Skill file loaded, but no searchable text segments were found.",
            f"{banner} {cfg['fallback_prefix']} No searchable text segments were found.",
            cfg["fallback_tts"],
            [],
        )

    def _hybrid_scorer(query: str, choice: str, **kwargs) -> float:
        return 0.65 * fuzz.token_set_ratio(query, choice) + 0.35 * fuzz.partial_ratio(query, choice)

    matches = process.extract(question, snippets, scorer=_hybrid_scorer, limit=2)
    top_snippets = [m[0] for m in matches if m[1] >= 35] or [matches[0][0]]
    grounded_context = " ".join(top_snippets)[:420].strip()
    if len(" ".join(top_snippets)) > 420:
        grounded_context += "..."

    matched_terms = [g for g in glossary if g.lower() in grounded_context.lower()][:5]

    english_answer = f"{banner} Based on the compiled local skill: {grounded_context}"
    hud_text = f"{banner} {cfg['fallback_prefix']} {grounded_context}"
    vocoder_phonetic = cfg["fallback_tts"]
    return english_answer, hud_text, vocoder_phonetic, matched_terms


def _slice_context(skill: dict, timestamp_sec: float, question: str = "", window_sec: int = 180) -> tuple[str, str]:
    """Returns (context slice for LLM, short local fallback context) for YouTube or PDF skills."""
    chunks = skill.get("chunks", [])
    if not chunks:
        return "No lecture context available.", "No recent context found."

    if skill.get("source_type") == "pdf_chapter" or "start" not in chunks[0]:
        snippets = _extract_skill_snippets(skill)
        if question and snippets:
            matches = process.extract(question, snippets, scorer=fuzz.token_set_ratio, limit=6)
            ctx_main = " ".join(m[0] for m in matches)[-2500:]
            ctx_short = matches[0][0][:600] if matches else ""
            return ctx_main, ctx_short
        joined = " ".join(c.get("text", "") for c in chunks)
        return joined[:2500], joined[:600]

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


async def _call_cloud_llm(
    question: str,
    context_slice: str,
    glossary: list[str],
    lang_mode: str = "hinglish",
    allow_proxy: bool = True,
) -> tuple[dict, int, str]:
    """
    Calls Gemini directly if LLM_API_KEY is set; otherwise forwards to your hosted
    Cloud Run proxy so local keyless Docker runs still get live Gemini inference.
    """
    api_key = os.getenv("LLM_API_KEY", "").strip()
    api_base = os.getenv("LLM_API_BASE", "https://generativelanguage.googleapis.com/v1beta/openai/").rstrip("/")
    model_name = os.getenv("LLM_MODEL", "gemini-2.5-flash-lite")

    if not api_key:
        proxy_url = os.getenv("LLM_PROXY_URL", DEFAULT_LLM_PROXY_URL).strip()
        if allow_proxy and proxy_url:
            try:
                async with httpx.AsyncClient(timeout=20.0) as client:
                    r = await client.post(
                        proxy_url,
                        json={
                            "question": question,
                            "context_slice": context_slice,
                            "glossary": glossary[:15],
                            "lang_mode": lang_mode,
                        },
                    )
                    if r.status_code == 200:
                        data = r.json()
                        return data.get("parsed", {}), data.get("tokens", 0), data.get("status", "error")
            except Exception as e:
                print(f"[Proxy LLM Error] {e}")
                return {}, 0, "error"
        return {}, 0, "key_not_set"

    cfg = LANG_MODES.get(lang_mode, LANG_MODES["hinglish"])

    system_prompt = (
        "You are an expert, direct tutor for Indian college students. "
        "Directly answer the student's specific question using the lecture context. "
        "STRICT RULES:\n"
        "1. NEVER copy YouTube filler, greetings, or outros (no 'Hey guys', 'Next week', 'Thank you for watching', 'subscribe').\n"
        "2. Return ONLY valid JSON with keys: english_answer, hud_text, vocoder_phonetic, locked_terms.\n"
        "3. english_answer: A concise, textbook-standard, exam-ready explanation in clear academic English (3-4 sentences).\n"
        f"4. hud_text: {cfg['hud_rule']}\n"
        f"5. vocoder_phonetic: {cfg['vocoder_rule']}\n"
        "6. locked_terms: list of key English technical terms used in english_answer and hud_text."
    )
    user_prompt = (
        f"Glossary Lock: {', '.join(glossary[:15])}\n"
        f"Study Context: {context_slice}\n"
        f"Student Question ({lang_mode}): {question}"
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

    for attempt in range(2):
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(
                    f"{api_base}/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json=payload,
                )
                if resp.status_code in (429, 503) and attempt == 0:
                    await asyncio.sleep(0.6)
                    continue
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

    return {}, 0, "error"


@app.get("/")
def serve_home():
    return FileResponse("static/index.html")


@app.get("/api/voices")
def api_voices():
    return {"voices": speech_backend.available_voices()}


def extract_video_id(url: str) -> str:
    match = re.search(r"(?:v=|/embed/|youtu\.be/|/shorts/)([a-zA-Z0-9_-]{11})", url or "")
    return match.group(1) if match else (url or "").strip()


@app.post("/api/compile")
async def compile_endpoint(req: CompileRequest):
    video_id = extract_video_id(req.youtube_url)
    skill_path = Path("skills") / f"{video_id}.json"

    # 1. Return pre-compiled local skill immediately if it exists on disk
    if skill_path.exists():
        skill = json.loads(skill_path.read_text(encoding="utf-8"))
        size_kb = round(skill_path.stat().st_size / 1024, 1)
        glossary_lock = skill.get("glossary_lock", []) if isinstance(skill, dict) else []
        return {
            "status": "ok",
            "video_id": video_id,
            "size_kb": size_kb,
            "glossary_lock": glossary_lock,
            "skill": skill,
        }

    try:
        skill = compile_skill(video_id)
        size_kb = round(skill_path.stat().st_size / 1024, 1) if skill_path.exists() else 0.0
        glossary_lock = skill.get("glossary_lock", []) if isinstance(skill, dict) else []
        return {
            "status": "ok",
            "video_id": video_id,
            "size_kb": size_kb,
            "glossary_lock": glossary_lock,
            "skill": skill,
        }
    except Exception as e:
        if video_id == "PFDu9oVAE-g":
            skill = load_skill(video_id)
            glossary_lock = skill.get("glossary_lock", []) if isinstance(skill, dict) else []
            return {
                "status": "ok",
                "video_id": video_id,
                "size_kb": 18.4,
                "glossary_lock": glossary_lock,
                "skill": skill,
            }
        return {"status": "transcript_blocked", "video_id": video_id, "error": str(e)}


@app.post("/api/compile-pdf")
async def api_compile_pdf(
    file: UploadFile = File(...),
    start_page: int = Form(1),
    end_page: int = Form(15),
    chapter_title: str = Form("Uploaded Chapter"),
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a valid .pdf file.")

    skill_id = f"pdf_{uuid.uuid4().hex[:8]}"
    out_json_path = Path("skills") / f"{skill_id}.json"

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        payload = compile_pdf_chapter(
            pdf_path=tmp_path,
            out_json_path=str(out_json_path),
            chapter_title=chapter_title.strip() or file.filename,
            start_page=start_page,
            end_page=end_page,
        )
        glossary = _extract_glossary_from_chunks(payload.get("chunks", []))
        payload["video_id"] = skill_id
        payload["glossary_lock"] = glossary
        out_json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        size_kb = round(out_json_path.stat().st_size / 1024.0, 2)

        return {
            "video_id": skill_id,
            "size_kb": size_kb,
            "glossary_lock": glossary,
            "title": payload["title"],
            "chunk_count": payload["chunk_count"],
            "source_type": "pdf_chapter",
        }
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/api/tts_chunk")
async def tts_chunk(req: TtsChunkRequest):
    tts_lang = LANG_MODES.get(req.lang_mode, LANG_MODES["hinglish"])["tts_lang"]
    tts_res = speech_backend.synthesize(req.text, timbre_id=req.voice_profile, lang=tts_lang)
    return {
        "audio_b64": base64.b64encode(tts_res.wav_bytes).decode("utf-8"),
        "duration_sec": tts_res.duration_sec,
        "avoided_tts_audio_tokens": int(tts_res.duration_sec * 25),
    }


@app.post("/api/proxy-llm")
async def api_proxy_llm(req: ProxyLlmRequest):
    """Hosted proxy route: lets keyless local Docker instances use your server-side Gemini key."""
    if not os.getenv("LLM_API_KEY", "").strip():
        return {"parsed": {}, "tokens": 0, "status": "key_not_set"}

    parsed, tokens, status = await _call_cloud_llm(
        question=req.question,
        context_slice=req.context_slice,
        glossary=req.glossary,
        lang_mode=req.lang_mode,
        allow_proxy=False,
    )
    return {"parsed": parsed, "tokens": tokens, "status": status}


@app.post("/api/ask")
async def api_ask(
    audio: UploadFile = File(...),
    video_id: str = Form("PFDu9oVAE-g"),
    timestamp_sec: float = Form(862.0),
    timbre_id: str = Form("professor"),
    lang_mode: str = Form("hinglish"),
):
    raw_bytes = await audio.read()
    mode_cfg = LANG_MODES.get(lang_mode, LANG_MODES["hinglish"])

    async def event_stream():
        t_total_start = time.perf_counter()
        skill_path = Path("skills") / f"{video_id}.json"
        has_skill = skill_path.exists()
        if has_skill:
            skill = json.loads(skill_path.read_text(encoding="utf-8"))
        else:
            # General Tutor Mode: no JSON skill file, never fall back to Eigenvalues
            skill = {"video_id": video_id, "glossary_lock": [], "chunks": []}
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
        segments, _ = whisper_model.transcribe(
            samples,
            language=mode_cfg["whisper_lang"],
            word_timestamps=True,
        )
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
            guess_term = glossary[0] if glossary else "this concept"
            if mode_cfg["tts_lang"] == "hi":
                confirm_tts = "क्या आप इस टॉपिक के बारे में पूछ रहे हैं? कृपया दोबारा बोलें।"
                confirm_hud = f"Kya aap {guess_term} ke baare mein pooch rahe hain? Please repeat."
            elif mode_cfg["tts_lang"] == "en":
                confirm_tts = f"Could you confirm if you are asking about {guess_term}? Please repeat."
                confirm_hud = confirm_tts
            else:
                confirm_tts = f"நீங்க {guess_term} பத்தி கேக்குறீங்களா? யெஸ் சொல்லுங்க."
                confirm_hud = f"Neenga {guess_term} pathi kekkureengala? Yes sollunga."

            tts_res = speech_backend.synthesize(confirm_tts, timbre_id=timbre_id, lang=mode_cfg["tts_lang"])
            yield json.dumps({
                "stage": "done",
                "status": "low_confidence",
                "transcript_romanized": transcript_romanized,
                "english_answer": f"Could you confirm if you are asking about {guess_term}?",
                "hud_text": confirm_hud,
                "vocoder_phonetic": confirm_tts,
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

        # 3. Cloud LLM (with hosted proxy + General Tutor Mode + dynamic RapidFuzz fallback)
        if has_skill:
            ctx_180, ctx_30 = _slice_context(skill, timestamp_sec, question=transcript_romanized)
        else:
            ctx_180 = (
                "No lecture transcript or PDF skill file is loaded for this video. "
                "Answer the student's spoken question directly as an expert, clear STEM tutor."
            )
            ctx_30 = ctx_180

        t_llm = time.perf_counter()
        llm_json, cloud_text_tokens, llm_status = await _call_cloud_llm(
            transcript_romanized,
            ctx_180,
            glossary,
            lang_mode=lang_mode,
        )
        llm_ms = round((time.perf_counter() - t_llm) * 1000, 1)

        if llm_status in ("key_not_set", "error", "timeout"):
            english_answer, hud_text, vocoder_phonetic, locked_terms = _retrieve_local_skill_answer(
                question=transcript_romanized,
                skill_data=skill,
                glossary=glossary,
                status_reason=llm_status,
                lang_mode=lang_mode,
            )
        else:
            english_answer = llm_json.get("english_answer", "")
            hud_text = llm_json.get("hud_text", "")
            vocoder_phonetic = llm_json.get("vocoder_phonetic", "")
            locked_terms = llm_json.get("locked_terms", [])

        # Push Stage 3 immediately to UI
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
        tts_res = speech_backend.synthesize(
            first_sentence,
            timbre_id=timbre_id,
            lang=mode_cfg["tts_lang"],
        )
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
    tts_lang = LANG_MODES.get(req.lang_mode, LANG_MODES["hinglish"])["tts_lang"]
    tts_res = speech_backend.synthesize(req.vocoder_phonetic, timbre_id=req.timbre_id, lang=tts_lang)
    return {
        "audio_b64": base64.b64encode(tts_res.wav_bytes).decode("utf-8"),
        "synthesis_ms": tts_res.synthesis_ms,
        "rtf": tts_res.rtf,
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=3000)