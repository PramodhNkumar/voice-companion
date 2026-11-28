# Objective: FastAPI server orchestrating VAD, Whisper, RapidFuzz, LLM, and TTS
import base64
import uvicorn
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse
from pydantic import BaseModel

from skill_compiler import compile_skill
from speech_backend import DummySpeechBackend

app = FastAPI()
speech_backend = DummySpeechBackend()

class CompileRequest(BaseModel):
    youtube_url: str

class ReplayRequest(BaseModel):
    vocoder_phonetic: str
    timbre_id: str = "professor"

@app.get("/")
def serve_home():
    return FileResponse("static/index.html")

@app.post("/api/compile")
def api_compile(req: CompileRequest):
    return compile_skill(req.youtube_url)

@app.post("/api/ask")
async def api_ask(
    audio: UploadFile = File(...),
    video_id: str = Form(...),
    timestamp_sec: float = Form(...),
    timbre_id: str = Form("professor"),
):
    raw_audio = await audio.read()
    print(f"[app.py] Hello World! Got {len(raw_audio)} audio bytes at t={timestamp_sec}s")

    phonetic_text = "இந்த மேட்ரிக்ஸ் சிங்குலரா இருக்கறதுனால ஐகன்வேல்யூ ஜீரோ ஆகுது."
    tts_res = speech_backend.synthesize(phonetic_text, timbre_id)

    return {
        "transcript_romanized": "Indha matrix-la eigenvalue yen zero aagudhu?",
        "hud_text": "Indha matrix singular-aa irukkaradhunaala, adhodaya eigenvalue zero aagudhu.",
        "vocoder_phonetic": phonetic_text,
        "locked_terms": ["matrix", "singular", "eigenvalue"],
        "audio_b64": base64.b64encode(tts_res.wav_bytes).decode("utf-8"),
        "telemetry": {
            "asr_ms": 110,
            "llm_ms": 340,
            "tts_ms": tts_res.synthesis_ms,
            "rtf": tts_res.rtf,
            "cloud_tts_cost": "$0.00",
            "cloud_audio_tokens": 0,
        },
    }

@app.post("/api/replay")
def api_replay(req: ReplayRequest):
    tts_res = speech_backend.synthesize(req.vocoder_phonetic, req.timbre_id)
    return {
        "audio_b64": base64.b64encode(tts_res.wav_bytes).decode("utf-8"),
        "synthesis_ms": tts_res.synthesis_ms,
        "rtf": tts_res.rtf,
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=3000)