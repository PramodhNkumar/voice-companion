# Objective: Local Multilingual TTS abstraction (Tamil, Hindi, English) with 3 cached voice profiles
import io
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io.wavfile as wavfile
import torch
from transformers import AutoTokenizer, VitsModel

ASSETS_DIR = Path("assets")
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class SynthesisResult:
    wav_bytes: bytes
    duration_sec: float
    synthesis_ms: float
    rtf: float


class SpeechBackend(ABC):
    """Decoupled local TTS interface (drop-in ready for MMS-TTS, Piper, or IndicF5)."""

    @abstractmethod
    def synthesize(self, text: str, timbre_id: str = "professor", lang: str = "ta") -> SynthesisResult:
        pass

    @abstractmethod
    def available_voices(self) -> list[str]:
        pass


class MmsTamilSpeechBackend(SpeechBackend):
    """Local CPU VITS backend supporting Tamil, Hindi, and English via Meta MMS-TTS."""

    MODEL_MAP = {
        "ta": "facebook/mms-tts-tam",
        "hi": "facebook/mms-tts-hin",
        "en": "facebook/mms-tts-eng",
    }

    VOICE_PROFILES = {
        "professor": {"speaking_rate": 0.90, "noise_scale": 0.45, "noise_scale_duration": 0.65},
        "tutor":     {"speaking_rate": 1.05, "noise_scale": 0.667, "noise_scale_duration": 0.80},
        "buddy":     {"speaking_rate": 1.22, "noise_scale": 0.80, "noise_scale_duration": 0.90},
    }

    def __init__(self, default_lang: str = "hi"):
        self._models: dict[str, tuple[AutoTokenizer, VitsModel, int]] = {}
        self._load_lang(default_lang)

    def _load_lang(self, lang: str) -> tuple[AutoTokenizer, VitsModel, int]:
        lang = lang if lang in self.MODEL_MAP else "ta"
        if lang not in self._models:
            model_id = self.MODEL_MAP[lang]
            print(f"[TTS] Loading {model_id} for lang='{lang}'...")
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            model = VitsModel.from_pretrained(model_id)
            model.eval()
            self._models[lang] = (tokenizer, model, model.config.sampling_rate)
        return self._models[lang]

    def available_voices(self) -> list[str]:
        return list(self.VOICE_PROFILES.keys())

    def synthesize(self, text: str, timbre_id: str = "professor", lang: str = "ta") -> SynthesisResult:
        tokenizer, model, sampling_rate = self._load_lang(lang)
        profile = self.VOICE_PROFILES.get(timbre_id, self.VOICE_PROFILES["professor"])

        model.speaking_rate = profile["speaking_rate"]
        model.noise_scale = profile["noise_scale"]
        model.noise_scale_duration = profile["noise_scale_duration"]

        start_time = time.perf_counter()
        inputs = tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            waveform = model(**inputs).waveform.squeeze().cpu().numpy()
        synthesis_ms = (time.perf_counter() - start_time) * 1000.0

        waveform = np.clip(waveform, -1.0, 1.0)
        pcm16 = (waveform * 32767).astype(np.int16)

        buf = io.BytesIO()
        wavfile.write(buf, rate=sampling_rate, data=pcm16)
        wav_bytes = buf.getvalue()

        duration_sec = max(len(pcm16) / float(sampling_rate), 0.001)
        rtf = round((synthesis_ms / 1000.0) / duration_sec, 3)

        return SynthesisResult(
            wav_bytes=wav_bytes,
            duration_sec=round(duration_sec, 2),
            synthesis_ms=round(synthesis_ms, 1),
            rtf=rtf,
        )

    def ensure_cached_alerts(self) -> Path:
        """Pre-generates the local Tamil hostel/fan noise warning WAV."""
        wav_path = ASSETS_DIR / "noise_warning.wav"
        if not wav_path.exists():
            res = self.synthesize("சத்தம் அதிகமா இருக்கு, கொஞ்சம் கிட்ட பேசுங்க.", timbre_id="tutor", lang="ta")
            wav_path.write_bytes(res.wav_bytes)
        return wav_path