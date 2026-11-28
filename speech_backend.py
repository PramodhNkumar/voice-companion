# Objective: Local TTS abstraction with 3 cached voice profiles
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
    def synthesize(self, text: str, timbre_id: str = "professor") -> SynthesisResult:
        pass

    @abstractmethod
    def available_voices(self) -> list[str]:
        pass


class MmsTamilSpeechBackend(SpeechBackend):
    """Local CPU VITS backend using facebook/mms-tts-tam with 3 native conditioning profiles."""

    VOICE_PROFILES = {
        "professor": {"speaking_rate": 0.90, "noise_scale": 0.45, "noise_scale_duration": 0.65},
        "tutor":     {"speaking_rate": 1.05, "noise_scale": 0.667, "noise_scale_duration": 0.80},
        "buddy":     {"speaking_rate": 1.22, "noise_scale": 0.80, "noise_scale_duration": 0.90},
    }

    def __init__(self, model_id: str = "facebook/mms-tts-tam"):
        self.model_id = model_id
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = VitsModel.from_pretrained(model_id)
        self.model.eval()
        self.sampling_rate = self.model.config.sampling_rate

    def available_voices(self) -> list[str]:
        return list(self.VOICE_PROFILES.keys())

    def synthesize(self, text: str, timbre_id: str = "professor") -> SynthesisResult:
        profile = self.VOICE_PROFILES.get(timbre_id, self.VOICE_PROFILES["professor"])

        # Apply native VITS conditioning for the selected voice profile
        self.model.speaking_rate = profile["speaking_rate"]
        self.model.noise_scale = profile["noise_scale"]
        self.model.noise_scale_duration = profile["noise_scale_duration"]

        start_time = time.perf_counter()
        inputs = self.tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            waveform = self.model(**inputs).waveform.squeeze().cpu().numpy()
        synthesis_ms = (time.perf_counter() - start_time) * 1000.0

        # Normalize and convert to 16-bit PCM WAV for universal browser playback
        waveform = np.clip(waveform, -1.0, 1.0)
        pcm16 = (waveform * 32767).astype(np.int16)

        buf = io.BytesIO()
        wavfile.write(buf, rate=self.sampling_rate, data=pcm16)
        wav_bytes = buf.getvalue()

        duration_sec = max(len(pcm16) / float(self.sampling_rate), 0.001)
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
            res = self.synthesize("சத்தம் அதிகமா இருக்கு, கொஞ்சம் கிட்ட பேசுங்க.", timbre_id="tutor")
            wav_path.write_bytes(res.wav_bytes)
        return wav_path


if __name__ == "__main__":
    print("Loading local Tamil TTS backend (first run downloads ~145 MB)...")
    backend = MmsTamilSpeechBackend()
    backend.ensure_cached_alerts()

    sample_text = "இந்த மேட்ரிக்ஸ் சிங்குலரா இருக்கறதுனால, அதோட ஐகன்வேல்யூ ஜீரோ ஆகுது."
    for voice in backend.available_voices():
        res = backend.synthesize(sample_text, timbre_id=voice)
        out_file = ASSETS_DIR / f"test_{voice}.wav"
        out_file.write_bytes(res.wav_bytes)
        print(f"[{voice}] {res.duration_sec}s audio synthesized in {res.synthesis_ms} ms (RTF={res.rtf}) -> {out_file}")