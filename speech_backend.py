# Objective: Local TTS abstraction with 3 cached voice profiles
from dataclasses import dataclass

@dataclass
class SynthesisResult:
    wav_bytes: bytes
    duration_sec: float
    synthesis_ms: float
    rtf: float

class DummySpeechBackend:
    """Dummy contract: pretends to synthesize Tamil/Tanglish audio locally."""
    def available_voices(self) -> list[str]:
        return ["professor", "tutor", "buddy"]

    def synthesize(self, text: str, timbre_id: str) -> SynthesisResult:
        print(f"[speech_backend] Hello World! Voice='{timbre_id}', Text='{text}'")
        return SynthesisResult(
            wav_bytes=b"DUMMY_WAV_BYTES",
            duration_sec=1.5,
            synthesis_ms=42.0,
            rtf=0.028,
        )