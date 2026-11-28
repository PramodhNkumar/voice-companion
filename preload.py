# Objective: Download Whisper, Silero VAD, MMS-TTS-TAM, and cache noise_warning.wav
from faster_whisper import WhisperModel
from silero_vad import load_silero_vad
from speech_backend import MmsTamilSpeechBackend

def preload_models():
    print("[1/3] Verifying Silero VAD...")
    load_silero_vad()

    print("[2/3] Downloading faster-whisper (small, int8, CPU)...")
    WhisperModel("small", device="cpu", compute_type="int8")

    print("[3/3] Downloading facebook/mms-tts-tam & caching noise_warning.wav...")
    backend = MmsTamilSpeechBackend()
    backend.ensure_cached_alerts()
    print("Preload complete!")

if __name__ == "__main__":
    preload_models()