FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    TORCH_HOME=/app/.cache/torch

WORKDIR /app

# System dependencies for audio processing
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Pre-cache local edge models (VAD, Whisper, and MMS-TTS for Hinglish/Tamil/English)
RUN python -c "\
from silero_vad import load_silero_vad; load_silero_vad(); \
from faster_whisper import WhisperModel; WhisperModel('small', device='cpu', compute_type='int8'); \
from transformers import AutoTokenizer, VitsModel; \
[ (AutoTokenizer.from_pretrained(m), VitsModel.from_pretrained(m)) for m in ('facebook/mms-tts-hin', 'facebook/mms-tts-tam', 'facebook/mms-tts-eng') ]"

# Copy application code
COPY . .

# Ensure runtime directories exist
RUN mkdir -p /app/skills /app/assets

EXPOSE 3000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "3000"]