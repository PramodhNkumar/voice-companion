# Objective: Containerize app for single-command judge boot
FROM python:3.10-slim

# System dependencies for audio processing
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1. Install Python dependencies (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2. Pre-download Whisper, Silero VAD, and MMS-TTS-TAM into image (cached layer)
COPY speech_backend.py preload.py ./
RUN python preload.py

# 3. Copy remaining application code
COPY . .

EXPOSE 3000

CMD ["python", "app.py"]