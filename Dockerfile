# Vazam backend — CPU image (FastAPI + Demucs/pyannote/SpeechBrain).
#
# Models (~535 MB: SpeechBrain ECAPA, pyannote VAD/diarization, Demucs) download
# on first use into TORCH_HOME / HF_HOME — mount those as a volume so they
# persist across restarts (see docker-compose.yml).

# ── Web dashboard build (React/Vite → static/dist) ───────────────────────────
# The dashboard lives in web/ as a React app. This stage builds it to
# /static/dist (outDir is ../static/dist relative to web/); the runtime image
# copies the result in and api.py serves it. Kept separate so the heavy Python
# layers below never depend on Node.
FROM node:20-slim AS webbuild
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.12-slim

# System deps: ffmpeg (mp3/m4a decode + Demucs), libsndfile (torchaudio soundfile
# backend), git (some model fetches), curl (healthcheck).
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg libsndfile1 git curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install the CPU build of torch/torchaudio first (the PyPI default pulls a
# multi-GB CUDA build); the rest then sees them already satisfied.
RUN pip install --no-cache-dir torch==2.5.1 torchaudio==2.5.1 \
        --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt requirements.runtime.lock ./
RUN pip install --no-cache-dir -r requirements.txt -c requirements.runtime.lock

# JS runtime for yt-dlp's YouTube challenge solver (URL identify/enroll).
# Kept in its own late layer so it doesn't invalidate the torch/pip cache.
RUN apt-get update && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/*

COPY . .

# Built web dashboard from the node stage (overwrites anything in the context;
# static/dist is .dockerignored so this is the single source of the bundle).
COPY --from=webbuild /static/dist ./static/dist

# Cache models on a mountable volume; serve responsively on CPU.
ENV TORCH_HOME=/models/torch \
    HF_HOME=/models/hf \
    DEVICE=cpu \
    DEMUCS_MODEL=htdemucs \
    PYTHONUNBUFFERED=1

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
