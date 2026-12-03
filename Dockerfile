# VoiceGuard v3 inference service (ONNX Runtime INT8, CPU)
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
COPY voiceguard/ voiceguard/
COPY api/ api/
COPY models/v3/config.json models/v3/
COPY models/v3/voiceguard_v3_int8.onnx* models/v3/
ENV VG_RUNTIME=onnx-int8 OMP_NUM_THREADS=2
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz')"
CMD ["uvicorn", "api.server:app", "--host", "0.0.0.0", "--port", "8000"]
