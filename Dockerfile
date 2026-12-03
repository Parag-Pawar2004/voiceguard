# VoiceGuard v2 inference service (ONNX Runtime INT8, CPU)
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
COPY voiceguard/ voiceguard/
COPY api/ api/
COPY models/v2/config.json models/v2/voiceguard_v2_int8.onnx models/v2/
ENV VG_RUNTIME=onnx-int8 OMP_NUM_THREADS=2
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz')"
CMD ["uvicorn", "api.server:app", "--host", "0.0.0.0", "--port", "8000"]
